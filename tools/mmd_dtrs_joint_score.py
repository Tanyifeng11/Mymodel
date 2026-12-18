"""Score joint DTRS outputs with the same evaluator as the external MMD runs."""

import csv
from types import SimpleNamespace
from pathlib import Path

from tools.e2_fft_experiment import read, sha, write
from tools.mmd_dtrs_joint import DECODERS, EPOCHS, MODEL, SCORER_HASHES, SCORER_REVISION, verify_render


def write_csv(path, rows):
    temporary = path.with_suffix(".tmp")
    with temporary.open("w", encoding="utf-8-sig", newline="") as stream:
        writer = csv.DictWriter(stream, fieldnames=list(rows[0]))
        writer.writeheader()
        writer.writerows(rows)
    temporary.replace(path)


def score(args, *, variants=DECODERS, receipt_checker=verify_render, model_name=MODEL):
    import clip
    import cv2
    import numpy as np
    import torch
    import torch.nn.functional as F
    from PIL import Image
    from baselines.imaggarment_fabric.mmd import score_existing as shared
    from baselines.imaggarment_fabric.mmd.evaluate import BAND, CLIP_SHA, CS, summarize
    from baselines.imaggarment_fabric.mmd.score_band_mae import score_product
    from tools.mmd_dtrs_data import audit_splits
    from tools.mmd_dtrs_evaluate import verify_file

    for name, expected in SCORER_HASHES.items():
        if sha(args.scorer_dir / name) != expected:
            raise ValueError(f"External scorer changed: {name}")
    if Path(shared.__file__).resolve().parent != args.scorer_dir.resolve():
        raise ValueError("Python resolved the external scorer from a different checkout.")
    config = read(args.protocol_path)
    splits = read(args.out / "splits.json")
    if sha(args.audit / "test_heldout.json") != config["heldout_audit_sha256"]:
        raise ValueError("MMD test cohort changed before scoring.")
    rows = audit_splits(args.audit)["heldout"]
    repeated_ids = set(splits["test_targets_also_in_train"])
    indices = [i for i, row in enumerate(rows) if row["id"] not in repeated_ids]
    if (len(rows), len(indices)) != (1059, 820):
        raise ValueError("Invalid MMD test coverage.")
    contract = sha(args.render_protocol_path)
    paths = {}
    receipts = {}
    for row in rows:
        uid = row["id"]
        receipts[uid] = receipt_checker(args, row, contract)
        paths[uid] = {role: str(verify_file(args, row, role)) for role in ("cloth", "sketch", "texture")}

    torch.cuda.set_device(0)
    device = "cuda:0"
    torch.backends.cuda.matmul.allow_tf32 = False
    torch.backends.cudnn.allow_tf32 = False
    torch.backends.cudnn.benchmark = False
    cv2.setNumThreads(1)
    mask_path = args.scorer_dir / "garment_mask_utils.py"
    masks = shared.load_masks(mask_path)
    inception, perceptual, hashes = shared.offline_models(
        SimpleNamespace(torch_home=Path.home() / "MAGDiff/models/torch", device=device))
    clip_path = Path.home() / ".cache/clip/ViT-B-32.pt"
    if sha(clip_path) != CLIP_SHA:
        raise ValueError("Expected the comparison's OpenAI CLIP ViT-B/32 weights.")
    clip_model, preprocess = clip.load(str(clip_path), device=device, jit=False)
    clip_model.float().eval()
    truth_features = None
    for variant in variants:
        records = []
        for row in rows:
            uid = row["id"]
            roles = paths[uid]
            records.append(dict(
                product_id=uid, category="MMDGarment", photo_path=roles["cloth"],
                sketch_path=roles["sketch"], swatch_path=roles["texture"],
                gen_path=str(args.out / "generated" / variant / f"{uid}.png"),
                digest=receipts[uid][variant]))
        loader = torch.utils.data.DataLoader(shared.ArchivedPairs(records, mask_path),
                                             batch_size=8, num_workers=2, shuffle=False, collate_fn=shared.collate)
        real, generated, per_image = [], [], []
        with torch.inference_mode():
            for geometry, prediction, truth in loader:
                prediction = prediction.to(device, torch.float32).div_(255)
                truth = truth.to(device, torch.float32).div_(255)
                generated.append(inception(prediction)[0].flatten(1).cpu().numpy())
                if truth_features is None:
                    real.append(inception(truth)[0].flatten(1).cpu().numpy())
                distances = perceptual(2 * prediction - 1, 2 * truth - 1).flatten().cpu().tolist()
                offset = len(per_image)
                captions = [row["caption"] for row in rows[offset:offset + len(geometry)]]
                pairs = records[offset:offset + len(geometry)]
                images = []
                for record in pairs:
                    with Image.open(record["gen_path"]) as image:
                        images.append(preprocess(image.convert("RGB")))
                encoded_images = clip_model.encode_image(torch.stack(images).to(device))
                encoded_text = clip_model.encode_text(clip.tokenize(captions, truncate=True).to(device))
                cosine = 100 * (F.normalize(encoded_images.float(), dim=-1) *
                                F.normalize(encoded_text.float(), dim=-1)).sum(-1)
                for pair, info, distance, cs, caption in zip(pairs, geometry, distances, cosine.cpu().tolist(), captions):
                    uid = pair["product_id"]
                    key = ("MMDGarment", uid)
                    archive = {variant: {key: (Path(pair["gen_path"]), pair["digest"])}}
                    region, values = score_product(shared, masks, archive, key, pair)
                    per_image.append(dict(id=uid, caption=caption, target_also_in_training_split=uid in repeated_ids,
                                          generated_sha256=pair["digest"], **info, lpips=distance,
                                          **{CS: cs, BAND: values[0][-1]}, deep_interior_pixels=region[2]))
                if len(per_image) % 128 < len(geometry):
                    print("MMD_DTRS_JOINT_SCORE", variant, len(per_image), len(rows), flush=True)
        features = np.concatenate(generated)
        if truth_features is None:
            truth_features = np.concatenate(real)
        if features.shape != truth_features.shape or features.shape != (1059, 2048) or len(per_image) != 1059:
            raise ValueError("Incomplete Inception or per-item measurements.")
        cohorts = {
            "all_official": summarize(per_image, features, truth_features, device),
            "no_identical_train_target": summarize([per_image[i] for i in indices], features[indices],
                                                   truth_features[indices], device),
        }
        for group, expected in (("all_official", 849), ("no_identical_train_target", 665)):
            counts = cohorts[group]["valid_counts"]
            if counts[BAND] != expected or any(v != cohorts[group]["n"] for k, v in counts.items() if k != BAND):
                raise ValueError(f"{variant} {group}: coverage differs from the verified common scorer.")
        folder = args.out / "scores" / variant
        folder.mkdir(parents=True, exist_ok=True)
        write_csv(folder / "per_image.csv", per_image)
        write_csv(folder / "summary.csv", [dict(dataset="MMDGarment", split="test", cohort=key, epochs=EPOCHS,
                                                n=value["n"], **value["metrics"]) for key, value in cohorts.items()])
        write(folder / "summary.json", dict(
            model=model_name, decoder=variant, dataset="MMDGarment", split="test", epochs=EPOCHS,
            **cohorts["all_official"], cohorts=cohorts,
            cs_reference="MMD official per-item English caption",
            cs_model="OpenAI CLIP ViT-B/32, cosine x100, unclipped, 77-token limit",
            eval_weights=dict(hashes, **{"ViT-B-32.pt": CLIP_SHA}),
            shared_scorer_sha256=SCORER_HASHES["score_existing.py"],
            band_scorer_sha256=SCORER_HASHES["score_band_mae.py"],
            masks_sha256=SCORER_HASHES["garment_mask_utils.py"], scorer_revision=SCORER_REVISION,
            test_target_duplicates_in_official_train=len(repeated_ids), render_protocol_sha256=contract,
            files_sha256={name: sha(folder / name) for name in ("summary.csv", "per_image.csv")}))
        print("MMD_DTRS_JOINT_SCORE_COMPLETE", variant, cohorts, flush=True)
