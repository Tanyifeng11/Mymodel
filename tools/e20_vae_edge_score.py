"""Paired edge, appearance, and palette checks on a common set of final latents."""

from collections import defaultdict
from pathlib import Path

import cv2
import numpy as np
from PIL import Image, ImageDraw
from skimage.color import rgb2lab
from skimage.metrics import structural_similarity
import torch

from eval.eval_utils import derive_region_masks, estimate_foreground_mask
from models.e20_vae_edge import EdgeResidual, edge_geometry, frozen_decode_features, project_residual, to_rgb
from tools import e20_vae_edge_data as data
from tools.e2_a_evaluation import boundary_f1
from tools.e2_fft_experiment import read, sha, write


LUMA = np.array([0.2126, 0.7152, 0.0722], dtype=np.float32)
DEEP_KERNEL = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (41, 41))
LPIPS_ALEX_SHA = "4df8aa717fd11ab2d34e9483c5984ef7cdbefd732366a836076020db08909c9a"
LPIPS_CALIBRATION_SHA = "df73285e35b22355a2df87cdb6b70b343713b667eddbda73e1977e0c860835c0"


def average(x):
    return float(x.mean()) if x.size else None


def band(image):
    luma = cv2.cvtColor(image.astype(np.float32) / 255, cv2.COLOR_RGB2LAB)[..., 0]
    # Match OpenCV's automatic float32 kernel lengths for sigma 1 and 4.
    return cv2.GaussianBlur(luma, (9, 9), 1) - cv2.GaussianBlur(luma, (33, 33), 4)


def edge_gradient(first, second, support):
    light = (first.astype(np.float32) - second.astype(np.float32)) @ LUMA / 255
    dx = np.pad(np.diff(light, axis=1), ((0, 0), (0, 1)))
    dy = np.pad(np.diff(light, axis=0), ((0, 1), (0, 0)))
    return average((np.abs(dx) + np.abs(dy))[support] * 0.5)


def seam_probe(image, original, distance):
    """Excess colour jumps normal to the inner feather, compared with Arm 0."""
    rgb = image.astype(np.float32) / 255
    std = original.astype(np.float32) / 255
    difference, points = [], []
    for axis, region in ((0, np.s_[:-1, :]), (1, np.s_[:, :-1])):
        near = (distance[region] >= 3) & (distance[region] <= 7) & (np.abs(np.diff(distance, axis=axis)) >= 0.15)
        current = np.abs(np.diff(rgb, axis=axis)).mean(axis=2)
        reference = np.abs(np.diff(std, axis=axis)).mean(axis=2)
        excess = (current - reference).clip(0)
        difference.extend(excess[near])
        if near.any():
            peak = np.unravel_index(np.argmax(np.where(near, excess, -1)), near.shape)
            points.append((float(excess[peak]), int(peak[0]), int(peak[1])))
    delta = np.asarray(difference, dtype=np.float32)
    return dict(seam_excess_l1=average(delta), seam_excess_p95=float(np.quantile(delta, 0.95)) if delta.size else None,
                seam_center_yx=list(max(points)[1:]) if points else None)


def scores(image, target, reference_lab, mask, distance, support, standard, lpips=None):
    target_delta = image.astype(np.float32) / 255 - target.astype(np.float32) / 255
    out = support & ~mask
    far, _ = derive_region_masks(mask, kernel_size=9)
    colored = (np.asarray(Image.fromarray(image).convert("HSV"))[..., 1] > 0.16 * 255) | (
        np.linalg.norm(target_delta, axis=2) > 0.08 * np.sqrt(3))
    seg = estimate_foreground_mask(Image.fromarray(image), data.SIZE)
    if seg is None:
        seg = np.zeros_like(mask)
    lab = rgb2lab(image.astype(np.float32) / 255)
    truth_lab = rgb2lab(target.astype(np.float32) / 255)
    within = cv2.erode(mask.astype("uint8"), DEEP_KERNEL).astype(bool)
    # The +/-6 output support and the 33x33 band filter both matter here.
    band_support = cv2.dilate(support.astype("uint8"), np.ones((33, 33), dtype="uint8")).astype(bool)
    untouched_core = within & ~band_support
    texture = band(image)
    true_texture = band(target)
    changed = (image != standard).any(axis=2)
    if (changed & ~support).any() or not np.array_equal(texture[untouched_core], band(standard)[untouched_core]):
        raise RuntimeError("A decoded residual leaked outside its allowed RGB or band-filter support.")
    result = dict(
        contour_f1=boundary_f1(seg, mask, 3), leak=average(colored[far]),
        edge_leak=average(colored[out]), outer_rgb_mae=average(np.abs(target_delta)[out]),
        edge_gradient_mae=edge_gradient(image, target, support),
        ssim=float(structural_similarity(image, target, data_range=255, channel_axis=2)),
        tcf_lab=float(np.linalg.norm(lab[mask].mean(axis=0) - reference_lab)),
        delta_e_to_photo=float(np.linalg.norm((lab - truth_lab)[mask], axis=1).mean()),
        band_mae=average(np.abs(texture - true_texture)[within]) if within.sum() >= 256 else None,
        band_mae_protected=average(np.abs(texture - true_texture)[untouched_core]) if untouched_core.sum() >= 256 else None,
        band_protected_pixels=int(untouched_core.sum()), band_pixels=int(within.sum()),
        changed_pixels=int(changed.sum()),
    )
    result.update(seam_probe(image, standard, distance))
    if lpips is not None:
        anchor = next(lpips.parameters())
        x = data.rgb_tensor(Image.fromarray(image))[None].to(anchor) * 2 - 1
        y = data.rgb_tensor(Image.fromarray(target))[None].to(anchor) * 2 - 1
        result["lpips"] = float(lpips(x, y).mean())
    return result


def load_lpips(alexnet, device):
    import lpips

    calibration = Path(lpips.__file__).parent / "weights/v0.1/alex.pth"
    if not calibration.is_file():
        from importlib.resources import as_file, files

        with as_file(files("lpips").joinpath("weights", "v0.1", "alex.pth")) as extracted:
            data.check_rgb_source(extracted, LPIPS_CALIBRATION_SHA)
            model = lpips.LPIPS(net="alex", pnet_rand=True, model_path=str(extracted), verbose=False)
    else:
        data.check_rgb_source(calibration, LPIPS_CALIBRATION_SHA)
        model = lpips.LPIPS(net="alex", pnet_rand=True, model_path=str(calibration), verbose=False)
    data.check_rgb_source(alexnet, LPIPS_ALEX_SHA)
    pretrained = torch.load(alexnet, map_location="cpu", weights_only=False)
    model.net.load_state_dict({k: pretrained["features." + k.split(".", 1)[1]]
                               for k in model.net.state_dict()}, strict=True)
    return model.to(device).eval().requires_grad_(False)


def image_sha_rgb(image):
    from hashlib import sha256

    return sha256(image.tobytes()).hexdigest()


def summarize(rows, comparisons):
    fields = [key for key in rows[0]["scores"]["standard"] if key != "seam_center_yx"]
    arms = rows[0]["scores"].keys()
    reports = {}
    for category in ("all", *data.CATEGORIES):
        group = [row for row in rows if category == "all" or row["category"] == category]
        if not group:
            continue
        result = {}
        for arm in arms:
            result[arm] = {}
            for field in fields:
                x = [r["scores"][arm][field] for r in group if r["scores"][arm][field] is not None]
                result[arm][field] = dict(n=len(x), mean=average(np.asarray(x)))
        for a, b in comparisons:
            report = {}
            for field in fields:
                parts = defaultdict(list)
                for row in group:
                    x, y = row["scores"][a][field], row["scores"][b][field]
                    if x is not None and y is not None:
                        parts[row["category"]].append(x - y)
                rng = np.random.default_rng(42)
                n = sum(map(len, parts.values()))
                if n == 0:
                    report[field] = dict(n=0, mean=None, ci95=None)
                    continue
                draw = sum(rng.choice(v, size=(10000, len(v))).sum(axis=1) for v in parts.values()) / n
                report[field] = dict(n=n, mean=sum(map(sum, parts.values())) / n,
                                     ci95=np.quantile(draw, (0.025, 0.975)).tolist())
            result[f"{a}_minus_{b}"] = report
        reports[category] = result
    return reports


def case_scores(base, args, pair, images, lpips=None):
    mask = data.get_mask(args.run, pair)
    distance, _, support = edge_geometry(mask)
    truth = np.asarray(data.rgb(args.data / pair["gt"]))
    swatch_path = args.run / "references" / f"{pair['reference_case']}.png"
    swatch = np.asarray(data.rgb(swatch_path), dtype=np.float32) / 255
    reference = rgb2lab(swatch).reshape(-1, 3).mean(axis=0)
    return dict(case_id=pair["case_id"], category=pair["category"],
                scores={arm: scores(image, truth, reference, mask, distance, support, base, lpips)
                        for arm, image in images.items()},
                rgb_sha256={arm: image_sha_rgb(image) for arm, image in images.items()})


def profile_archived(args, manifest, manifest_hash):
    rows = []
    for pair in manifest["pairs"]:
        if pair["split"] == "dev":
            path = args.run / "archived_off" / f"{pair['case_id']}.png"
            data.check_rgb_source(path, pair["archived_off_sha256"])
            base = np.asarray(data.rgb(path))
            rows.append(case_scores(base, args, pair, {"standard": base}))
    write(args.run / "archived_edge_per_pair.json", rows)
    write(args.run / "archived_edge_scores.json", dict(pairs=len(rows), manifest_sha256=manifest_hash,
                                                       groups=summarize(rows, ()), unet_forwards=0,
                                                       optimizer_updates=0))
    print("VAE_EDGE_ARCHIVED_RGB_SCORED", len(rows), flush=True)


def branch_for(args, arm, manifest_hash):
    folder = args.run / "training" / arm
    choice = read(folder / "selection.json")["selected"]["step"]
    path = folder / f"step{choice:04d}.pt"
    payload = torch.load(path, map_location="cpu", weights_only=True)
    if payload["contract"]["manifest_sha256"] != manifest_hash or payload["contract"]["arm"] != arm:
        raise ValueError(f"Checkpoint does not belong to this evaluation: {path}")
    branch = EdgeResidual()
    branch.load_state_dict(payload["branch"], strict=True)
    return branch.to(args.device).eval(), dict(step=choice, sha256=sha(path))


def decoded_images(args, vae, pair, branches, manifest_hash):
    from tools.e20_vae_edge_run import batch_item

    cond, _ = batch_item(args, pair, args.device)
    path = data.latent_path(args.run, "gen", pair)
    z = data.cached_latent(args.run, pair, "gen", manifest_hash).to(vae.decoder.conv_out.weight)
    raw, features = frozen_decode_features(vae, z)
    frames = {"standard": raw}
    for arm, branch in branches.items():
        frames[arm] = project_residual(vae.decoder.conv_out, raw, features, branch, cond["sketch"],
                                       cond["signed_distance"], cond["gate"], arm != "data")
    pixels = {arm: (to_rgb(frame)[0].permute(1, 2, 0).cpu().numpy() * 255).round().astype(np.uint8)
              for arm, frame in frames.items()}
    return pixels, sha(path)


def save_frames(folder, case, frames):
    for arm, frame in frames.items():
        path = folder / "images" / arm / (case + ".png")
        path.parent.mkdir(parents=True, exist_ok=True)
        Image.fromarray(frame).save(path)


def show_tiles(path, labeled, box, magnify):
    width, height = ((box[i + 2] - box[i]) * magnify for i in (0, 1))
    sheet = Image.new("RGB", (width * len(labeled), height + 22), "white")
    caption = ImageDraw.Draw(sheet)
    for i, (label, frame) in enumerate(labeled.items()):
        view = Image.fromarray(frame).crop(box).resize((width, height), Image.Resampling.NEAREST)
        sheet.paste(view, (i * width, 22))
        caption.text((i * width + 4, 4), label, fill="black")
    path.parent.mkdir(parents=True, exist_ok=True)
    sheet.save(path)


def show_pairs(folder, rows, pairs, args, arms, straps):
    by_case = {p["case_id"]: p for p in pairs}
    worst = sorted(rows, key=lambda r: -r["scores"]["standard"]["delta_e_to_photo"])[:12]
    for kind, selection in (("seams", worst), ("straps", [r for r in rows if r["case_id"] in straps])):
        for row in selection:
            case = row["case_id"]
            images = {"real": np.asarray(data.rgb(args.data / by_case[case]["gt"]))}
            images.update({a: np.asarray(data.rgb(folder / "images" / a / f"{case}.png")) for a in arms})
            if kind == "seams":
                center = row["scores"]["guided"]["seam_center_yx"]
                if center is None:
                    continue
                y, x = center
                x = max(0, min(x - 40, data.SIZE[0] - 80))
                y = max(0, min(y - 32, data.SIZE[1] - 64))
                box, zoom = (x, y, x + 80, y + 64), 4
            else:
                box, zoom = (42, 0, data.SIZE[0] - 42, 170), 2
            show_tiles(folder / "visuals" / kind / f"{case}.png", images, box, zoom)


def palette_scores(args, vae, pairs, branches, folder, manifest_hash):
    result = defaultdict(dict)
    for pair in pairs:
        images, digest = decoded_images(args, vae, pair, branches, manifest_hash)
        save_frames(folder, pair["case_id"], images)
        mask = data.get_mask(args.run, pair)
        d, _, support = edge_geometry(mask)
        edge = (d > 0) & support
        old = np.asarray(pair["source_swatch_lab"])[1:]
        new = np.asarray(pair["other_swatch_lab"])[1:]
        direction = (new - old) / max(np.linalg.norm(new - old), 1e-6)
        stats = {}
        for name, image in images.items():
            if ((image != images["standard"]).any(axis=2) & ~support).any():
                raise RuntimeError("Palette render escaped the allowed RGB support.")
            lab = rgb2lab(image.astype(np.float32) / 255)
            cloth_ab = lab[mask].mean(axis=0)[1:]
            edge_ab = lab[edge].mean(axis=0)[1:] if edge.any() else cloth_ab
            stats[name] = dict(projection_to_new_swatch=float((cloth_ab - old) @ direction),
                               tcf_to_old_ab=float(np.linalg.norm(cloth_ab - old)),
                               tcf_to_new_ab=float(np.linalg.norm(cloth_ab - new)),
                               edge_projection=float((edge_ab - old) @ direction))
        result[pair["source_case"]][pair["endpoint"]] = dict(case=pair["case_id"], scores=stats, latent_sha256=digest)

    summary = {}
    for arm in ("standard", *branches):
        response, reversal, both = [], [], []
        for case, endpoints in result.items():
            a, b = (endpoints[name]["scores"][arm] for name in ("original", "swap"))
            base = endpoints["swap"]["scores"]["standard"]
            response.append(b["projection_to_new_swatch"] - a["projection_to_new_swatch"])
            reversal.append(base["edge_projection"] - b["edge_projection"])
            both.append(a["tcf_to_old_ab"] < a["tcf_to_new_ab"] and b["tcf_to_new_ab"] < b["tcf_to_old_ab"])
            if arm == "guided":
                tiles = {}
                for name in ("original", "swap"):
                    item = endpoints[name]["case"]
                    for display in ("standard", "guided"):
                        tiles[f"{name} {display}"] = np.asarray(data.rgb(folder / "images" / display / f"{item}.png"))
                show_tiles(folder / "visuals" / "palette" / f"{case}.png", tiles, (0, 0, *data.SIZE), 1)
        summary[arm] = dict(n=len(response), colour_response=float(np.mean(response)),
                            edge_pull_to_old=float(np.mean(reversal)), correct_both=sum(both))
    write(folder / "palette_scores.json", dict(groups=summary, per_pair=result))


@torch.inference_mode()
def evaluate(args, vae, manifest, manifest_hash):
    modes = ("data", "guided", "naive") if args.include_naive else ("data", "guided")
    weights, metadata = {}, {}
    for mode in modes:
        weights[mode], metadata[mode] = branch_for(args, mode, manifest_hash)
    lpips = load_lpips(args.alexnet, args.device)
    folder = args.run / "evaluation" / args.phase
    cohort = [p for p in manifest["pairs"] if p["split"] == args.phase]
    rows = []
    for index, pair in enumerate(cohort, 1):
        frames, digest = decoded_images(args, vae, pair, weights, manifest_hash)
        save_frames(folder, pair["case_id"], frames)
        row = case_scores(frames["standard"], args, pair, frames, lpips)
        row["latent_sha256"] = digest
        if pair["split"] == "dev":
            archive = args.run / "archived_off" / f"{pair['case_id']}.png"
            archived = np.asarray(data.rgb(archive))
            row["archived_off_rgb_equal"] = bool(np.array_equal(frames["standard"], archived))
        rows.append(row)
        if index % 16 == 0:
            print("VAE_EDGE_SCORED", args.phase, index, len(cohort), flush=True)
    contrasts = [("data", "standard"), ("guided", "standard"), ("guided", "data")]
    if args.include_naive:
        contrasts.append(("guided", "naive"))
    write(folder / "per_pair.json", rows)
    write(folder / "scores.json", dict(pairs=len(rows), checkpoints=metadata, manifest_sha256=manifest_hash,
                                      groups=summarize(rows, contrasts), per_case_shared_latent=True))
    if args.phase == "dev":
        show_pairs(folder, rows, cohort, args, ("standard", *modes), set(manifest["straps"]))
        switches = [p for p in manifest["pairs"] if p["split"] == "palette"]
        palette_scores(args, vae, switches, weights, folder, manifest_hash)
    print("VAE_EDGE_EVAL_COMPLETE", args.phase, len(rows), flush=True)
