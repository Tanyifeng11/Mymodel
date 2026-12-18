"""Train the MMD DTRS generator with the BF joint-training recipe."""

import argparse
import os
from pathlib import Path

from tools import bf_t3_frozen_core as core
from tools.e2_fft_experiment import read, sha
from tools.mmd_dtrs_data import audit_splits, frozen_write


ARM = "BF-SD-T3"
EPOCHS = 100
EFFECTIVE_BATCH = 8
DECODERS = ("standard", "refiner")
MODEL = "DTRS (joint U-Net, 100 epochs)"
SCORER_REVISION = "91d9b0e49374428e026b4a46025a9dc4c5f40518"
SCORER_HASHES = {
    "evaluate.py": "d0ebffc806366a2c4cd9a2bb22d3628532abc5dbf63d5b89de0512c900dea6cf",
    "score_existing.py": "54fbedfe95ce9e8d224a6e72e26e7921f28c48c334a54548785c1cdfd5b9189a",
    "score_band_mae.py": "e5db524f1007e1dc39a8344fe9a6595d78fd73c0c613e84f36f2685ba9962325",
    "garment_mask_utils.py": "8c0a70013a1e15fd8a8bdd535f9946db07dd60843aaa253d90639f3dd7f342b9",
}


def configure(args):
    core.PROJECT = args.project
    core.ROOT = args.out
    core.E1 = args.previous / "e1/checkpoint-final/joint_model.pt"
    args.training = core.ROOT / "training" / ARM
    args.protocol_path = core.ROOT / "protocol.json"
    args.render_protocol_path = core.ROOT / "render_protocol.json"
    args.vae_path = args.project / "models/stable-diffusion-v1-5/vae"
    args.refiner = args.previous / "vae_single/training/step4000.pt"
    args.scorer_dir = args.fabric / "source/baselines/imaggarment_fabric/mmd"


def prepare(args):
    old = read(args.previous / "dtrs/protocol.json")
    training = args.previous / "data/train.json"
    check = audit_splits(args.audit)
    rows = read(training)
    if [row["id"] for row in rows] != [row["id"] for row in check["train"]]:
        raise ValueError("MMD training IDs differ from the audited split.")
    if sha(training) != old["training_sha256"] or sha(core.E1) != old["e1_sha256"]:
        raise ValueError("The MMD E1 weight or the training manifest differs from the frozen run.")
    if args.out == args.previous or args.previous in args.out.parents:
        raise ValueError("Use a separate output directory for joint training.")
    formal = args.fabric / "run_50_50/manifests"
    official_splits = read(formal / "splits.json")
    official_test = formal / "test.json"
    if sha(official_test) != official_splits["test"]["manifest_sha256"]:
        raise ValueError("Official MMD test manifest checksum differs from the external comparison.")
    official = {row["id"]: row for row in read(official_test)}
    test = check["heldout"]
    if official.keys() != {row["id"] for row in test}:
        raise ValueError("School and external official test lists have different IDs.")
    for row in test:
        uid = row["id"]
        if row["caption"] != official[uid]["caption"] or any(
                row["paths"][role] != official[uid][role] for role in ("cloth", "sketch", "texture")):
            raise ValueError(f"Official input details differ for MMD item {uid}.")
    repeats = set(official_splits["test_targets_also_in_train"])
    if len(repeats) != 239 or not repeats <= official.keys() or len(official) - len(repeats) != 820:
        raise ValueError("The official 820-item subset changed.")
    for filename, expected in SCORER_HASHES.items():
        if sha(args.scorer_dir / filename) != expected:
            raise ValueError(f"External scorer differs from Fabric-GAM: {filename}")
    if any(row["id"] in repeats for row in check["train"]):
        raise ValueError("Official test duplicates appeared in the audited DTRS training list.")
    refiner_selection = read(args.previous / "vae_single/selected.json")
    refiner_sha = sha(args.refiner)
    if refiner_selection["step"] != 4000 or refiner_selection["checkpoint_sha256"] != refiner_sha:
        raise ValueError("The fixed MMD refiner differs from its training receipt.")
    if refiner_sha != read(args.previous / "epoch100/evaluation_protocol.json")["refiner_sha256"]:
        raise ValueError("The fixed refiner differs from the frozen-U-Net 100-epoch control.")

    example = check["heldout"][0]
    for modality, rel in example["paths"].items():
        if sha(args.data / rel) != example["file_sha256"][modality]:
            raise ValueError(f"Wrong MMD data root or audited {modality} file.")
    frozen_write(args.out / "training_manifest.json", rows)
    updates_per_epoch = (len(rows) + EFFECTIVE_BATCH - 1) // EFFECTIVE_BATCH
    protocol = dict(
        model=MODEL, dataset="MMDGarment", arm=ARM, train_samples=len(rows),
        selection_samples=len(check["select"]), effective_batch=EFFECTIVE_BATCH,
        seed=42, epochs=EPOCHS, updates_per_epoch=updates_per_epoch,
        updates=EPOCHS * updates_per_epoch, training_sha256=sha(training),
        e1_sha256=old["e1_sha256"], fusion_initialization="same random initialization as MMD DTRS",
        projections_initialization="zero", interior_weight=0.10, rest_weight=0.03816244801608925,
        joint_training=dict(unet_lr=1e-5, condition_lr=5e-5, optimizer="AdamW8bit",
                            warmup=500, schedule="cosine", precision="bf16 autocast"),
        initialization="MMD E1 and fresh BFM, optimizer starts at update zero",
        frozen="SD VAE, E1 reference U-Net, text encoder, image encoder and unused IP processors",
        heldout_audit_sha256=sha(args.audit / "test_heldout.json"),
        official_test_sha256=sha(official_test),
        scorer_revision=SCORER_REVISION, official_n=1059, target_disjoint_n=820,
        refiner_sha256=refiner_sha,
    )
    frozen_write(args.out / "splits.json", official_splits)
    frozen_write(args.protocol_path, protocol)
    print("MMD_DTRS_JOINT_PREPARED", len(rows), protocol["updates"], flush=True)


def verify_receipt(args, receipt, updates, world):
    record = read(receipt)
    if (record["updates"] != updates or record["world"] != world or
            record["protocol_sha256"] != sha(args.protocol_path)):
        raise ValueError(f"Wrong training receipt: {receipt}")
    return record


def train(args, preflight):
    config = read(args.protocol_path)
    world = int(os.environ.get("WORLD_SIZE", "1"))
    if world != 2:
        raise ValueError("Joint training requires the two allocated GPUs.")
    marker = args.out / "audit/preflight.json" if preflight else args.training / "complete.json"
    expected_updates = 3 if preflight else config["updates"]
    if not marker.is_file():
        core.train(ARM, preflight=preflight, mmd_data=args.data)
    if int(os.environ["RANK"]) == 0:
        verify_receipt(args, marker, expected_updates, world)


def prepare_renders(args):
    from tools.e20_vae_edge_data import VAE_WEIGHTS

    config = read(args.protocol_path)
    args.checkpoint = args.training / f"step{config['updates']:05d}.pt"
    record = verify_receipt(args, args.training / "complete.json", config["updates"], 2)
    if sha(args.checkpoint) != record["checkpoint_sha256"]:
        raise ValueError("The final 100-epoch generator checkpoint failed verification.")
    if sha(args.refiner) != config["refiner_sha256"]:
        raise ValueError("The fixed Refiner weight changed before generation.")
    if sha(args.vae_path / "diffusion_pytorch_model.safetensors") != VAE_WEIGHTS:
        raise ValueError("The standard VAE weight changed.")
    if sha(args.audit / "test_heldout.json") != config["heldout_audit_sha256"]:
        raise ValueError("The MMD test manifest changed.")
    frozen_write(args.render_protocol_path, dict(
        model=MODEL, dataset="MMDGarment", seed=42, ddim_steps=50, cfg=7.0, sketch_scale=0.6,
        b_enabled=False, size_wh=[384, 512], epoch=EPOCHS, checkpoint_sha256=record["checkpoint_sha256"],
        refiner_step=4000, refiner_sha256=config["refiner_sha256"], vae_sha256=VAE_WEIGHTS,
        generation_text="MMD official per-item English caption", split_count=config["official_n"],
        protocol_sha256=sha(args.protocol_path), selected_checkpoint="fixed final epoch"))


def load_frozen_generator(args, checkpoint, config):
    """Load the exported joint U-Net and adapters using the official inference path."""
    import torch
    from tools.m1_evaluation import prepare_inference

    pipe, network = core.load_network(args.device, fresh_fusion=True, train_unet=True)
    weights = torch.load(checkpoint, map_location="cpu", weights_only=True)
    names = {name for name, param in network.named_parameters() if param.requires_grad}
    names.update(name for name, _ in network.named_buffers() if name.startswith("adapter.fusion."))
    if (weights["network"].keys() != names or weights["step"] != config["updates"]
            or weights["protocol_sha256"] != sha(args.protocol_path)):
        raise ValueError("The exported joint generator is incomplete.")
    network.load_trainable(weights["network"])
    del weights
    prepare_inference(args, pipe, network)
    return pipe, network


def render(args):
    import torch
    from PIL import Image
    from tools import mmd_dtrs_evaluate as evaluator
    from tools import mmd_vae_single as refiner
    from tools.e20_vae_fabric_score import pixels
    from tools.e20_vae_fabric_run import standard_decode
    from tools.e2_fft_experiment import write

    rank = int(os.environ["LOCAL_RANK"])
    args.device = f"cuda:{rank}"
    torch.cuda.set_device(rank)
    torch.backends.cuda.matmul.allow_tf32 = False
    torch.backends.cudnn.allow_tf32 = False
    contract = sha(args.render_protocol_path)
    config = read(args.protocol_path)
    checkpoint = args.training / f"step{config['updates']:05d}.pt"
    rows = audit_splits(args.audit)["heldout"][rank::2]
    need = []
    for row in rows:
        uid = row["id"]
        receipt = args.out / "generated/receipts" / f"{uid}.json"
        if receipt.is_file():
            verify_render(args, row, contract)
        else:
            need.append(row)
    if not need:
        return
    refiner.RefinementBlock.forward = torch.backends.cudnn.flags(enabled=False)(refiner.RefinementBlock.forward)
    pipe, network = load_frozen_generator(args, checkpoint, config)
    model = refiner.SinglePassRefiner().to(args.device).eval().requires_grad_(False)
    refiner_state = torch.load(args.refiner, map_location="cpu", weights_only=True)
    model.load_state_dict(refiner_state["weights"], strict=True)
    for variant in (*DECODERS, "receipts"):
        (args.out / "generated" / variant).mkdir(parents=True, exist_ok=True)
    history = args.previous / "dtrs/evaluation/step12760/heldout/receipts"
    try:
        with torch.inference_mode():
            for index, row in enumerate(need, 1):
                uid = row["id"]
                sketch = evaluator.verify_file(args, row, "sketch")
                texture = evaluator.verify_file(args, row, "texture")
                evaluator.verify_file(args, row, "text")
                network.adapter.condition(core.tensor(sketch).to(args.device).half(),
                                          core.tensor(texture).to(args.device).half())
                seed = evaluator.sample_seed(uid)
                pair = dict(case_id=uid, sketch=row["paths"]["sketch"], caption=row["caption"], seed=seed)
                latent, noise = evaluator.image(args, core, pipe, network, pair, network.adapter.features,
                                                output_type="native_vae_latent")
                latent = latent[None]
                prior = read(history / f"{uid}.json")
                if (prior["seed"] != seed or prior["noise_sha256"] != noise
                        or latent.shape != refiner.LATENT_SHAPE or latent.dtype != torch.float16
                        or not torch.isfinite(latent).all() or len(pipe.scheduler.timesteps) != 50):
                    raise ValueError(f"Unexpected MMD latent or sampling noise for {uid}.")
                with Image.open(sketch) as image:
                    mask = evaluator.sketch_to_garment_mask(image.convert("RGB"), evaluator.SIZE)
                if mask is None:
                    mask = torch.zeros(tuple(reversed(evaluator.SIZE)), dtype=torch.bool).numpy()
                safe = torch.from_numpy(refiner.safe_interior(mask))[None, None].to(args.device)
                images = (standard_decode(pipe.vae, latent), model(pipe.vae, latent, safe))
                hashes = {}
                for variant, result in zip(DECODERS, images):
                    output = args.out / "generated" / variant / f"{uid}.png"
                    temporary = output.with_suffix(".tmp")
                    Image.fromarray(pixels(result)).save(temporary, format="PNG")
                    temporary.replace(output)
                    hashes[variant] = sha(output)
                write(args.out / "generated/receipts" / f"{uid}.json", dict(
                    id=uid, seed=seed, noise_sha256=noise, images=hashes,
                    protocol_sha256=contract, ground_truth_used=False))
                if index % 50 == 0 or index == len(need):
                    print("MMD_DTRS_JOINT_RENDER", rank, index, len(need), flush=True)
    finally:
        network.adapter.unbind()


def verify_render(args, row, contract):
    uid = row["id"]
    receipt = read(args.out / "generated/receipts" / f"{uid}.json")
    if (receipt["id"] != uid or receipt["protocol_sha256"] != contract
            or receipt["ground_truth_used"] or
            any(sha(args.out / "generated" / variant / f"{uid}.png") != receipt["images"][variant]
                for variant in DECODERS)):
        raise ValueError(f"Invalid joint DTRS generation receipt for {uid}.")
    return receipt["images"]


def main():
    cli = argparse.ArgumentParser(description=__doc__)
    cli.add_argument("stage", choices=("prepare", "qualify", "train", "prepare-renders", "render", "score"))
    for name in ("project", "previous", "data", "audit", "out", "fabric"):
        cli.add_argument("--" + name, required=True, type=Path)
    args = cli.parse_args()
    configure(args)
    if args.stage == "prepare":
        prepare(args)
    elif args.stage in ("qualify", "train"):
        train(args, preflight=args.stage == "qualify")
    elif args.stage == "prepare-renders":
        prepare_renders(args)
    elif args.stage == "render":
        render(args)
    else:
        from tools.mmd_dtrs_joint_score import score
        score(args)


if __name__ == "__main__":
    main()
