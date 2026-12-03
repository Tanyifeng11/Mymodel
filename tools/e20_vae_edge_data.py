"""Fixed cohorts and CPU caches for the E20 VAE edge experiment."""

from collections import Counter
from hashlib import sha256
from pathlib import Path
import shutil
from tempfile import NamedTemporaryFile

import numpy as np
from PIL import Image
from skimage.color import rgb2lab
import torch

from models.e20_vae_edge import edge_geometry
from tools.e2_fft_experiment import read, sha, write


SIZE = (384, 512)
CATEGORIES = ("dress", "outwear", "pants", "top")
COHORT_SHA = "f047cdd0caac2415c3a21217334f5251e15261c7d2fe497ec434ceac33de041c"
E20_SHA = "292ade058ed8db056ce4d1f01b36e05b07c60935f73783586ca84398d729692a"
VAE_WEIGHTS = "a2b5134f4dbc140d9c11f11cba3233099e00af40f262f136c691fb7d38d2194c"
VAE_CONFIG = "71e72de4814babe76638dd02e1c6ea78643f941714f74205a7bee58689a2a62a"
LATENT_SHAPE = (1, 4, 64, 48)

# The ten bags already identified from real photographs and captions in Experiment 0.
BAGS = {
    "top_161493019", "top_133361717", "top_204053948", "top_135808136", "top_160981897",
    "top_207480533", "top_150054181", "top_79110125", "top_77011887", "top_138872328",
}
STRAPS = {
    "dress_211428834", "dress_179083883", "dress_194686686", "dress_54872775",
    "dress_191235371", "dress_206172053", "dress_84302571", "dress_204644647", "top_161302574",
}
BAG_WORDS = {"handbag", "backpack", "bag", "clutch", "purse", "satchel", "tote"}
CAPTIONS = {"dress": "A dress.", "outwear": "A coat.", "pants": "A pair of pants.", "top": "A top."}


def rgb(path, resample=Image.Resampling.BILINEAR):
    with Image.open(path) as image:
        return image.convert("RGB").resize(SIZE, resample)


def rgb_tensor(image):
    return torch.from_numpy(np.asarray(image).copy()).permute(2, 0, 1).float() / 255


def get_mask(run, pair):
    return np.asarray(rgb(run / "masks" / f"{pair['mask_case']}.png"))[..., 0] > 0


def case_inputs(run, data, pair):
    mask = get_mask(run, pair)
    d, gate, support = edge_geometry(mask)
    gray = np.asarray(rgb(data / pair["sketch"]).convert("L"), dtype=np.float32) / 255
    as_tensor = lambda array: torch.from_numpy(array.copy())[None, None]
    return dict(sketch=as_tensor(gray), signed_distance=as_tensor(np.clip(d / 8, -1, 1)),
                gate=as_tensor(gate), garment=as_tensor(mask), support=as_tensor(support))


def check_rgb_source(path, expected):
    if sha(path) != expected:
        raise ValueError(f"Source file differs from the frozen cohort: {path}")


def verified_copy(source, dest, expected):
    if dest.is_file():
        check_rgb_source(dest, expected)
        return
    check_rgb_source(source, expected)
    dest.parent.mkdir(parents=True, exist_ok=True)
    partial = dest.with_suffix(".tmp")
    shutil.copyfile(source, partial)
    partial.replace(dest)


def atomic_torch(path, payload):
    path.parent.mkdir(parents=True, exist_ok=True)
    with NamedTemporaryFile(dir=path.parent, suffix=".tmp", delete=False) as temporary:
        temp_path = Path(temporary.name)
    try:
        torch.save(payload, temp_path)
        temp_path.replace(path)
    finally:
        temp_path.unlink(missing_ok=True)


def is_garment(pair):
    from re import findall

    return not BAG_WORDS.intersection(findall(r"[a-z]+", pair["caption"].lower()))


def choose_pilot(pool, holdout):
    reserved = {pair["product"] for pair in holdout}
    chosen = []
    for label in CATEGORIES:
        options = sorted(
            (pair for pair in pool if pair["category"] == label and is_garment(pair)
             and pair["product"] not in reserved),
            key=lambda pair: sha256(("e20-vae-edge-v11:" + pair["case_id"]).encode()).hexdigest(),
        )
        if len(options) < 40:
            raise ValueError(f"Fewer than 40 eligible Train-Head pairs for {label}.")
        for index, pair in enumerate(options[:40]):
            if pair["product"] in reserved:
                raise ValueError(f"Duplicate product in the selected pool: {pair['product']}")
            reserved.add(pair["product"])
            chosen.append(dict(pair, split="train" if index < 32 else "select"))
    return chosen


def palette_pairs(run, panel):
    """Select 12 colour switches using swatches alone, before training either arm."""
    chosen = []
    for label in CATEGORIES:
        rows = [p for p in panel if p["category"] == label]
        means = []
        for pair in rows:
            texture = rgb(run / "references" / f"{pair['reference_case']}.png")
            tex = np.asarray(texture.resize((48, 64), Image.Resampling.BOX), dtype=np.float32) / 255
            means.append(rgb2lab(tex).mean(axis=(0, 1)))
        candidates = [
            (float(np.linalg.norm(means[i][1:] - means[j][1:])), first["case_id"], second["case_id"], i, j)
            for i, first in enumerate(rows) for j, second in enumerate(rows) if i < j
        ]
        used = set()
        count = 0
        for gap, _, _, i, j in sorted(candidates, key=lambda item: (-item[0], item[1], item[2])):
            if used.intersection((i, j)):
                continue
            first, donor = rows[i], rows[j]
            base = dict(first, split="palette", caption=CAPTIONS[label], source_case=first["case_id"],
                        other_swatch_lab=means[j].tolist(), source_swatch_lab=means[i].tolist(),
                        swatch_ab_gap=gap, donor_case=donor["case_id"])
            chosen.append(dict(base, case_id=f"{first['case_id']}__original", endpoint="original"))
            chosen.append(dict(
                base, case_id=f"{first['case_id']}__swap", endpoint="swap",
                texture=donor["texture"], reference_hashes=donor["reference_hashes"],
                reference_case=donor["reference_case"],
                input_sha256=dict(first["input_sha256"], texture=donor["input_sha256"]["texture"]),
            ))
            used.update((i, j))
            count += 1
            if count == 3:
                break
        if count != 3:
            raise ValueError(f"Fewer than three palette pairs for {label}.")
    return chosen


def prepare(run, data, cohort_path, step0_path):
    """Bind the panel, the original mask images and the historical B-off RGB frames."""
    check_rgb_source(cohort_path, COHORT_SHA)
    cohort = read(cohort_path)
    if cohort["base_sha256"] != E20_SHA:
        raise ValueError("The cohort is not from E20.")
    entries = []
    for p in (pair for pair in cohort["pairs"] if pair["split"] in ("train", "val")):
        product = Path(p["gt"]).stem.split("_", 1)[0]
        if not product.isdecimal() or p.get("product", product) != product:
            raise ValueError(f"Invalid product identity in the frozen cohort: {p['case_id']}")
        entries.append(dict(p, product=product))
    source = [p for p in entries if p["split"] == "val"]
    if len(source) != 256 or not BAGS <= {p["case_id"] for p in source}:
        raise ValueError("Expected Experiment 0's Val-Dev cohort of 256.")
    panel = [dict(p, split="dev") for p in source if p["case_id"] not in BAGS]
    pool = [p for p in entries if p["split"] == "train"]
    pilot = choose_pilot(pool, source)
    baseline = read(step0_path / "result.json")
    reference = {p["case_id"]: p for p in read(step0_path / "per_pair.json")}
    if baseline["pairs"] != 256 or set(reference) != {p["case_id"] for p in source}:
        raise ValueError("The B-off frames and Val-Dev membership differ.")
    if len(set(baseline["head_sha256"].values())) != 1:
        raise ValueError("The two zero-head controls must have the same weights.")
    b_off_dir = step0_path.parent.parent / "renders" / baseline["head_sha256"]["H2"]

    for pair in pilot + panel:
        case = pair["case_id"]
        pair["mask_case"] = pair["reference_case"] = case
        for field in ("gt", "sketch", "texture"):
            check_rgb_source(data / pair[field], pair["input_sha256"][field])
        verified_copy(cohort_path.parent / "cases" / case / "mask.png",
                      run / "masks" / f"{case}.png", pair["mask_sha256"])
        verified_copy(cohort_path.parent / "cases" / case / "original_ref.png",
                      run / "references" / f"{case}.png", pair["reference_hashes"]["original"])
        if pair["split"] == "dev":
            hashes = reference[case]["pngs"]
            if hashes["H1"] != hashes["H2"]:
                raise ValueError(f"Conflicting archival B-off RGB hashes for {case}.")
            pair["archived_off_sha256"] = hashes["H2"]
            verified_copy(b_off_dir / f"{case}.png", run / "archived_off" / f"{case}.png", hashes["H2"])

    palette = palette_pairs(run, panel)
    for pair in palette:
        pair.pop("archived_off_sha256")
    manifest = dict(cohort_sha256=COHORT_SHA, e20_sha256=E20_SHA, vae_weights_sha256=VAE_WEIGHTS,
                    sampler=cohort["sampler"], seed=42, bags_excluded=sorted(BAGS),
                    straps=sorted(STRAPS), splits=dict(Counter(p["split"] for p in pilot + panel + palette)),
                    pairs=pilot + panel + palette)
    path = run / "manifest.json"
    if path.is_file() and read(path) != manifest:
        raise ValueError(f"The frozen experiment manifest differs: {path}")
    write(path, manifest)
    print("VAE_EDGE_PREPARED", manifest["splits"], sha(path), flush=True)
    return manifest


def load_vae(path, device, dtype):
    from diffusers import AutoencoderKL

    check_rgb_source(path / "config.json", VAE_CONFIG)
    check_rgb_source(path / "diffusion_pytorch_model.safetensors", VAE_WEIGHTS)
    vae = AutoencoderKL.from_pretrained(str(path), local_files_only=True, use_safetensors=True,
                                       low_cpu_mem_usage=False)
    return vae.to(device=device, dtype=dtype).eval().requires_grad_(False)


def latent_path(run, source, pair):
    return run / "latents" / source / f"{pair['case_id']}.pt"


def cached_latent(run, pair, source, manifest_hash):
    path = latent_path(run, source, pair)
    payload = torch.load(path, map_location="cpu", weights_only=True)
    latent = payload["latent"]
    if (payload["case"], payload["manifest_sha256"], payload["space"], payload["source"]) != (
        pair["case_id"], manifest_hash, "vae_native", source
    ) or tuple(latent.shape) != LATENT_SHAPE or not torch.isfinite(latent).all():
        raise ValueError(f"Incompatible latent cache: {path}")
    return latent


def save_latent(run, pair, source, manifest_hash, latent):
    latent = latent.detach().cpu().contiguous()
    if tuple(latent.shape) != LATENT_SHAPE or not torch.isfinite(latent).all():
        raise ValueError(f"Invalid native latent for {pair['case_id']}.")
    atomic_torch(latent_path(run, source, pair),
                 dict(case=pair["case_id"], manifest_sha256=manifest_hash, space="vae_native",
                      source=source, latent=latent))


@torch.inference_mode()
def cache_real(run, data, vae, manifest, manifest_hash):
    anchor = next(vae.parameters())
    pilot = [p for p in manifest["pairs"] if p["split"] in ("train", "select")]
    reused = 0
    for i, pair in enumerate(pilot, 1):
        if latent_path(run, "real", pair).is_file():
            cached_latent(run, pair, "real", manifest_hash)
            reused += 1
        else:
            path = data / pair["gt"]
            check_rgb_source(path, pair["input_sha256"]["gt"])
            x = (rgb_tensor(rgb(path))[None] * 2 - 1).to(anchor)
            z = vae.encode(x).latent_dist.mean
            save_latent(run, pair, "real", manifest_hash, z)
        if i % 16 == 0:
            print("VAE_EDGE_REAL_LATENTS", i, len(pilot), flush=True)
    result = dict(pairs=len(pilot), reused=reused, device=str(anchor.device), dtype=str(anchor.dtype),
                  manifest_sha256=manifest_hash, optimizer_updates=0, unet_forwards=0)
    write(run / "cpu_latents.json", result)
    return result
