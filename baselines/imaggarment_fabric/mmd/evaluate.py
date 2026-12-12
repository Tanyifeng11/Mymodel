"""Score official and target-disjoint MMD panels with the same algorithms as ControlNet + IP-Adapter."""
import csv
import json
import math
from pathlib import Path
from types import SimpleNamespace

import numpy as np
import torch
import torch.nn.functional as F
from PIL import Image

from ..common import NAME, ROOT as OUT, read, write, sha
from .manifest import ROOT, OUTPUT
from . import score_existing as shared

HERE = Path(__file__).resolve().parent
CLIP_SHA = "40d365715913c9da98579312b702a82c18be219cc2a73407c4526f58eba950af"
BAND = "deep_interior_lstar_band_mae"
CS = "cs_mmd_caption_x100"


def verified_weights():
    generation = read(OUT / "generation/complete.json")
    if not generation["passed"] or generation["outputs"] != 1059 or generation["GT_used_in_inference"]:
        raise ValueError("Full generation is incomplete")
    for stage in ("color", "gam"):
        path = OUT / "training" / stage / "final.pt"
        done = read(path.parent / "complete.json")
        saved = generation["checkpoints"][stage]
        if not (done["passed"] and done["world"] == 2 and done["updates"] == saved["updates"] == 37500
                and sha(path) == done["checkpoint_sha256"] == saved["sha256"]):
            raise ValueError("Incomplete training: " + stage)
    return generation["checkpoints"]


def summarize(rows, generated, real, device):
    from pytorch_fid.fid_score import calculate_frechet_distance
    fid = calculate_frechet_distance(generated.mean(0,dtype=np.float64),np.cov(generated,rowvar=False),
                                      real.mean(0,dtype=np.float64),np.cov(real,rowvar=False))
    result = {"fid":float(fid),"kid_unscaled":shared.coverage_kid(generated,real,device,128)}
    counts = {key:len(rows) for key in result}
    for key in ["tcf_lab","contour_f1","silhouette_iou","lpips","leak",CS,BAND]:
        vals = [row[key] for row in rows if row[key] is not None]
        counts[key] = len(vals)
        result[key] = math.fsum(vals)/len(vals) if vals else None
    if any(v is not None and not math.isfinite(v) for v in result.values()):
        raise ValueError("指标含非有限值")
    return {"n":len(rows),"metrics":result,"valid_counts":counts}


@torch.inference_mode()
def score(device="cuda"):
    receipts = verified_weights()
    source = read(OUTPUT / "test.json")
    protocol = dict(weights=receipts, training_protocol_sha256=sha(OUT / "protocol.json"),
                    caption="MMD official per-item caption", size_wh=[384,512], sampler="DDIM",
                    steps=50, cfg=7.0, sketch_scale=0.6, ipa_scale=1.0, lem=False)
    write(OUT / "render_protocol.json", protocol)
    overlapping = set(read(OUTPUT/"splits.json")["test_targets_also_in_train"])
    inputs = []
    conditions = read(OUT / "datasets/generation.json")
    if len(source) != 1059 or len(conditions) != len(source):
        raise ValueError("Incomplete test split")
    for row, condition in zip(source, conditions):
        path = OUT / "outputs" / NAME / "original" / (row["id"] + ".png")
        metadata = read(path.with_suffix(".json"))
        digest = sha(path)
        if (condition["id"] != row["id"] or condition["caption"] != row["caption"]
                or any(metadata[k] != v for k,v in condition.items()) or metadata["output_sha256"] != digest
                or metadata["checkpoints"] != receipts or metadata["GT_used_in_inference"]):
            raise ValueError("Unexpected generation receipt: " + row["id"])
        inputs.append(dict(product_id=row["id"], category="MMDGarment", gen_path=str(path),
                           photo_path=str(ROOT/row["cloth"]), sketch_path=str(ROOT/row["sketch"]),
                           swatch_path=str(ROOT/row["texture"]), digest=digest))
    return score_records(source, inputs, overlapping, output=OUT, model=NAME,
                         render_protocol=OUT/"render_protocol.json",
                         training={"color_epochs": 50, "gam_epochs": 50}, device=device)


@torch.inference_mode()
def score_records(source, inputs, overlapping, *, output, model, render_protocol, training, device="cuda"):
    """对已校验的同一批生成图计算全量与无相同训练目标图两组指标。"""
    import clip
    from .score_band_mae import score_product

    masks_file = HERE/"garment_mask_utils.py"
    masks = shared.load_masks(masks_file)
    torch.backends.cuda.matmul.allow_tf32 = False
    torch.backends.cudnn.allow_tf32 = False
    torch.backends.cudnn.benchmark = False
    torch_home = Path.home() / "MAGDiff/models/torch"
    inception, lpips, hashes = shared.offline_models(SimpleNamespace(torch_home=torch_home,device=device))
    clip_path = Path.home()/".cache/clip/ViT-B-32.pt"
    if sha(clip_path) != CLIP_SHA:
        raise ValueError("CLIP ViT-B/32 权重不符")
    clip_model, preprocess = clip.load(str(clip_path),device=device,jit=False)
    clip_model = clip_model.float().eval()
    loader = torch.utils.data.DataLoader(shared.ArchivedPairs(inputs,masks_file),batch_size=8,
                                         num_workers=2,shuffle=False,collate_fn=shared.collate)
    generated, real, per_image = [], [], []
    for base, gen, gt in loader:
        gen = gen.to(device,torch.float32).div_(255)
        gt = gt.to(device,torch.float32).div_(255)
        generated.append(inception(gen)[0].flatten(1).cpu().numpy())
        real.append(inception(gt)[0].flatten(1).cpu().numpy())
        distances = lpips(2*gen-1,2*gt-1).flatten().cpu().tolist()
        start = len(per_image)
        batch = inputs[start:start+len(base)]
        images = []
        for pair in batch:
            with Image.open(pair["gen_path"]) as im:
                images.append(preprocess(im.convert("RGB")))
        captions = [row["caption"] for row in source[start:start+len(base)]]
        encoded_text = clip_model.encode_text(clip.tokenize(captions,truncate=True).to(device))
        encoded_image = clip_model.encode_image(torch.stack(images).to(device))
        cosine = 100*(F.normalize(encoded_text.float(),dim=-1)*F.normalize(encoded_image.float(),dim=-1)).sum(-1)
        for pair,item,distance,cs,caption in zip(batch,base,distances,cosine.cpu().tolist(),captions):
            key = ("MMDGarment",pair["product_id"])
            regions, values = score_product(shared,masks,{"MMD":{key:(Path(pair["gen_path"]),pair["digest"])}},key,pair)
            per_image.append({"id":key[1],"caption":caption,"target_also_in_training_split":key[1] in overlapping,
                              "generated_sha256":pair["digest"], **item, "lpips":distance,
                              CS:cs,BAND:values[0][-1],"deep_interior_pixels":regions[2]})
        if len(per_image)%128 < len(base):
            print("score",len(per_image),len(inputs),flush=True)
    a,b = np.concatenate(generated), np.concatenate(real)
    if len(per_image)!=1059 or a.shape!=b.shape or a.shape!=(1059,2048):
        raise ValueError("全量评测未通过")
    panels = {"all_official":summarize(per_image,a,b,device)}
    keep = [i for i,row in enumerate(per_image) if not row["target_also_in_training_split"]]
    if len(keep) != 820:
        raise ValueError("Target-disjoint count differs from 820")
    panels["no_identical_train_target"] = summarize([per_image[i] for i in keep],a[keep],b[keep],device)
    scores = output/"scores"
    scores.mkdir(parents=True, exist_ok=True)
    def table(name, rows):
        path = scores/name
        tmp = path.with_suffix(".tmp")
        with tmp.open("w",newline="",encoding="utf-8-sig") as stream:
            writer = csv.DictWriter(stream,fieldnames=list(rows[0]))
            writer.writeheader()
            writer.writerows(rows)
        tmp.replace(path)
    table("per_image.csv",per_image)
    table("summary.csv",[{"dataset":"MMDGarment","split":"test","cohort":k,"epochs":100,"n":v["n"],**v["metrics"]}
                         for k,v in panels.items()])
    summary = dict(model=model, dataset="MMDGarment",split="test",epochs=100, **training,
                   **panels["all_official"],cohorts=panels,cs_reference="MMD official per-item English caption",
                   test_target_duplicates_in_official_train=len(overlapping),
                   cs_model="OpenAI CLIP ViT-B/32, cosine x100, unclipped, 77-token limit",
                   evaluator_sha256=sha(__file__),shared_scorer_sha256=sha(shared.__file__),
                   band_scorer_sha256=sha(HERE/"score_band_mae.py"),masks_sha256=sha(masks_file),
                   eval_weights={**hashes,"ViT-B-32.pt":CLIP_SHA},render_protocol_sha256=sha(render_protocol),
                   files_sha256={f:sha(scores/f) for f in ("summary.csv","per_image.csv")})
    publish_summary = scores/"summary.json"
    temp_summary = publish_summary.with_suffix(".tmp")
    temp_summary.write_text(json.dumps(summary, ensure_ascii=False, indent=2, allow_nan=False)+"\n", encoding="utf-8")
    temp_summary.replace(publish_summary)
    print(panels,flush=True)
    return summary


if __name__ == "__main__":
    score()
