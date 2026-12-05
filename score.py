"""Score the registered BF four-category garment test, or verify an existing smoke receipt."""

import argparse
import csv
import datetime
import hashlib
import importlib.util
import json
import os
import socket
import sys
import tempfile
from collections import Counter
from importlib.metadata import version
from pathlib import Path

SCORER = "8ea08cab42b8de56fbbf11cc398561992cd3b8971b63a79f84ed1ef1edbb4b53"
MASKS = "ee3896f75b25e485ee36ed4c0c9bcbb858bf8c6fe4211270c8e4ef45ae9b9c50"
OFFICIAL_IDS = "aef964c447574f7bb3cc040933f78a824a3c71d8d979ebc49b82a55cd4c5fd0f"
COUNTS = {"dress": 2531, "outwear": 2832, "pants": 2531, "top": 5307}
OFFLINE_WEIGHTS = {
    "alexnet-owt-7be5be79.pth": "7be5be791159472b1fbf3c69796f7cb30dca7ad8466c2df70058c37116cdee02",
    "pt_inception-2015-12-05-6726825d.pth": "6726825d0af5f729cebd5821db510b11b1cfad8faad88a03f1befd49fb9129b2",
}
CHUNK_SIZE = 512


def sha(path):
    digest = hashlib.sha256()
    with Path(path).open("rb") as stream:
        for block in iter(lambda: stream.read(8 * 1024**2), b""):
            digest.update(block)
    return digest.hexdigest()


def as_json(value):
    return json.dumps(value, ensure_ascii=False, sort_keys=True, allow_nan=False)


def atomic(path, write):
    with tempfile.NamedTemporaryFile(dir=path.parent, delete=False) as stream:
        temporary = Path(stream.name)
    try:
        write(temporary)
        os.replace(temporary, path)
    finally:
        temporary.unlink(missing_ok=True)


def json_out(path, value):
    atomic(path, lambda tmp: tmp.write_text(as_json(value) + "\n", encoding="utf-8"))


def import_scorer(folder):
    source = folder / "score_existing.py"
    if sha(source) != SCORER or sha(folder / "garment_mask_utils.py") != MASKS:
        raise ValueError("The BF scoring or mask implementation differs from the registered version")
    # The cluster bundle can carry the offline pytorch-fid package in fidlib/.
    sys.path[:0] = [str(folder / "fidlib"), str(folder)]
    # Use the actual filename as import name so spawned DataLoader workers can import it.
    spec = importlib.util.spec_from_file_location("score_existing", source)
    module = importlib.util.module_from_spec(spec)
    sys.modules[spec.name] = module
    spec.loader.exec_module(module)
    return module


def read_records(args):
    records = []
    with args.manifest.open(encoding="utf-8-sig") as stream:
        for line in stream:
            if not line.strip():
                continue
            x = json.loads(line)
            uid, category = str(x["id"]), x["category"]
            if not uid or "/" in uid or "\\" in uid or uid in (".", "..") or category not in COUNTS:
                raise ValueError(f"Invalid scoring ID/category: {uid} {category}")
            records.append(dict(product_id=uid, category=category,
                gen_path=str(args.images / category / (uid + ".png")), photo_path=x["target"],
                sketch_path=x["sketch"], swatch_path=x["swatch"]))
    ids = [r["product_id"] for r in records]
    if not ids or len(set(ids)) != len(ids):
        raise ValueError("Empty manifest or duplicate product IDs")
    keys = sorted(r["category"] + "/" + r["product_id"] for r in records)
    population = hashlib.sha256(("\n".join(keys) + "\n").encode()).hexdigest()
    if not args.smoke and (population != OFFICIAL_IDS or Counter(r["category"] for r in records) != COUNTS):
        raise ValueError("Formal scoring requires the frozen 13,201 four-category BF test products")
    registration = json.loads((args.manifest.parent / "registration_four.json").read_text(encoding="utf-8"))
    key = "smoke_test_four" if args.smoke else "test_four"
    if registration["population_sha256"] != OFFICIAL_IDS or registration["sha256"][key] != sha(args.manifest):
        raise ValueError("Scoring inputs differ from the frozen four-category registration")
    return records, population


def input_signature(records):
    digest = hashlib.sha256()
    generated = []
    for row in records:
        for key in ("gen_path", "photo_path", "sketch_path", "swatch_path"):
            value = sha(row[key])
            digest.update(bytes.fromhex(value))
            if key == "gen_path":
                generated.append(value)
    return digest.hexdigest(), generated


def extract_chunk(shared, args, records, models):
    import numpy as np
    import torch
    extractor, perceptual = models
    dataset = shared.ArchivedPairs(records, args.scorer_dir / "garment_mask_utils.py")
    loader = torch.utils.data.DataLoader(dataset, batch_size=args.batch_size,
                 num_workers=args.workers, shuffle=False, collate_fn=shared.collate,
                 multiprocessing_context="spawn" if args.workers and args.device.startswith("cuda") else None)
    scored, features, targets = [], [], []
    with torch.inference_mode():
        for metrics, gen, gt in loader:
            gen = gen.to(args.device, dtype=torch.float32).div_(255)
            gt = gt.to(args.device, dtype=torch.float32).div_(255)
            distances = perceptual(2 * gen - 1, 2 * gt - 1).flatten().cpu().tolist()
            for image, target in ((gen, features), (gt, targets)):
                target.append(extractor(image)[0].flatten(1).cpu().numpy())
            for values, distance in zip(metrics, distances):
                row = records[len(scored)]
                values.update(product_id=row["product_id"], category=row["category"], lpips=distance)
                if any(values[k] is not None and not np.isfinite(values[k]) for k in shared.METRICS):
                    raise ValueError("Nonfinite paired metric for " + row["product_id"])
                scored.append(values)
    f, g = np.concatenate(features), np.concatenate(targets)
    if f.shape != (len(records), 2048) or g.shape != f.shape or not (np.isfinite(f).all() and np.isfinite(g).all()):
        raise ValueError("Incomplete or nonfinite Inception features")
    return scored, f, g


def write_npz(path, **values):
    import numpy as np
    def write(temporary):
        with temporary.open("wb") as stream:
            np.savez(stream, **values)
    atomic(path, write)


def scores_for_panel(shared, args, scored, features, targets, indices):
    import numpy as np
    rows = [scored[i] for i in indices]
    summary = {"n": len(rows), "counts_by_category": dict(Counter(r["category"] for r in rows)),
               "per_product_metrics": shared.means(rows),
               "fid": None, "fid_n": 0, "kid_unscaled": None, "kid_n": 0}
    if not args.smoke:
        from pytorch_fid.fid_score import calculate_frechet_distance
        f, g = features[indices], targets[indices]
        summary["fid"] = float(calculate_frechet_distance(
            f.mean(axis=0, dtype=np.float64), np.cov(f, rowvar=False),
            g.mean(axis=0, dtype=np.float64), np.cov(g, rowvar=False)))
        summary["kid_unscaled"] = shared.coverage_kid(f, g, args.device, args.kernel_block_size)
        summary["fid_n"] = summary["kid_n"] = len(rows)
    return summary


def chunks_for(total, rank, world):
    start = total * rank // world
    end = total * (rank + 1) // world
    return [(i, min(i + CHUNK_SIZE, end)) for i in range(start, end, CHUNK_SIZE)]


def bind_worker(args):
    import torch
    import torch.distributed as dist
    rank = int(os.getenv("RANK", "0"))
    local = int(os.getenv("LOCAL_RANK", "0"))
    args.world = world = int(os.getenv("WORLD_SIZE", "1"))
    if args.device == "cpu" and world == 1:
        return 0, {"rank":0, "device":"cpu", "name":"CPU", "node":socket.gethostname(),
                   "job_id":os.getenv("SLURM_JOB_ID")}
    if not (args.device == "cuda" and torch.cuda.is_available() and world in (1, 2, 4) and
            int(os.getenv("LOCAL_WORLD_SIZE", "1")) == world and rank == local and
            0 <= rank < world and torch.cuda.device_count() == world):
        raise ValueError("Use one visible GPU or launch one process per GPU on a single two- or four-GPU allocation")
    torch.cuda.set_device(local)
    args.device = f"cuda:{local}"
    # Only metadata and synchronization travel over Gloo. All model forwards run
    # on the assigned CUDA device; large feature arrays are shared via atomic chunk files.
    if world > 1:
        dist.init_process_group("gloo", timeout=datetime.timedelta(hours=6))
    visible = os.getenv("CUDA_VISIBLE_DEVICES", "").split(",")
    return rank, {"rank":rank, "device":args.device, "name":torch.cuda.get_device_name(local),
                  "visible_id":visible[local] if len(visible) == world and visible[local] else str(local),
                  "node":socket.gethostname(), "job_id":os.getenv("SLURM_JOB_ID")}


def register(shared, args, population, workers):
    import torch
    root = args.output
    registration_file = args.manifest.parent / "registration_four.json"
    weights = {key: sha(args.torch_home / "hub/checkpoints" / key) for key in OFFLINE_WEIGHTS}
    if weights != OFFLINE_WEIGHTS:
        raise ValueError("Offline Inception/AlexNet checkpoint mismatch")
    protocol = {"model": args.model, "smoke": args.smoke, "manifest_sha256": sha(args.manifest),
        "registration_four_sha256": sha(registration_file),
        "population_sha256": population, "source_image_root": str(args.images.resolve()),
        "mask_sha256": MASKS, "scorer_sha256": SCORER, "suite_score_sha256": sha(__file__),
        "weights_sha256": weights, "geometry_wh": [384, 512], "device": args.device.split(":")[0],
        "gpu": workers[0]["name"] if args.device.startswith("cuda") else None,
        "feature_workers": args.world, "feature_devices": [w["name"] for w in workers],
        "partition": "contiguous manifest intervals; global FID and KID on the ordered union",
        "batch_size": args.batch_size, "tf32": False, "kernel_block_size": args.kernel_block_size,
        "environment": {k: version(k) for k in ("torch","torchvision","Pillow","lpips","numpy","scipy","scikit-image")},
        "pytorch_fid": getattr(__import__("pytorch_fid"), "__version__", None), "opencv": shared.cv2.__version__}
    protocol_path = root / "protocol.json"
    if protocol_path.exists() and json.loads(protocol_path.read_text(encoding="utf-8")) != protocol:
        raise ValueError("Choose a separate score output for a changed protocol")
    if not protocol_path.exists():
        json_out(protocol_path, protocol)
    registered_copy = root / "registration_four.json"
    if not registered_copy.exists():
        atomic(registered_copy, lambda tmp: tmp.write_bytes(registration_file.read_bytes()))
    if sha(registered_copy) != protocol["registration_four_sha256"]:
        raise ValueError("Stored test registration differs from scoring registration")
    (root / ".feature_chunks").mkdir(exist_ok=True)


def chunk_path(root, start, end):
    return root / ".feature_chunks" / f"chunk-{start:06d}-{end:06d}.npz"


def extract_rank(shared, args, records, rank, worker, protocol):
    import numpy as np
    root = args.output
    models = None
    completed = []
    fresh, reused = 0, 0
    for start,end in chunks_for(len(records), rank, args.world):
        part = records[start:end]
        signature, image_hashes = input_signature(part)
        cache = chunk_path(root, start, end)
        marker = cache.with_suffix(".sha256")
        cached_digest = sha(cache) if cache.is_file() and marker.is_file() else None
        common = {"start":start, "end":end, "rank":rank, "protocol":protocol, "input_sha256":signature}
        if cached_digest and marker.read_text(encoding="ascii").strip() == cached_digest:
            with np.load(cache, allow_pickle=False) as saved:
                if json.loads(saved["metadata"].item()) != common:
                    raise ValueError(f"Input or protocol changed for {cache.name}")
            reused += len(part)
        else:
            if models is None:
                feature_model, perceptual, _ = shared.offline_models(args)
                models = feature_model, perceptual
            scored, f, g = extract_chunk(shared, args, part, models)
            for row, digest in zip(scored, image_hashes):
                row["generated_sha256"] = digest
            write_npz(cache, metadata=as_json(common), worker=as_json(worker),
                      rows=as_json(scored), generated=f, real=g)
            cached_digest = sha(cache)
            atomic(marker, lambda tmp: tmp.write_text(cached_digest + "\n", encoding="ascii"))
            fresh += len(part)
        completed.append(dict(start=start,end=end,input_sha256=signature,cache_sha256=cached_digest))
        print(f"rank={rank} device={args.device} manifest[{start}:{end}] fresh={fresh} reused={reused}", flush=True)
    return {"worker":worker, "chunks":completed, "fresh":fresh, "reused":reused}


def merge_chunks(root, records, receipts, protocol):
    import numpy as np
    world = len(receipts)
    features = np.empty((len(records), 2048), dtype=np.float32)
    targets = np.empty_like(features)
    rows, input_digests, provenance = [], [], []
    for rank, receipt in enumerate(receipts):
        bounds = chunks_for(len(records), rank, world)
        entries = receipt["chunks"]
        if (receipt["worker"]["rank"] != rank or [(e["start"], e["end"]) for e in entries] != bounds or
            receipt["fresh"] + receipt["reused"] != sum(end-start for start,end in bounds)):
            raise ValueError(f"Missing/overlapping scoring range on rank {rank}")
        for entry in entries:
            start, end = entry["start"], entry["end"]
            cache = chunk_path(root,start,end)
            if start != len(rows) or sha(cache) != entry["cache_sha256"]:
                raise ValueError(f"Noncontiguous or modified scoring chunk {cache}")
            with np.load(cache, allow_pickle=False) as saved:
                meta = json.loads(saved["metadata"].item())
                expect = {"start":start,"end":end,"rank":rank,"protocol":protocol,
                          "input_sha256":entry["input_sha256"]}
                if meta != expect:
                    raise ValueError(f"Wrong metadata in scoring chunk {cache}")
                block = json.loads(saved["rows"].item())
                indices = [(r["category"],r["product_id"]) for r in records[start:end]]
                if [(r["category"],r["product_id"]) for r in block] != indices:
                    raise ValueError(f"Product IDs / order do not match the manifest in {cache}")
                for key, dest in (("generated",features),("real",targets)):
                    matrix = saved[key]
                    if matrix.dtype != np.float32 or matrix.shape != (end-start,2048) or not np.isfinite(matrix).all():
                        raise ValueError(f"Invalid {key} features in {cache}")
                    dest[start:end] = matrix
                rows.extend(block)
                input_digests.append(meta["input_sha256"])
                origin = json.loads(saved["worker"].item())
                if origin["rank"] != rank or origin["device"] != receipt["worker"]["device"]:
                    raise ValueError(f"Invalid feature extraction device for {cache}")
                provenance.append(dict(start=start,end=end,worker=origin))
    if len(rows) != len(records):
        raise ValueError("Global score requested before every registered product was merged")
    return rows, features, targets, hashlib.sha256("".join(input_digests).encode()).hexdigest(), provenance


def publish(shared, args, records, receipts, protocol):
    import numpy as np
    root = args.output
    metadata, f, g, input_hash, provenance = merge_chunks(root,records,receipts,protocol)
    feature_path, csv_path, summary_path = (root / x for x in ("features.npz", "per_image.csv", "summary.json"))
    if summary_path.exists():
        previous = json.loads(summary_path.read_text(encoding="utf-8"))
        if (previous["input_content_sha256"] != input_hash or previous["protocol_sha256"] != protocol
                or previous["features_sha256"] != sha(feature_path) or previous["per_image_sha256"] != sha(csv_path)):
            raise ValueError("Existing scores or their inputs have changed")
        print(f"Verified complete scores: {summary_path}", flush=True)
        return
    def write_csv(path):
        with path.open("w", newline="", encoding="utf-8") as stream:
            writer = csv.DictWriter(stream, fieldnames=["product_id", "category", "generated_sha256", "mask_source",
                        "mask_pixels", "output_mask_pixels", *shared.METRICS])
            writer.writeheader()
            writer.writerows(metadata)
    atomic(csv_path, write_csv)
    write_npz(feature_path, generated=f, real=g, category=np.asarray([r["category"] for r in metadata]),
              product_id=np.asarray([r["product_id"] for r in metadata]))
    # Neither FID nor KID is additive over shards. Use the original scoring
    # functions exactly once on every paired feature in the registered panel.
    panel = scores_for_panel(shared, args, metadata, f, g, list(range(len(records))))
    result = {"model": args.model, "scope": "smoke" if args.smoke else "official_four_garment_categories",
              "heldout": None, "input_content_sha256": input_hash, "protocol_sha256": protocol,
              "features_sha256": sha(feature_path), "per_image_sha256": sha(csv_path),
              "scoring_ranks": [dict(r["worker"], n=r["fresh"]+r["reused"],
                                     freshly_extracted=r["fresh"], reused=r["reused"]) for r in receipts],
              "feature_shards": provenance, "distribution_rank": 0,
              "panels": {"four_garment_categories": panel}}
    json_out(summary_path, result)
    print(summary_path, flush=True)


def run(args):
    import torch
    import torch.distributed as dist
    shared = import_scorer(args.scorer_dir)
    records, population = read_records(args)
    rank, worker = bind_worker(args)
    lock = None
    try:
        torch.backends.cuda.matmul.allow_tf32 = False
        torch.backends.cudnn.allow_tf32 = False
        torch.backends.cudnn.benchmark = False
        workers = [worker]
        if args.world > 1:
            workers = [None] * args.world
            dist.all_gather_object(workers, worker)
            if len({w["node"] for w in workers}) != 1 or len({w["visible_id"] for w in workers}) != args.world:
                raise ValueError("Expected a distinct visible GPU per scoring rank on one allocated node")
        if rank == 0:
            args.output.mkdir(parents=True, exist_ok=True)
            if os.name == "posix":
                import fcntl
                lock = (args.output / ".score.lock").open("a+")
                fcntl.flock(lock, fcntl.LOCK_EX | fcntl.LOCK_NB)
            register(shared,args,population,workers)
        if args.world > 1:
            dist.barrier()
        protocol = sha(args.output / "protocol.json")
        receipt = extract_rank(shared,args,records,rank,worker,protocol)
        receipts = [receipt]
        if args.world > 1:
            receipts = [None] * args.world
            dist.all_gather_object(receipts, receipt)
            dist.destroy_process_group()
        if rank == 0:
            publish(shared,args,records,receipts,protocol)
    finally:
        if dist.is_initialized():
            dist.destroy_process_group()
        if lock is not None:
            lock.close()


def main():
    if sys.argv[1:2] == ["--verify-smoke"]:
        if len(sys.argv) != 3:
            raise SystemExit("Usage: score.py --verify-smoke EXISTING_SCORE_DIRECTORY")
        root = Path(sys.argv[2])
        summary = json.loads((root / "summary.json").read_text(encoding="utf-8"))
        protocol = json.loads((root / "protocol.json").read_text(encoding="utf-8"))
        panels = summary["panels"]
        if (summary["scope"] != "smoke" or not protocol["smoke"] or summary["model"] != protocol["model"] or
                panels["four_garment_categories"]["counts_by_category"] != dict.fromkeys(COUNTS, 1) or
                panels["four_garment_categories"]["n"] != 4):
            raise ValueError("Unexpected registered smoke configuration or garment count")
        if "five_categories" in panels and (
                panels["five_categories"]["n"] != 5 or
                panels["five_categories"]["counts_by_category"] != dict(dict.fromkeys(COUNTS, 1), bag=1)):
            raise ValueError("Unexpected legacy five-example smoke receipt")
        world = protocol.get("feature_workers")
        if world in (2, 4):
            ranks = summary["scoring_ranks"]
            expected = [(i, f"cuda:{i}", sum(end - start for start, end in chunks_for(4, i, world)))
                        for i in range(world)]
            if ([(r["rank"], r["device"], r["n"]) for r in ranks] != expected or
                    len({r["visible_id"] for r in ranks}) != world or summary["distribution_rank"] != 0):
                raise ValueError("Missing distinct CUDA scoring receipts for all smoke products")
        for name, key in (("protocol.json","protocol_sha256"), ("per_image.csv","per_image_sha256"),
                          ("features.npz","features_sha256")):
            if sha(root/name) != summary[key]:
                raise ValueError("Smoke artifact checksum mismatch: " + name)
        if "registration_four_sha256" in protocol and sha(root/"registration_four.json") != protocol["registration_four_sha256"]:
            raise ValueError("Four-category smoke registration checksum mismatch")
        print("Verified stored smoke artifacts:", root, flush=True)
        return
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--manifest", type=Path, required=True)
    parser.add_argument("--images", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--model", required=True)
    parser.add_argument("--smoke", action="store_true")
    parser.add_argument("--scorer-dir", type=Path,
              default=Path.home() / "BF-Fashion-/eval_output/existing_metrics_20261127_y8OWMr")
    parser.add_argument("--torch-home", type=Path, default=Path.home() / "MAGDiff/models/torch")
    parser.add_argument("--device", choices=("cuda","cpu"), default="cuda")
    parser.add_argument("--batch-size", type=int, default=8)
    parser.add_argument("--workers", type=int, default=2)
    parser.add_argument("--kernel-block-size", type=int, default=256)
    args = parser.parse_args()
    if args.batch_size < 1 or args.kernel_block_size < 1 or args.workers < 0:
        parser.error("Invalid scoring batch/worker configuration")
    run(args)


if __name__ == "__main__":
    main()
