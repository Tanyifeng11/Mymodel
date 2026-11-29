"""Submit the BF experiment Slurm dependency chain once per model and attempt."""
import argparse
import fcntl
import json
import os
from pathlib import Path
import shlex
import subprocess


DIRECTORIES = {"controlnet": "BF-ControlNet-Sketch", "unicontrolnet": "BF-Uni-ControlNet",
               "t2iadapter": "BF-T2I-Adapter"}


def command(parts):
    return subprocess.check_output([str(p) for p in parts], text=True).strip()


def shell(parts):
    return " ".join(shlex.quote(str(p)) for p in parts)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("model", choices=DIRECTORIES)
    parser.add_argument("--attempt", type=int, default=1)
    parser.add_argument("--existing-smoke", help="Existing job covering resume, rendering and scoring")
    parser.add_argument("--render-shards", type=int, default=24)
    parser.add_argument("--render-concurrency", type=int, default=4)
    a = parser.parse_args()
    root = Path.home() / DIRECTORIES[a.model]
    run = root / "run-20261129"
    logs = run / "logs"
    logs.mkdir(parents=True, exist_ok=True)
    live = Path(__file__).resolve().parent
    revision = command(["git", "-C", live, "rev-parse", "HEAD"])
    suite = root / "revisions" / revision
    lock = (run / "submission.lock").open("a")
    fcntl.flock(lock, fcntl.LOCK_EX)
    if not suite.exists():
        suite.parent.mkdir(exist_ok=True)
        command(["git", "-C", live, "worktree", "add", "--detach", suite, revision])
    bundle = run / ("jobs-%d.json" % a.attempt)
    data = json.loads(bundle.read_text()) if bundle.exists() else dict(model=a.model, revision=revision, jobs={})
    if data["revision"] != revision:
        raise RuntimeError("Existing attempt uses another code revision. Inspect state before a new attempt.")
    jobs = data["jobs"]
    def record(name, job):
        jobs[name] = job
        tmp = bundle.with_suffix(".tmp")
        tmp.write_text(json.dumps(data, indent=2) + "\n")
        os.replace(tmp, bundle)
        print(name, job, flush=True)
        return job

    def submit(name, cmd, after=None, gpus=2, hours=48, array=False):
        if name in jobs:
            return jobs[name]
        opts = ["sbatch", "--parsable", "--partition=" + ("gpu" if gpus else "cpu"),
                "--nodes=1", "--ntasks=1", "--cpus-per-task=" + str(8 if gpus or name == "archive" else 2),
                "--mem=" + ("72G" if gpus == 2 else "40G"),
                "--time=%d:00:00" % hours, "--job-name=bf3-%s-%s" % (a.model[:3], name),
                "--output=" + str(logs / (name + ("-%A_%a.log" if array else "-%j.log"))),
                "--export=ALL,BF_SUITE=%s,BF_TRAIN_GPUS=%s,BF_RENDER_SHARDS=%s" %
                (suite, 2 if gpus == 2 and a.model == "controlnet" else 1,
                 a.render_shards if array else 1)]
        if gpus:
            opts.append("--gres=gpu:A30:" + str(gpus))
        if after:
            opts.extend(["--dependency=afterok:" + after, "--kill-on-invalid-dep=yes"])
        if array:
            opts.append("--array=0-%d%%%d" % (a.render_shards - 1, a.render_concurrency))
        job = command(opts + ["--wrap=" + cmd]).split(";")[0]
        if not job.isdigit():
            raise ValueError("Unexpected sbatch response: " + job)
        return record(name, job)

    worker = ["bash", suite / "run.sh", a.model]
    pair = ["bash", suite / "paired_train.sh", a.model]
    if a.existing_smoke and "smoke" not in jobs:
        if not a.existing_smoke.isdigit():
            raise ValueError("Expected Slurm job ID")
        record("smoke", a.existing_smoke)
    if a.model == "controlnet":
        smoke = " && ".join(shell(worker + [stage] + sub) for stage, sub in [
            ("smoke-train", ["single", 1]), ("smoke-train", ["single", 2]),
            ("smoke-render", []), ("smoke-score", [])])
        targets = (5000, 10000, 15000, 20000, 25000, 28365)
    else:
        smoke = shell(pair + ["smoke"])
        targets = (3500, 7000, 10500, 0)  # 0 lets each branch end at its own exact budget.
    previous = submit("smoke", smoke, hours=3)
    for i, end in enumerate(targets, 1):
        work = worker + ["train", "single", end] if a.model == "controlnet" else pair + ["formal", end]
        previous = submit("train%d" % i, shell(work), after=previous, hours=72)
    rendered = submit("render", shell(worker + ["render"]), after=previous, gpus=1, array=True, hours=40)
    scored = submit("score", shell(worker + ["score"]), after=rendered, gpus=1, hours=20)
    submit("archive", shell([Path.home() / ".conda/envs/Mymodel/bin/python",
                             suite / "archive_results.py", "pack", a.model]), after=scored, gpus=0, hours=12)


if __name__ == "__main__":
    main()
