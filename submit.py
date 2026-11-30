"""Advance one finite BF comparison under the gpu partition's gpu8 QoS."""

import argparse
import datetime as dt
import getpass
import hashlib
import json
import os
import re
import shlex
import subprocess
import sys
import tempfile
import time
import uuid
from pathlib import Path


DIRS = {"controlnet": "BF-ControlNet-Sketch", "t2iadapter": "BF-T2I-Adapter",
        "unicontrolnet": "BF-Uni-ControlNet"}
LABELS = {"controlnet": "ControlNet (Sketch)", "t2iadapter": "T2I-Adapter (Sketch + Style)",
          "unicontrolnet": "Uni-ControlNet"}
TARGETS = {"controlnet": (5000, 10000, 15000, 20000, 25000, 28365),
           "t2iadapter": (3500, 7000, 10500, 0), "unicontrolnet": (3500, 7000, 10500, 0)}
FAILED = {"FAILED", "CANCELLED", "TIMEOUT", "OUT_OF_MEMORY", "NODE_FAIL", "BOOT_FAIL",
          "PREEMPTED", "DEADLINE", "REVOKED", "SPECIAL_EXIT", "SUBMIT_REJECTED"}
RESTARTABLE = {"TIMEOUT", "NODE_FAIL", "BOOT_FAIL", "PREEMPTED"}
UNI_SHA = "0379600297ad8840bc84d35c4d911d1e708b519e84ee6a5a0e570365ee64a5a9"
RUN = "run-20261129"
GPU_COUNT = 4
SCORE_GPUS = 1
HERE = Path(__file__).resolve().parent


def now():
    return dt.datetime.now().astimezone().isoformat(timespec="seconds")


def checked(*words):
    return subprocess.run([str(w) for w in words], check=True, capture_output=True,
                          text=True, timeout=120).stdout.strip()


def save(path, value):
    path.parent.mkdir(parents=True, exist_ok=True)
    with tempfile.NamedTemporaryFile(mode="w", encoding="utf-8", delete=False, dir=path.parent) as temp:
        json.dump(value, temp, indent=2, sort_keys=True)
        temp.write("\n")
        temp.flush()
        os.fsync(temp.fileno())
    os.replace(temp.name, path)
    if os.name == "posix":
        fd = os.open(path.parent, os.O_RDONLY)
        try:
            os.fsync(fd)
        finally:
            os.close(fd)


def load(path):
    return json.loads(path.read_text(encoding="utf-8"))


def command(*words):
    return " ".join(shlex.quote(str(w)) for w in words)


def root_for(model):
    return Path.home() / DIRS[model]


def stages(model):
    return ["smoke"] + [f"train{i}" for i in range(1, len(TARGETS[model])+1)] + ["render", "score", "archive"]


def revision(name):
    if not re.fullmatch(r"(HEAD|[0-9a-fA-F]{7,40})", name):
        raise ValueError("Use HEAD or an exact Git commit")
    rev = checked("git", "-C", HERE, "rev-parse", "--verify", name+"^{commit}")
    if not re.fullmatch("[0-9a-f]{40}", rev):
        raise ValueError("Invalid code revision")
    return rev


def worktree(model, rev):
    location = root_for(model) / "revisions" / rev
    if not location.exists():
        location.parent.mkdir(parents=True, exist_ok=True)
        checked("git", "-C", HERE, "worktree", "add", "--detach", location, rev)
    if checked("git", "-C", location, "rev-parse", "HEAD") != rev or checked(
            "git", "-C", location, "status", "--porcelain", "--untracked-files=no"):
        raise ValueError(f"Frozen worktree changed: {location}")
    return location


def stage_record(model_state, stage):
    items = model_state["jobs"].get(stage, [])
    return items[-1] if items else None


def initialize(args, path):
    if path.exists():
        return load(path)
    rev = revision(args.revision or "HEAD")
    data = {"version": 2, "created": now(), "generation": 0, "models": {}}
    for model in DIRS:
        item = {"revision": rev, "jobs": {}, "last_served": 0}
        data["models"][model] = item
        old = root_for(model) / RUN / "jobs-1.json"
        if old.is_file():
            previous = load(old)
            if previous.get("model") != model:
                raise ValueError(f"Wrong legacy model in {old}")
            for stage, jid in previous["jobs"].items():
                if not str(jid).isdigit() or stage not in stages(model):
                    raise ValueError(f"Unrecognized legacy submission in {old}")
                if stage != "smoke" and previous["revision"] != rev:
                    raise ValueError("A formal legacy submission exists on another revision; reconcile it first")
                item["jobs"][stage] = [{"id": str(jid), "revision": previous["revision"],
                        "state": "IMPORTED", "source": str(old), "submitted": None,
                        "smoke_root": str(root_for(model)/RUN/"smoke") if stage == "smoke" else None}]
    control = data["models"]["controlnet"]
    imported = stage_record(control, "smoke")
    if imported and imported["id"] != "128210":
        raise ValueError(f"Expected existing ControlNet smoke 128210, found {imported['id']}")
    if not imported:
        if not args.import_smoke_revision:
            raise ValueError("Legacy jobs-1.json absent: supply --import-smoke-revision for known job 128210")
        control["jobs"]["smoke"] = [{"id":"128210", "revision":revision(args.import_smoke_revision),
              "state":"IMPORTED", "source":"explicit known smoke", "submitted":None,
              "smoke_root":str(root_for("controlnet")/RUN/"smoke")}]
    save(path, data)
    return data


def scan(user, created):
    # Count ALL of this user's visible allocations / individually expanded array tasks.
    queue = {}
    for line in checked("squeue", "-r", "-h", "-u", user, "-o", "%i|%j|%T|%P").splitlines():
        jid, name, state, partition = line.split("|", 3)
        queue[jid.strip()] = (name.strip(), state.strip(), partition.strip())
    # 128210 can predate installation. Use start date of the experiment or the controller, whichever is earlier.
    since = min("2026-11-28", created[:10])
    history = {}
    for line in checked("sacct", "-X", "-n", "-P", "-u", user, "-S", since,
                        "-o", "JobIDRaw,JobName%90,State,ExitCode").splitlines():
        cols = line.split("|")
        if len(cols) < 4:
            raise ValueError("Incomplete accounting response")
        jid, name, state, rc = [v.strip() for v in cols[:4]]
        if jid.isdigit() and state:
            history[jid] = (name, state.split()[0].rstrip("+"), rc)
    return queue, history


def status_of(record, queue, history):
    jid = record.get("id")
    if not jid:
        if record["state"] == "SUBMIT_REJECTED":
            return "SUBMIT_REJECTED"
        # Submission may have succeeded before the receipt reached disk. Rebind by
        # the persisted per-attempt name; an absent job is never blindly resubmitted.
        found = {k for src in (queue, history) for k, v in src.items() if v[0] == record["name"]}
        if len(found) != 1:
            return "SUBMISSION_UNCERTAIN" if not found else "DUPLICATE_NAME"
        record["id"] = jid = found.pop()
    if jid in queue and queue[jid][1] not in FAILED | {"COMPLETED"}:
        return queue[jid][1]
    if jid in history:
        _, status, rc = history[jid]
        record["exit_code"] = rc
        if status == "COMPLETED" and rc != "0:0":
            return "FAILED"
        return status
    return "AWAITING_ACCOUNTING"


def uni_ready(model_state):
    p = root_for("unicontrolnet") / "weights/uni.ckpt"
    if not p.is_file() or p.stat().st_size != 6102119495:
        return False
    stat = p.stat()
    key = [stat.st_ino, stat.st_size, stat.st_mtime_ns]
    if model_state.get("uni_checked") != key:
        h = hashlib.sha256()
        with p.open("rb") as stream:
            for chunk in iter(lambda: stream.read(8*1024**2), b""):
                h.update(chunk)
        model_state.update(uni_checked=key, uni_sha256=h.hexdigest())
    return model_state["uni_sha256"] == UNI_SHA


def validated_smoke(model, record, four_only=False):
    where = Path(record["smoke_root"]) / "scores/summary.json"
    try:
        summary = load(where)
        panels = summary["panels"]
        if summary["model"] != LABELS[model] or summary["scope"] != "smoke":
            return False
        sizes = {key: panel["n"] for key, panel in panels.items()}
        four = {"four_garment_categories": 4}
        return sizes == four or (not four_only and sizes == dict(four, five_categories=5))
    except (OSError, KeyError, ValueError):
        return False


def t2i_stage_reached(stage):
    end = TARGETS["t2iadapter"][int(stage[5:]) - 1]
    complete = True
    for branch, budget in (("sketch", 14183), ("style", 14182)):
        home = root_for("t2iadapter") / RUN / "train" / branch
        progress, checkpoint = home / "progress.json", home / "latest.pt"
        if not progress.exists():
            complete = False
            continue
        receipt = load(progress)
        if (receipt["branch"] != branch or receipt["updates"] != budget or
                type(receipt["update"]) is not int or not 0 <= receipt["update"] <= budget):
            raise ValueError(f"Wrong formal training progress in {progress}")
        if receipt["update"] and (not checkpoint.is_file() or not checkpoint.stat().st_size):
            raise ValueError(f"Missing resume checkpoint for recorded progress in {progress}")
        if receipt["update"] < (end or budget) or (not end and not (home / "adapter-final.pt").is_file()):
            complete = False
    return complete


def candidate(data, model, queue, history):
    item = data["models"][model]
    if item.get("workflow_error"):
        return None, "WORKFLOW_ERROR", item["workflow_error"]["stage"]
    for stage in stages(model):
        record = stage_record(item, stage)
        if record:
            current = status_of(record, queue, history)
            record["state"] = current
            legacy_pause = (data.get("strict_four_gpu_revision") and model == "t2iadapter" and stage == "train1"
                            and record.get("id") == "128225" and current in FAILED | {"COMPLETED"})
            if legacy_pause:
                if t2i_stage_reached(stage):
                    continue
                # The old job can exit 75, be cancelled, or be recorded as successful
                # after a graceful checkpoint. Append to train1, keeping its original receipt.
            elif current == "COMPLETED":
                if stage != "smoke":
                    if stage.startswith("train") and model == "t2iadapter" and not t2i_stage_reached(stage):
                        if item.get("retry") != stage:
                            return None, "TRAIN_RECEIPT_INCOMPLETE", stage
                        return stage, "READY", stage
                    continue
                if not validated_smoke(model, record) and item.get("retry") != stage:
                    return None, "SMOKE_RECEIPT_MISSING", stage
                if record.get("verified_before_four") == item["revision"] and item.get("retry") != stage:
                    continue
                if record["revision"] != item["revision"] and "compatible_with" not in record:
                    changed = checked("git", "-C", HERE, "diff", "--name-only", record["revision"],
                                      item["revision"], "--", model, "score.py",
                                      *(["paired_train.sh"] if model != "controlnet" else []))
                    record["compatible_with"] = item["revision"] if not changed else ""
                if item.get("retry") != stage and (record["revision"] == item["revision"]
                                                    or record.get("compatible_with") == item["revision"]):
                    continue
                # A successful older smoke with different model/scoring code requires a fresh run.
            elif current not in FAILED:
                return None, current, stage
            elif item.get("retry") != stage and not (
                    current in RESTARTABLE and stage != "smoke" and len(item["jobs"][stage]) < 3) and not (
                    data.get("strict_four_gpu_revision") and stage == "train1" and current == "CANCELLED"
                    and record.get("id") in {"128227", "128228"}):
                return None, current, stage
        if model == "unicontrolnet" and not uni_ready(item):
            return None, "AWAITING_UNI_WEIGHT_SHA256", stage
        return stage, "READY", stage
    return None, "FINISHED", "archive"


def job_command(model, stage, suite):
    worker = lambda *args: command("bash", suite/"run.sh", model, *args)
    pair = lambda *args: command("bash", suite/"paired_train.sh", model, *args)
    if stage == "smoke":
        if model != "controlnet":
            return pair("smoke"), GPU_COUNT, 3
        return " && ".join([worker("smoke-train", "single", 1), worker("smoke-train","single",2),
                            worker("smoke-render"), worker("smoke-score")]), GPU_COUNT, 3
    if stage.startswith("train"):
        end = TARGETS[model][int(stage[5:])-1]
        return (worker("train","single",end) if model == "controlnet" else pair("formal",end)), GPU_COUNT, 72
    if stage == "render":
        return worker("render"), GPU_COUNT, 96
    if stage == "score":
        return worker("score"), SCORE_GPUS, 20
    archive = command(Path.home()/".conda/envs/Mymodel/bin/python", suite/"archive_results.py")
    target = shlex.quote(str(root_for(model)/("transfer-"+RUN)))
    return f"if test -d {target}; then {archive} verify {target}; else {archive} pack {model}; fi", 0, 12


def start_one(args, path, data, model, stage):
    item = data["models"][model]
    # Scoring and archiving can update independently of the pinned model recipe.
    rev = args.results_revision if stage in ("score", "archive") else item["revision"]
    suite = worktree(model, rev)
    wrap, gpus, hours = job_command(model, stage, suite)
    if stage == "render":
        hours = args.render_hours
    run = root_for(model) / RUN
    logs = run/"logs"
    logs.mkdir(parents=True, exist_ok=True)
    token = uuid.uuid4().hex[:10]
    name = f"bf3-{model[:3]}-{stage}-{token}"
    env = ["ALL", "BF_SUITE="+str(suite)]
    if stage.startswith("train") or stage == "smoke":
        env.append(f"BF_TRAIN_GPUS={GPU_COUNT}")
    entry = {"name": name, "id": None, "revision": rev,
             "submitted": now(), "state": "SUBMITTING", "source":"controller"}
    entry["requested_gpus"] = gpus
    if stage.startswith("train"):
        entry["train_gpus"] = gpus
        smoke_dir = run/"topology-checks"/(item["revision"][:12]+"-4g")
        if not validated_smoke(model, {"smoke_root": str(smoke_dir)}, four_only=True):
            smoke, _, _ = job_command(model, "smoke", suite)
            env.append("BF_SMOKE_ROOT="+str(smoke_dir))
            wrap = smoke + " && " + wrap
            entry["four_gpu_validation"] = str(smoke_dir)
    if stage == "smoke":
        entry["smoke_root"] = str(run/"smoke-attempts"/(item["revision"][:12]+"-"+token))
        env.append("BF_SMOKE_ROOT="+entry["smoke_root"])
    opts = ["sbatch", "--parsable", "--partition="+(args.partition if gpus else args.cpu_partition),
            "--nodes=1", "--ntasks=1", "--cpus-per-task="+str(max(6,4*gpus)),
            "--mem="+str(max(48,32*gpus))+"G", f"--time={hours}:00:00", "--job-name="+name,
            "--output="+str(logs/(stage+"-%j.log")), "--export="+",".join(env)]
    if gpus:
        opts += ["--gres=gpu:" + (args.gres_type+":" if args.gres_type else "") + str(gpus)]
        check_gpu = command("bash", "-c", 'IFS=, read -ra cards <<< "${CUDA_VISIBLE_DEVICES:?}"; '
                            f'[[ ${{#cards[@]}} -eq {gpus} ]] || {{ echo "Expected {gpus} allocated GPU(s)" >&2; exit 2; }}')
        wrap = check_gpu + " && " + wrap
    jobs = item["jobs"].setdefault(stage, [])
    jobs.append(entry)
    save(path, data)
    try:
        proc = subprocess.run(opts+["--wrap="+wrap], capture_output=True, text=True, timeout=90)
    except (OSError, subprocess.TimeoutExpired) as exc:
        entry.update(state="SUBMISSION_UNCERTAIN", error=str(exc))
        save(path, data)
        return
    if proc.returncode:
        error = proc.stderr.strip() or proc.stdout.strip()
        limit = any(s in error.lower() for s in ("qosmaxsubmit", "assocmaxsubmit", "job violates accounting/qos policy",
                    "maximum number of jobs", "qosmaxjobs", "job submit limit"))
        if limit:
            jobs.pop()  # Slurm explicitly rejected this submission, no job ID was issued.
            item["deferred"] = {"time":now(), "reason":error, "stage":stage}
        elif ("batch job submission failed" in error.lower() and not any(
                w in error.lower() for w in ("socket", "timeout", "communication", "connection"))):
            entry.update(state="SUBMIT_REJECTED", error=error)
        else:
            entry.update(state="SUBMISSION_UNCERTAIN", error=error)
        save(path, data)
        print(f"{model}/{stage}: {error}", file=sys.stderr, flush=True)
        return
    jid = proc.stdout.strip().split(";")[0]
    if jid.isdigit():
        entry.update(id=jid, state="SUBMITTED")
        if model == "controlnet" and stage.startswith("train"):
            item["control_train_gpus"] = gpus
        item.pop("retry", None)
        item.pop("deferred", None)
        data["generation"] += 1
        item["last_served"] = data["generation"]
    else:
        entry.update(state="SUBMISSION_UNCERTAIN", error=proc.stdout.strip())
    save(path, data)
    print(f"{now()} {model}/{stage} {entry['state']} {entry.get('id')}", flush=True)


def replace_pending_gpu_job(args, path, data, queue, history, old_id, gpus):
    matches = [(model, stage, attempts) for model, item in data["models"].items()
               for stage, attempts in item["jobs"].items()
               if any(job.get("id") == old_id for job in attempts)]
    if len(matches) != 1:
        raise ValueError(f"Expected a tracked job for {old_id}")
    model, stage, attempts = matches[0]
    if gpus == 1 and stage != "score":
        raise ValueError("The one-GPU replacement applies to a formal scoring job")
    if gpus == 2 and stage != "render" and (model == "controlnet" or not stage.startswith("train")):
        raise ValueError("Two GPUs are supported here for rendering or paired training")
    old = next(job for job in attempts if job.get("id") == old_id)
    latest = attempts[-1]
    if latest is old:
        fields = dict(token.split("=", 1) for token in checked("scontrol", "show", "job", "-o", old_id).split()
                      if "=" in token)
        if (old_id not in queue or queue[old_id][1] != "PENDING" or fields["Reason"] != "JobHeldUser"
                or fields.get("TresPerNode") != "gres:gpu:A30:4"):
            raise ValueError(f"Expected a user-held four-A30 job for {old_id}")
        rev = revision(args.revision)
        suite = worktree(model, rev)
        wrap, _, _ = job_command(model, stage, suite)
        if stage == "render":
            wrap = "BF_RENDER_SHARDS=2 " + wrap
        logs = root_for(model) / RUN / "logs"
        latest = dict(name=f"{old['name']}-{gpus}g", id=None, revision=rev, submitted=now(),
                      state="SUBMITTING", source="GPU replacement", requested_gpus=gpus, replaces=old_id)
        if stage.startswith("train"):
            latest["train_gpus"] = gpus
        attempts.append(latest)
        save(path, data)
        proc = subprocess.run([
            "sbatch", "--parsable", "--hold", "--nodes=1", "--ntasks=1", f"--gres=gpu:A30:{gpus}",
            "--account="+fields["Account"], "--qos="+fields["QOS"], "--partition="+fields["Partition"],
            "--cpus-per-task="+fields["NumCPUs"], "--mem="+fields["MinMemoryNode"], "--time="+fields["TimeLimit"],
            "--chdir="+fields["WorkDir"], "--job-name="+latest["name"], "--output="+str(logs/(stage+"-%j.log")),
            "--export=ALL,BF_SUITE="+str(suite), "--wrap="+wrap,
        ], capture_output=True, text=True, timeout=90)
        if proc.returncode:
            if "Batch job submission failed:" in proc.stderr and not any(
                    term in proc.stderr.lower() for term in ("socket", "timeout", "communication", "connection")):
                attempts.pop()
                save(path, data)
            raise ValueError(proc.stderr.strip() or "Replacement submission did not return a job ID")
        jid = proc.stdout.strip().split(";")[0]
        if not jid.isdigit():
            raise ValueError("Could not confirm new job ID; run the same replacement command to reconcile")
        latest.update(id=jid, state="SUBMITTED")
        save(path, data)
    elif (latest.get("replaces") != old_id or latest.get("requested_gpus") != gpus or
          status_of(latest, queue, history) != "PENDING"):
        raise ValueError(f"Cannot replace {old_id}: the current attempt is {latest.get('id')}")

    new_id = latest["id"]
    new_job = checked("squeue", "-h", "-j", new_id, "-o", "%T|%b|%r")
    if new_job != f"PENDING|gres:gpu:A30:{gpus}|JobHeldUser":
        raise ValueError(f"Unexpected state for replacement {new_id}: {new_job}")
    old_job = checked("squeue", "-h", "-u", getpass.getuser(), "-o", "%i|%T|%r").splitlines()
    original = next((row for row in old_job if row.split("|", 1)[0] == old_id), None)
    if original:
        if original != f"{old_id}|PENDING|JobHeldUser":
            raise ValueError(f"Original job is no longer held: {original}")
        checked("scancel", "--state=PENDING", old_id)
    old["state"] = "CANCELLED"
    save(path, data)
    checked("scontrol", "release", new_id)
    print(f"{model}/{stage}: {old_id} -> {new_id}, {gpus} A30 GPU(s)", flush=True)


def request_retry(args, data, queue, history):
    if args.adopt_four:
        updated = revision(args.revision or "HEAD")
        manifest_dir = root_for("controlnet")/"manifests"
        registration = load(manifest_dir/"registration_four.json")
        recorded = registration["sha256"]
        for name in ("test_four", "smoke_test_four"):
            actual = hashlib.sha256((manifest_dir/(name+".jsonl")).read_bytes()).hexdigest()
            if actual != recorded[name]:
                raise ValueError("Unregistered four-category manifest: "+name)
        if data.get("strict_four_gpu_revision") != updated:
            tracked = {str(job.get("id")) for item in data["models"].values() for attempts in item["jobs"].values()
                       for job in attempts if job.get("id")}
            for item in data["models"].values():
                for attempts in item["jobs"].values():
                    if attempts and not attempts[-1].get("id"):
                        status_of(attempts[-1], queue, history)
                        if attempts[-1].get("id"):
                            tracked.add(attempts[-1]["id"])
            unknown = [jid for jid, (name, _, _) in queue.items() if name.startswith("bf3-") and jid not in tracked]
            if unknown:
                raise ValueError("Matching active BF jobs have no controller receipt; reconcile before submitting: "
                                 + ", ".join(unknown))
            for model, item in data["models"].items():
                record = stage_record(item, "smoke")
                if not record or status_of(record, queue, history) != "COMPLETED" or not validated_smoke(model, record):
                    raise ValueError("Missing completed pre-transition GPU validation for "+model)
                if any(item["jobs"].get(s) for s in ("render", "score", "archive")):
                    raise ValueError("A previous formal evaluation is already registered for "+model)
                if any((root_for(model)/RUN/"images").glob("*/*.png")):
                    raise ValueError("Formal render directory contains earlier outputs for "+model)
                for stage, attempts in item["jobs"].items():
                    for previous in attempts:
                        jid = previous.get("id")
                        if jid in queue and stage.startswith("train"):
                            live = checked("scontrol", "show", "job", "-o", jid)
                            fields = dict(w.split("=", 1) for w in live.split() if "=" in w)
                            tres = fields.get("ReqTRES", fields.get("TRES", "")).split(",")
                            if "gres/gpu=4" not in tres and not re.search(
                                    r"(?:^|,)(?:gres[:/])?gpu:(?:[^,:]+:)?4(?:,|$)",
                                    fields.get("TresPerNode", fields.get("Gres", "")), re.I):
                                raise ValueError(f"Stop legacy allocation {jid} before migrating. Its request is not four GPUs.")
                if model == "controlnet":
                    protocol = root_for(model)/RUN/"train/single/protocol.json"
                    if protocol.exists() and load(protocol)["world"] != GPU_COUNT:
                        raise ValueError("Existing formal ControlNet checkpoint uses a different fixed worker count")
                item.setdefault("revision_history", []).append({"from":item["revision"], "to":updated,
                            "reason":"four garment categories and exactly four GPUs per GPU job", "time":now()})
                item["revision"] = updated
                record["verified_before_four"] = updated
            data["four_category_revision"] = updated
            data["strict_four_gpu_revision"] = updated
        args.adopt_four = False
    if args.update_unstarted:
        model = args.update_unstarted
        item = data["models"][model]
        if any(item["jobs"].values()) or not args.revision:
            raise ValueError("Updating a model before its first submission requires no job attempts and an explicit revision")
        new = revision(args.revision)
        if item["revision"] != new:
            item.setdefault("revision_history", []).append({"from": item["revision"], "to": new, "time": now()})
            item["revision"] = new
        args.update_unstarted = None
    model = args.retry or args.repair_smoke
    if not model:
        return
    item = data["models"][model]
    _, status, stage = candidate(data, model, queue, history)
    if status not in FAILED | {"SMOKE_RECEIPT_MISSING", "TRAIN_RECEIPT_INCOMPLETE", "WORKFLOW_ERROR"}:
        raise ValueError(f"Cannot retry {model}: {stage} is {status}")
    if args.repair_smoke:
        if stage != "smoke" or any(job != "smoke" for job in item["jobs"]):
            raise ValueError("A revision may change only for a failed smoke before formal training")
        new = revision(args.revision or "HEAD")
        item.setdefault("repairs", []).append({"from":item["revision"], "to":new, "time":now()})
        item["revision"] = new
    item["retry"] = stage
    item.pop("workflow_error", None)
    args.retry = args.repair_smoke = None


def tick(args, path):
    # Release the lock between polls so a separate --status / repair invocation can run.
    import fcntl
    path.parent.mkdir(parents=True, exist_ok=True)
    with (path.parent / ".workflow.lock").open("a+") as lock:
        fcntl.flock(lock, fcntl.LOCK_EX)
        data = initialize(args, path)
        queue, history = scan(getpass.getuser(), data["created"])
        if args.confirm_not_submitted:
            target = args.confirm_not_submitted
            matches = [r for v in data["models"].values() for group in v["jobs"].values()
                       for r in group if r.get("name") == target and not r.get("id")]
            if len(matches) != 1 or status_of(matches[0], queue, history) != "SUBMISSION_UNCERTAIN":
                raise ValueError("The given name is not one absent, unresolved submission")
            matches[0].update(state="SUBMIT_REJECTED", error="Operator confirmed no allocation "+now())
            args.confirm_not_submitted = None
        if args.replace_pending_with_two:
            replace_pending_gpu_job(args, path, data, queue, history, args.replace_pending_with_two, 2)
            return 0
        if args.replace_pending_score_with_one:
            replace_pending_gpu_job(args, path, data, queue, history, args.replace_pending_score_with_one, SCORE_GPUS)
            return 0
        request_retry(args, data, queue, history)
        if not args.status and not data.get("strict_four_gpu_revision"):
            raise ValueError("Enroll the four-garment, four-GPU protocol with --strict-four-gpus before scheduling")
        choices, statuses = [], {}
        for model in DIRS:
            item = data["models"][model]
            try:
                stage, status, position = candidate(data, model, queue, history)
            except (ValueError, KeyError, OSError, subprocess.SubprocessError) as exc:
                stage = None
                status = "WORKFLOW_ERROR"
                position = next((s for s in stages(model) if not stage_record(item, s) or
                                 stage_record(item, s)["state"] != "COMPLETED"), "archive")
                item["workflow_error"] = {"stage":position, "detail":str(exc)}
            record = stage_record(item, position)
            statuses[model] = {"stage":position, "status":status, "job_id":record.get("id") if record else None,
                               "revision":record["revision"] if record else item["revision"]}
            if record and status in FAILED | {"SUBMISSION_UNCERTAIN","DUPLICATE_NAME","SMOKE_RECEIPT_MISSING",
                                             "TRAIN_RECEIPT_INCOMPLETE"}:
                statuses[model].update(error=record.get("error") or record.get("exit_code"),
                                       submission_name=record.get("name"))
            if status == "WORKFLOW_ERROR":
                statuses[model]["error"] = item["workflow_error"]["detail"]
            if stage:
                choices.append((stage != "smoke", item["last_served"], model, stage))
        # Include freshly acknowledged allocations missing in both views, as well as outstanding intents.
        invisible = sum(1 for v in data["models"].values() for j in v["jobs"].values()
                        for r in j[-1:] if r["state"] in {"SUBMITTING","SUBMITTED","SUBMISSION_UNCERTAIN",
                                              "AWAITING_ACCOUNTING","DUPLICATE_NAME"} and r.get("id") not in queue)
        occupied = len(queue) + invisible
        running = sum(x[1] in {"RUNNING","COMPLETING","CONFIGURING"} for x in queue.values())
        state = {"checked":now(), "running":running, "visible_jobs":len(queue),
                 "reserved_unobserved":invisible, "models":statuses}
        data["latest"] = state
        save(path, data)
        print(json.dumps(state, ensure_ascii=False), flush=True)
        if choices and occupied < 4 and not args.status:
            _, _, model, stage = min(choices)
            try:
                start_one(args, path, data, model, stage)
            except (ValueError, KeyError, OSError, subprocess.SubprocessError) as exc:
                data["models"][model]["workflow_error"] = {"stage":stage,"detail":str(exc)}
                save(path, data)
                print(f"{model}/{stage}: {exc}", file=sys.stderr, flush=True)
        if all(s["status"] == "FINISHED" for s in statuses.values()):
            return 0
        terminal = FAILED | {"FINISHED", "SMOKE_RECEIPT_MISSING", "TRAIN_RECEIPT_INCOMPLETE", "DUPLICATE_NAME", "WORKFLOW_ERROR"}
        if all(s["status"] in terminal for s in statuses.values()):
            return 2
        return None


def main():
    p = argparse.ArgumentParser(description=__doc__)
    mode = p.add_mutually_exclusive_group()
    mode.add_argument("--once", action="store_true", help="One scheduling decision (default)")
    mode.add_argument("--watch", action="store_true", help="Poll every 3–5 minutes until finished or failed")
    mode.add_argument("--status", action="store_true", help="Refresh status without submitting")
    p.add_argument("--interval", type=int, default=240)
    p.add_argument("--revision", help="Git commit for initial formal enrollment or requested smoke repair")
    p.add_argument("--import-smoke-revision", help="Original code commit for 128210 if jobs-1.json is missing")
    repair = p.add_mutually_exclusive_group()
    repair.add_argument("--retry", choices=DIRS, help="Retry a confirmed failed stage on its frozen revision")
    repair.add_argument("--repair-smoke", choices=DIRS, help="Validate revised code in a fresh smoke directory")
    repair.add_argument("--update-unstarted", choices=DIRS, help="Pin an unsubmitted model to an explicit revised commit")
    repair.add_argument("--strict-four-gpus", "--adopt-four", dest="adopt_four", action="store_true",
                        help="Enroll four garment categories, requesting exactly four GPUs for every new GPU job")
    repair.add_argument("--replace-pending-with-two", metavar="JOB_ID",
                        help="Replace one held rendering or paired training job using a compatible two-GPU revision")
    repair.add_argument("--replace-pending-score-with-one", metavar="JOB_ID",
                        help="Replace one held four-GPU formal scoring job with a single-GPU job")
    p.add_argument("--confirm-not-submitted", metavar="EXACT_JOB_NAME",
                   help="Resolve an ambiguous submission ONLY after operator verification it never ran")
    p.add_argument("--partition", default="gpu")
    p.add_argument("--cpu-partition", default="cpu")
    p.add_argument("--gres-type", default="A30")
    p.add_argument("--render-gpus", type=int, choices=(4,), default=GPU_COUNT)
    p.add_argument("--render-hours", type=int, choices=range(72,121), metavar="72..120", default=96)
    args = p.parse_args()
    if not 180 <= args.interval <= 300:
        p.error("--interval must be between 180 and 300 seconds")
    replacing = args.replace_pending_with_two or args.replace_pending_score_with_one
    if replacing and (args.watch or args.status or not args.revision or not replacing.isdigit()):
        p.error("Use --once with an exact job ID and compatible --revision for a replacement")
    if args.status and (args.retry or args.repair_smoke or args.update_unstarted or args.adopt_four or args.confirm_not_submitted):
        p.error("Use --once for state repairs")
    path = root_for("controlnet") / RUN / "workflow-state.json"
    args.results_revision = revision("HEAD")
    while True:
        try:
            result = tick(args, path)
        except (subprocess.CalledProcessError, subprocess.TimeoutExpired, OSError) as exc:
            print(f"{now()} Workflow check deferred: {exc} {getattr(exc,'stderr','')}", file=sys.stderr, flush=True)
            if not args.watch:
                return 1
            result = None
        if result is not None or not args.watch:
            return result or 0
        time.sleep(args.interval)


if __name__ == "__main__":
    sys.exit(main())
