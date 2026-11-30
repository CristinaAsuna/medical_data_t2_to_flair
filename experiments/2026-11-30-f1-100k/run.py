"""Stage the locked checkpoint, then train, infer and evaluate the 100k run."""

import hashlib
import json
import os
import re
import shutil
import subprocess
import sys
import tempfile
from pathlib import Path

from t2flair import artifacts


EXPERIMENT = "2026-11-30-f1-100k"
TRUNK = "2026-11-24-trunk-bridge-fm"
START_STEP = 80000
END_STEP = 100000


def lab_record():
    job = os.environ["SLURM_JOB_ID"]
    paths = Path(".lab/runs").glob(f"{EXPERIMENT}-*.json")
    records = [json.loads(path.read_text()) for path in paths]
    matches = [record for record in records if str(record.get("job")) == job and record["status"] == "running"]
    if len(matches) != 1:
        raise SystemExit(f"Expected exactly one active lab record for job {job}, found {len(matches)}")
    return matches[0]


def sha256(path):
    with path.open("rb") as handle:
        return hashlib.file_digest(handle, "sha256").hexdigest()


def seed_checkpoint(model_run):
    source = artifacts.runs_root() / TRUNK / "model/checkpoints/last.pt"
    destination = model_run / "checkpoints/last.pt"
    if model_run.exists():
        raise SystemExit(f"Training directory already exists: {model_run}")
    model_run.mkdir(parents=True, exist_ok=False)
    destination.parent.mkdir()
    with tempfile.TemporaryDirectory(prefix=".seed-", dir=model_run) as directory:
        staged_run = Path(directory)
        staged = staged_run / "checkpoints/last.pt"
        staged.parent.mkdir()
        source_digest = sha256(source)
        shutil.copy2(source, staged)
        if sha256(staged) != source_digest:
            raise SystemExit("Seed checkpoint SHA256 mismatch")
        state = artifacts.load_checkpoint(staged_run, "last")
        if state["step"] != START_STEP or state["config"]["exp"] != TRUNK:
            raise SystemExit(f"Unexpected seed checkpoint: exp={state['config']['exp']}, step={state['step']}")
        os.link(staged, destination)
    print(f"Staged {source} at step {START_STEP}, SHA256 {source_digest}", flush=True)


def run(module, *args):
    command = [sys.executable, "-u", "-m", f"t2flair.{module}", "--config", "configs/trunk.yaml",
               "--exp", f"configs/exp/{EXPERIMENT}.yaml", *args]
    print(" ".join(command), flush=True)
    with subprocess.Popen(command, stdout=subprocess.PIPE, text=True) as process:
        for line in process.stdout:
            print(line, end="", flush=True)
            if line.startswith(("eval ", '{"event":')) and re.search(r"\bnan\b", line, re.IGNORECASE):
                process.terminate()
                raise SystemExit(f"NaN detected during {module}")
        if process.wait() != 0:
            raise SystemExit(process.returncode)


def check_training(model_run):
    rows = [json.loads(line) for line in (model_run / "log.jsonl").read_text().splitlines()]
    if rows[0].get("event") != "start" or rows[0]["step"] != START_STEP:
        raise SystemExit(f"Training did not resume from {START_STEP}")
    if rows[-1].get("event") != "done" or rows[-1]["step"] != END_STEP:
        raise SystemExit(f"Training did not finish at {END_STEP}")
    if not any(path.stat().st_size for path in (model_run / "swanlog").glob("run-*/logs/*/*.log")):
        raise SystemExit("SwanLab local logs are missing")


def reject_nan(value):
    if value == "NaN":
        raise SystemExit("NaN in evaluation result")
    return float(value)


def main():
    record = lab_record()
    script = Path(__file__).resolve().relative_to(Path.cwd())
    subprocess.run(["git", "diff", "--quiet", record["commit"], "--", "src", "configs", str(script)], check=True)
    subprocess.run(["nvidia-smi", "--query-gpu=name,memory.free,memory.total", "--format=csv"], check=True)
    result = Path("experiments") / EXPERIMENT / "result.json"
    if result.exists():
        raise SystemExit(f"Refusing to overwrite {result}")
    model_run = artifacts.runs_root() / EXPERIMENT / "model"
    seed_checkpoint(model_run)
    run("train")
    check_training(model_run)
    validation = ("--split", "val", "--steps", "50", "--seed", "0")
    run("infer", *validation)
    run("evaluate", *validation, "--out", str(result), "--run-id", record["run_id"])
    json.loads(result.read_text(), parse_constant=reject_nan)


if __name__ == "__main__":
    main()
