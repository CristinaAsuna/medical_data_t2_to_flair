"""Resolve the shared prediction cache for a specific generator checkpoint."""
import hashlib
import json

from . import artifacts
from .common import run_path


def ckpt_name(cfg):
    return cfg["infer"].get("ckpt", "best")


def checkpoint_key(run, which):
    """Identify a checkpoint without loading it; last.pt follows the last validation event."""
    if which == "best":
        return {"ckpt": which, "ckpt_metric": json.loads((run / "checkpoints" / "best.json").read_text())["metric"]}
    if which == "last":
        steps = [json.loads(line)["step"] for line in (run / "log.jsonl").read_text().splitlines()
                 if json.loads(line).get("event") == "val"]
        return {"ckpt": which, "ckpt_step": steps[-1]}
    return {"ckpt": which}


def checkpoint_sha256(path):
    digest = hashlib.sha256()
    with path.open("rb") as handle:
        for chunk in iter(lambda: handle.read(1024 * 1024), b""):
            digest.update(chunk)
    return digest.hexdigest()


def samples_dir(cfg, split, steps, seed, smoke=False, *, create=True):
    if create:
        run = run_path(cfg, "model", smoke=smoke)
    else:
        root = artifacts.ROOT / "scratch" / "smoke" if smoke else artifacts.runs_root()
        run = root / cfg["exp"] / "model"
    which = ckpt_name(cfg)
    if smoke:
        path = run / "samples" / f"{split}-{which}-steps{steps}-seed{seed}"
        if create:
            path.mkdir(parents=True, exist_ok=True)
        return path
    key = checkpoint_key(run, which)
    anchor = cfg.get("data", {}).get("anchor")
    if anchor:
        key["anchor"] = anchor
    return artifacts.cache_dir("samples", create=create, exp=cfg["exp"], smoke=smoke, split=split, steps=steps,
                               seed=seed, sigma=cfg["method"]["sigma"], **key)
