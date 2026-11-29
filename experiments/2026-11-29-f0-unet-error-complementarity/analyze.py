"""Measure the direction of F0 corrections on cached UNet-L1 predictions."""
import argparse
import json
import os
import time
from pathlib import Path

import numpy as np

from t2flair import artifacts, config
from t2flair.splits import load_split


EXP = Path(__file__).resolve().parent.name
TRUNK = "configs/trunk.yaml"
SOURCES = {
    "unet_l1": ("2026-11-26-baseline-unet-l1", "f76c92d8003b"),
    "f0": ("2026-11-28-f0-noise-start", "bb9dde479d59"),
}
REGIONS = ("brain", "lesion", "nonlesion_brain")


def load_source(role, subjects):
    exp, cache_id = SOURCES[role]
    result_path = Path("experiments") / exp / "result.json"
    result = json.loads(result_path.read_text())
    cache = artifacts.runs_root() / "_cache" / "samples" / cache_id
    key = json.loads((cache / "key.json").read_text())
    checkpoint = result["checkpoints"]["model"]
    expected = {
        "exp": exp, "split": "val", "seed": 0, "smoke": False,
        "steps": 1 if role == "unet_l1" else 50,
        "ckpt": "last", "ckpt_step": 50000,
    }
    if (
        not artifacts.is_complete(cache)
        or {p.stem for p in cache.glob("*.npz")} != set(subjects)
        or any(key.get(k) != v for k, v in expected.items())
        or result["exp"] != exp
        or result["eval_set"] != "main_val"
        or result["steps"] != key["steps"]
        or result["seed"] != key["seed"]
        or checkpoint["ckpt_step"] != key["ckpt_step"]
        or checkpoint["ckpt"] != key["ckpt"]
    ):
        raise ValueError(f"validation source does not match the card: {role}")
    return cache, {
        "cache": f"cluster:{cache.resolve()}", "key": key,
        "evaluation": str(result_path), "commit": result["commit"],
        "config": result["config"], "run_id": result["run_id"],
    }


def read_prediction(cache, subject, z):
    with np.load(cache / f"{subject}.npz") as sample:
        if not np.array_equal(sample["z"], z):
            raise ValueError(f"slice index mismatch: {subject}, {cache}")
        return sample["pred"].astype(np.float32)


def case_scores(processed, unet_cache, f0_cache, subject):
    with np.load(processed / f"{subject}.npz") as vol:
        keep = np.flatnonzero(vol["keep"])
        z = vol["z"][keep]
        target = vol["flair"][keep].astype(np.float32)
        brain = vol["brain"][keep] > 0
        lesion = vol["tumor"][keep] > 0
    unet = read_prediction(unet_cache, subject, z)
    f0 = read_prediction(f0_cache, subject, z)
    if target.ndim != 3 or any(a.shape != target.shape for a in (brain, lesion, unet, f0)):
        raise ValueError(f"volume shape mismatch: {subject}")
    if not all(np.isfinite(a).all() for a in (target, unet, f0)):
        raise ValueError(f"nonfinite FLAIR value: {subject}")
    product = (target - unet) * (f0 - unet)
    masks = (brain, lesion, brain & ~lesion)
    return {
        region: float(np.mean(product, where=mask, dtype=np.float64))
        for region, mask in zip(REGIONS, masks)
        if mask.any()
    }


def summarize(values):
    if not values or not np.isfinite(values).all():
        raise ValueError("empty or nonfinite region summary")
    values = np.asarray(values, dtype=np.float64)
    rng = np.random.default_rng(0)
    indices = rng.integers(len(values), size=(10000, len(values)))
    interval = np.quantile(values[indices].mean(axis=1), [0.025, 0.975])
    return {
        "mean": float(values.mean()),
        "median": float(np.median(values)),
        "positive": int(np.count_nonzero(values > 0)),
        "n": len(values),
        "ci95": interval.tolist(),
    }


def lab_record():
    job = os.environ["SLURM_JOB_ID"]
    records = [
        json.loads(path.read_text())
        for path in Path(".lab/runs").glob(f"{EXP}-*.json")
    ]
    matches = [record for record in records if record["job"] == job]
    if len(matches) != 1:
        raise ValueError(f"expected one lab record for Slurm job {job}")
    return matches[0]


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.parse_args()
    start = time.monotonic()
    record = lab_record()
    cfg = config.load(TRUNK)
    subjects = load_split(cfg["data"]["splits"], "val")
    if len(subjects) != 30:
        raise ValueError(f"expected 30 main_val subjects, got {len(subjects)}")
    unet, unet_ref = load_source("unet_l1", subjects)
    f0, f0_ref = load_source("f0", subjects)
    processed = Path(cfg["data"]["processed"])
    scores = {region: [] for region in REGIONS}
    for index, subject in enumerate(subjects, 1):
        for region, value in case_scores(processed, unet, f0, subject).items():
            scores[region].append(value)
        if index == 1 or index % 5 == 0:
            print(f"aligned and analyzed {index}/{len(subjects)} cases", flush=True)
    metrics = {region: summarize(values) for region, values in scores.items()}
    lesion = metrics["lesion"]
    decision = metrics["brain"]["mean"] > 0 and 2 * lesion["positive"] > lesion["n"]
    result = {
        "exp": EXP, "commit": record["commit"], "run_id": record["run_id"],
        "job_id": record["job"], "config": TRUNK, "eval_set": "main_val",
        "metrics": metrics, "baseline": {"unet_l1": unet_ref},
        "comparison_source": {"f0": f0_ref},
        "processed": f"cluster:{processed.resolve()}",
        "decision_passes": decision,
        "runtime_sec": round(time.monotonic() - start, 1),
        "outputs": f"cluster:{record['run_dir']} (code snapshot)",
    }
    output = Path("experiments") / EXP / "result.json"
    with output.open("x", encoding="utf-8") as handle:
        json.dump(result, handle, indent=2, allow_nan=False)
        handle.write("\n")
    print(json.dumps({"metrics": metrics, "decision_passes": decision}), flush=True)


if __name__ == "__main__":
    main()
