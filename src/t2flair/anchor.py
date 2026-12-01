"""Validate UNet-L1 caches and summarize frozen initial predictions."""
import argparse
import json
from pathlib import Path

import numpy as np

from . import artifacts, config
from .data import load_volume
from .sample_cache import checkpoint_key, checkpoint_sha256, samples_dir
from .splits import load_split


class FrozenAnchor:
    def __init__(self, cfg, config_path="configs/trunk.yaml"):
        spec = cfg["data"]["anchor"]
        self.cfg = config.load(config_path, spec["exp"])
        if self.cfg["method"]["name"] != "regression" or self.cfg["infer"]["ckpt"] != "last":
            raise ValueError("frozen anchor must be an L1 regression last.pt")
        self.run = artifacts.runs_root() / self.cfg["exp"] / "model"
        self.step = spec["step"]
        if checkpoint_key(self.run, "last")["ckpt_step"] != self.step:
            raise ValueError(f"frozen anchor {self.cfg['exp']} is not at step {self.step}")
        self.identity = {
            "exp": self.cfg["exp"], "ckpt": "last", "ckpt_step": self.step,
            "sha256": checkpoint_sha256(self.run / "checkpoints" / "last.pt"), "steps": 1, "seed": 0,
        }

    def samples(self, split):
        path = samples_dir(self.cfg, split, steps=1, seed=0, create=False)
        if not artifacts.is_complete(path):
            raise ValueError(f"frozen anchor {split} cache is incomplete: {path}")
        metadata = json.loads((path / "meta.json").read_text())
        if metadata["ckpt"] != "last" or metadata["ckpt_step"] != self.step:
            raise ValueError(f"frozen anchor checkpoint mismatch: {path}")
        recorded_hash = metadata.get("ckpt_sha256")
        if (split == "train" or recorded_hash is not None) and recorded_hash != self.identity["sha256"]:
            raise ValueError(f"frozen anchor fingerprint mismatch: {path}")
        return path


def summarize(cfg, split, samples):
    scores = {"brain": [], "lesion": []}
    d = cfg["data"]
    for subject in load_split(d["splits"], split):
        vol = load_volume(d["processed"], subject, samples)
        keep = np.flatnonzero(vol["keep"])
        err = np.square(vol["flair"][keep].astype(np.float32) - vol["anchor"])
        for region, key in (("brain", "brain"), ("lesion", "tumor")):
            mask = vol[key][keep] > 0
            if mask.any():
                value = float(np.mean(err, where=mask, dtype=np.float64))
                if not np.isfinite(value):
                    raise ValueError(f"nonfinite anchor residual: {subject}, {region}")
                scores[region].append(value)
    return {name: {"mean_mse": float(np.mean(values)), "n": len(values)}
            for name, values in scores.items() if values}


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    config.add_args(parser)
    parser.add_argument("--out", type=Path, required=True)
    args = parser.parse_args()
    cfg = config.from_args(args)
    anchor = FrozenAnchor(cfg, args.config)
    result = {"checkpoint": anchor.identity, "splits": {}}
    for split in ("train", "val"):
        samples = anchor.samples(split)
        result["splits"][split] = {"cache": str(samples.resolve()), **summarize(cfg, split, samples)}
    args.out.parent.mkdir(parents=True, exist_ok=True)
    with args.out.open("x", encoding="utf-8") as handle:
        json.dump(result, handle, indent=2, allow_nan=False)
        handle.write("\n")
    print(json.dumps(result, indent=2), flush=True)


if __name__ == "__main__":
    main()
