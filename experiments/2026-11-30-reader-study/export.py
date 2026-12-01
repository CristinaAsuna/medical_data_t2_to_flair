"""Export the reader-study slices from cached predictions (card experiments/2026-11-30-reader-study).

    cluster (data, sample caches and S_eval live there; CPU is enough):
        source tools/env.sh && python experiments/2026-11-30-reader-study/export.py --out scratch/reader_study/slices.npz

Nothing is generated: UNet-L1@50k, F0@50k and F1@50k outputs come from the main_val caches named in their
result.json "outputs". Per subject (main_val, split order): the slice with the largest GT tumor area ("max") and,
with rng seed [0, subject number], one random slice with GT area >= 50 pixels at least 5 slices away from it
("rand"). The 3 slices of the pilot page (paper/data/qualitative_selection.json) are never selected; the next slice
under the same rule is used instead. Writes <out> (float16 images, bool masks, incl. S_eval 2D masks seg_<name>)
and <out>.json (the slice list).
"""
import argparse
import json
import re
import sys
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[2]
SOURCES = {"unet": "experiments/2026-11-26-baseline-unet-l1/result.json",
           "f0": "experiments/2026-11-28-f0-noise-start/result.json",
           "f1": "paper/data/f1_step50k_main_val.json"}
MIN_AREA, MIN_GAP = 50, 5


def pilot_slices():
    sel = json.loads((ROOT / "paper/data/qualitative_selection.json").read_text())
    return {(s["subject"], int(s["z"])) for s in sel}


def pick(subject, z, area, excluded):
    """Indices (into the kept slices) of the max slice and the random slice, or None for a missing one."""
    order = [k for k in np.argsort(-area, kind="stable") if area[k] > 0 and (subject, int(z[k])) not in excluded]
    if not order:
        return None, None
    k_max = int(order[0])
    rng = np.random.default_rng([0, int(subject[-5:])])
    pool = [k for k in range(len(z)) if area[k] >= MIN_AREA and abs(int(z[k]) - int(z[k_max])) >= MIN_GAP
            and (subject, int(z[k])) not in excluded]
    return k_max, (int(rng.choice(pool)) if pool else None)


def main():
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("--out", default="scratch/reader_study/slices.npz")
    args = parser.parse_args()
    sys.path.insert(0, str(ROOT / "src"))
    import torch

    from t2flair import config
    from t2flair.common import device
    from t2flair.data import load_volume, volume_inputs
    from t2flair.splits import load_split
    from t2flair.train_seg import load_segmenter, predict_volume

    cfg = config.load()
    dev = device()
    s_eval = load_segmenter(cfg, "s_eval", dev)
    thr = cfg["seg"]["threshold"]
    caches = {}
    for name, path in SOURCES.items():
        result = json.loads((ROOT / path).read_text())
        caches[name] = Path(re.search(r"samples \S+?:(\S+)", result["outputs"]).group(1))
    excluded = pilot_slices()
    arrays, meta = {}, []
    for subject in load_split(cfg["data"]["splits"], "val"):
        inp = volume_inputs(load_volume(cfg["data"]["processed"], subject))
        z = inp["z"]
        g = inp["tumor"][:, 0].numpy() > 0
        k_max, k_rand = pick(subject, z, g.reshape(len(z), -1).sum(1), excluded)
        preds = {}
        for name, cache in caches.items():
            with np.load(cache / (subject + ".npz")) as f:
                if not np.array_equal(f["z"], z):
                    raise ValueError("slice index mismatch for %s in %s" % (subject, name))
                preds[name] = f["pred"].astype(np.float32)
            if not np.isfinite(preds[name]).all():
                raise ValueError("nonfinite prediction for %s in %s" % (subject, name))
        for rule, k in (("max", k_max), ("rand", k_rand)):
            if k is None:
                print("skip", subject, rule, flush=True)
                continue
            sid = "s%03d" % len(meta)
            real = inp["target"][k, 0].numpy()
            images = {"real": real, **{name: p[k] for name, p in preds.items()}}
            stack = torch.from_numpy(np.stack(list(images.values()))[:, None]).float()
            masks = predict_volume(s_eval, stack, dev, thr)
            for (name, image), mask in zip(images.items(), masks):
                arrays["%s/%s" % (sid, name)] = image.astype(np.float16)
                arrays["%s/seg_%s" % (sid, name)] = mask
            arrays[sid + "/gt"] = g[k]
            arrays[sid + "/brain"] = inp["brain"][k, 0].numpy() > 0
            meta.append({"sid": sid, "subject": subject, "z": int(z[k]), "rule": rule, "gt_area": int(g[k].sum())})
        print("slices", subject, [m["z"] for m in meta if m["subject"] == subject], flush=True)
    out = ROOT / args.out if not Path(args.out).is_absolute() else Path(args.out)
    out.parent.mkdir(parents=True, exist_ok=True)
    np.savez_compressed(out, **arrays)
    out.with_suffix(".json").write_text(json.dumps(meta, indent=1) + "\n")
    print("wrote", out, len(meta), "slices;", "caches", {k: str(v) for k, v in caches.items()})


if __name__ == "__main__":
    main()
