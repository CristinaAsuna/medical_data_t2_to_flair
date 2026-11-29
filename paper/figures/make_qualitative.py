"""Qualitative comparison and failure cases on main_val, rendered from cached predictions (nothing is regenerated).

Runs on the cluster, where the processed data, the sample caches and S_eval live:
    source tools/env.sh && python paper/figures/make_qualitative.py

Writes paper/figures/qualitative.pdf and paper/data/qualitative_selection.json.

Selection rule (fixed in this file before rendering; uses only F1@50k per-subject metrics on main_val):
  (a) representative: the subject with the lower-median F1@50k Dice; slice with the largest GT tumor area;
  (b) invented structure: the subject with the largest F1@50k false-positive volume; slice with the most
      F1@50k S_eval voxels farther than 5 voxels (3D) from the tumor;
  (c) lost structure: the subject with the largest F1@50k miss rate; slice with the most GT voxels that the
      F1@50k S_eval mask misses.
A subject already used by an earlier case is skipped in favour of the next one in the same ranking.
"""
import json
import re
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
import numpy as np  # noqa: E402
import torch  # noqa: E402
from scipy import ndimage  # noqa: E402

from t2flair import config  # noqa: E402
from t2flair.common import device  # noqa: E402
from t2flair.data import load_volume, volume_inputs  # noqa: E402
from t2flair.metrics import _ball  # noqa: E402
from t2flair.train_seg import load_segmenter, predict_volume  # noqa: E402

PAPER = Path(__file__).resolve().parents[1]
ROOT = PAPER.parent
F1 = "F1 (T2 start)"
METHODS = [  # (column label, result file whose "outputs" names the sample cache)
    ("UNet-$\\ell_1$", "experiments/2026-11-26-baseline-unet-l1/result.json"),
    ("pix2pix", "experiments/2026-11-26-baseline-pix2pix/result.json"),
    ("SelfRDB", "experiments/2026-11-27-baseline-selfrdb/result.json"),
    ("F0 (noise start)", "experiments/2026-11-28-f0-noise-start/result.json"),
    (F1, "paper/data/f1_step50k_main_val.json"),
]
CASES = [("a", "representative", "dice", "median"), ("b", "invented structure", "fp_volume", "max"),
         ("c", "lost structure", "miss_rate", "max")]


def samples_path(result):
    match = re.search(r"samples \S+?:(\S+)", result["outputs"])
    return Path(match.group(1))


def load_pred(result, subject, z):
    with np.load(samples_path(result) / (subject + ".npz")) as f:
        if not np.array_equal(f["z"], z):
            raise ValueError("slice index mismatch for %s" % subject)
        pred = f["pred"].astype(np.float32)
    if not np.isfinite(pred).all():
        raise ValueError("nonfinite prediction for %s" % subject)
    return pred


def select(rows):
    used, picks = set(), []
    for tag, name, metric, rule in CASES:
        ranked = sorted(rows, key=lambda r: r[metric], reverse=rule == "max")
        if rule == "median":
            mid = (len(ranked) - 1) // 2
            ranked = ranked[mid:] + ranked[:mid][::-1]
        pick = next(r for r in ranked if r["subject"] not in used)
        used.add(pick["subject"])
        picks.append((tag, name, metric, rule, pick["subject"]))
    return picks


def main():
    cfg = config.load()
    dev = device()
    s_eval = load_segmenter(cfg, "s_eval", dev)
    thr = cfg["seg"]["threshold"]
    fp_dilate = cfg["eval"]["fp_dilate"]
    results = {label: json.loads((ROOT / path).read_text()) for label, path in METHODS}
    per_subject = {label: {r["subject"]: r for r in res["per_subject"]["model"]} for label, res in results.items()}
    picks = select(results[F1]["per_subject"]["model"])

    cases = []
    for tag, name, metric, rule, subject in picks:
        inp = volume_inputs(load_volume(cfg["data"]["processed"], subject))
        z = inp["z"]
        g = inp["tumor"][:, 0].numpy() > 0
        preds = {label: load_pred(res, subject, z) for label, res in results.items()}
        p_f1 = predict_volume(s_eval, torch.from_numpy(preds[F1])[:, None], dev, thr)
        near = ndimage.binary_dilation(g, structure=_ball(fp_dilate))
        if metric == "dice":
            score = g.reshape(len(z), -1).sum(1)
        elif metric == "fp_volume":
            score = (p_f1 & ~near).reshape(len(z), -1).sum(1)
        else:
            score = (g & ~p_f1).reshape(len(z), -1).sum(1)
        k = int(score.argmax())
        t2, real = inp["source"][k, 0].numpy(), inp["target"][k, 0].numpy()
        masks = {label: predict_volume(s_eval, torch.from_numpy(p[k:k + 1])[:, None], dev, thr)[0]
                 for label, p in preds.items()}
        masks["real"] = predict_volume(s_eval, inp["target"][k:k + 1], dev, thr)[0]
        cases.append(dict(tag=tag, name=name, rule="%s F1@50k %s" % (rule, metric), subject=subject, z=int(z[k]),
                          t2=t2, real=real, gt=g[k], near=near[k], preds={l: p[k] for l, p in preds.items()},
                          masks=masks, metrics={l: {m: per_subject[l][subject][m] for m in
                                                    ("dice", "fp_volume", "miss_rate", "fp_lesions", "psnr")}
                                                for l in per_subject}))

    plt.rcParams.update({"font.size": 6.5, "pdf.fonttype": 42})
    cols = ["T2 (input)", "FLAIR (real)"] + [label for label, _ in METHODS]
    fig, axes = plt.subplots(2 * len(cases), len(cols), figsize=(7.16, 2.05 * len(cases)),
                             gridspec_kw={"hspace": 0.06, "wspace": 0.03})
    for i, case in enumerate(cases):
        top, bot = axes[2 * i], axes[2 * i + 1]
        images = [case["t2"], case["real"]] + [case["preds"][l] for l, _ in METHODS]
        masks = [None, case["masks"]["real"]] + [case["masks"][l] for l, _ in METHODS]
        for j, (ax, img, mask) in enumerate(zip(top, images, masks)):
            ax.imshow(img.T, cmap="gray", origin="lower", vmin=-1, vmax=1)
            ax.contour(case["gt"].T, levels=[0.5], colors="#22d3ee", linewidths=0.5, origin="lower")
            if mask is not None and mask.any():
                ax.contour(mask.T, levels=[0.5], colors="#facc15", linewidths=0.5, origin="lower")
            if i == 0:
                ax.set_title(cols[j], fontsize=6.5)
            if j >= 2:
                m = case["metrics"][cols[j]]
                ax.text(0.02, 0.02, "Dice %.2f  FP %.1fk" % (m["dice"], m["fp_volume"] / 1e3), color="w",
                        fontsize=5, transform=ax.transAxes, va="bottom")
        for j, ax in enumerate(bot):
            if j >= 2:
                err = np.abs(case["preds"][cols[j]] - case["real"]) / 2
                ax.imshow(err.T, cmap="magma", origin="lower", vmin=0, vmax=0.5)
                ax.contour(case["gt"].T, levels=[0.5], colors="#22d3ee", linewidths=0.4, origin="lower")
        top[0].text(-0.08, 0.5, "(%s) %s" % (case["tag"], case["name"]), rotation=90, transform=top[0].transAxes,
                    ha="right", va="center", fontsize=6.5)
        bot[0].text(0.5, 0.5, "subject %s\nslice z=%d\n\n|error| (0 to 0.5)\nbelow each method" % (
            case["subject"][-5:], case["z"]), transform=bot[0].transAxes, ha="center", va="center", fontsize=5.5)
        for ax in list(top) + list(bot):
            ax.set_xticks([])
            ax.set_yticks([])
            for s in ax.spines.values():
                s.set_visible(False)
    fig.savefig(PAPER / "figures" / "qualitative.pdf", bbox_inches="tight")
    plt.close(fig)
    selection = [{k: c[k] for k in ("tag", "name", "rule", "subject", "z", "metrics")} for c in cases]
    (PAPER / "data" / "qualitative_selection.json").write_text(json.dumps(selection, indent=1) + "\n")
    print("wrote qualitative.pdf;", [(c["tag"], c["subject"], c["z"]) for c in cases])


if __name__ == "__main__":
    main()
