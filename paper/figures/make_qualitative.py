"""Qualitative comparison and failure cases on main_val from cached predictions (nothing is regenerated), plus the image
thumbnails of the overview figure.

Two steps:
  cluster (data, sample caches and S_eval live there; CPU is enough):
      source tools/env.sh && python paper/figures/make_qualitative.py --extract
      -> scratch/qualitative_slices.npz (selected slices, S_eval masks) and paper/data/qualitative_selection.json
  anywhere (only numpy + matplotlib):
      python paper/figures/make_qualitative.py [--slices scratch/qualitative_slices.npz]
      -> paper/figures/qualitative.pdf and paper/figures/overview/*.png

Selection rule (fixed in this file before rendering; uses only F1@80k and real-FLAIR per-subject metrics on main_val):
  (a) representative: the subject with the lower-median F1@80k Dice; slice with the largest GT tumor area;
  (b) invented structure: the subject with the largest F1@80k false-positive volume; slice with the most
      F1@80k S_eval voxels farther than 5 voxels (3D) from the tumor;
  (c) lost structure: the subject with the largest F1@80k excess miss rate over real FLAIR
      (miss_rate(F1@80k) - miss_rate(real_flair)); slice with the most GT voxels detected on real FLAIR
      but missed by F1@80k.
A subject already used by an earlier case is skipped in favour of the next one in the same ranking.
"""
import argparse
import json
import re
import sys
from pathlib import Path

import numpy as np

PAPER = Path(__file__).resolve().parents[1]
ROOT = PAPER.parent
F1 = "F1 (ours)"
METHODS = [  # (column label, result file whose "outputs" names the sample cache)
    ("UNet-$\\ell_1$", "experiments/2026-11-26-baseline-unet-l1/result.json"),
    ("pix2pix", "experiments/2026-11-26-baseline-pix2pix/result.json"),
    ("SelfRDB", "experiments/2026-11-27-baseline-selfrdb/result.json"),
    ("F0", "experiments/2026-11-28-f0-noise-start/result.json"),
    (F1, "experiments/2026-11-24-trunk-bridge-fm/result.json"),
]
CASES = [("a", "Representative", "dice", "median"), ("b", "Invented structure", "fp_volume", "max"),
         ("c", "Missed tumor", "excess_miss_rate", "max")]
GUIDE = {"a": "yellow $\\approx$ cyan: tumor found", "b": "no tumor on slice: all yellow is invented",
         "c": "cyan without yellow: tumor missed"}  # one-line reading guide under each row label
SLICES = ROOT / "scratch" / "qualitative_slices.npz"


# ----------------------------------------------------------------------------------------------- extract (cluster)
def select(rows, real_rows):
    real_map = {r["subject"]: r for r in real_rows}
    used, picks = set(), []
    for tag, name, metric, rule in CASES:
        key_fn = (lambda r: r["miss_rate"] - real_map[r["subject"]]["miss_rate"]) if metric == "excess_miss_rate" else (lambda r, m=metric: r[m])
        ranked = sorted(rows, key=key_fn, reverse=rule == "max")
        if rule == "median":
            mid = (len(ranked) - 1) // 2
            ranked = ranked[mid:] + ranked[:mid][::-1]
        pick = next(r for r in ranked if r["subject"] not in used)
        used.add(pick["subject"])
        picks.append((tag, name, metric, rule, pick["subject"]))
    return picks


def extract():
    import torch
    from scipy import ndimage

    from t2flair import config
    from t2flair.common import device
    from t2flair.data import load_volume, volume_inputs
    from t2flair.metrics import _ball
    from t2flair.train_seg import load_segmenter, predict_volume

    def samples_path(result):
        return Path(re.search(r"samples \S+?:(\S+)", result["outputs"]).group(1))

    def load_pred(result, subject, z):
        with np.load(samples_path(result) / (subject + ".npz")) as f:
            if not np.array_equal(f["z"], z):
                raise ValueError("slice index mismatch for %s" % subject)
            pred = f["pred"].astype(np.float32)
        if not np.isfinite(pred).all():
            raise ValueError("nonfinite prediction for %s" % subject)
        return pred

    cfg = config.load()
    dev = device()
    s_eval = load_segmenter(cfg, "s_eval", dev)
    thr = cfg["seg"]["threshold"]
    results = {label: json.loads((ROOT / path).read_text()) for label, path in METHODS}
    per_subject = {label: {r["subject"]: r for r in res["per_subject"]["model"]} for label, res in results.items()}
    seg = lambda img: predict_volume(s_eval, torch.from_numpy(np.ascontiguousarray(img[None, None])).float(), dev, thr)[0]
    arrays, selection = {}, []
    for tag, name, metric, rule, subject in select(results[F1]["per_subject"]["model"], results[F1]["per_subject"]["real_flair"]):
        inp = volume_inputs(load_volume(cfg["data"]["processed"], subject))
        z = inp["z"]
        g = inp["tumor"][:, 0].numpy() > 0
        preds = {label: load_pred(res, subject, z) for label, res in results.items()}
        p_f1 = predict_volume(s_eval, torch.from_numpy(preds[F1])[:, None], dev, thr)
        p_real = predict_volume(s_eval, inp["target"], dev, thr)
        near = ndimage.binary_dilation(g, structure=_ball(cfg["eval"]["fp_dilate"]))
        excess_mask = g & p_real & ~p_f1
        miss_mask = excess_mask if excess_mask.any() else (g & ~p_f1)
        score = {"dice": g, "fp_volume": p_f1 & ~near, "excess_miss_rate": miss_mask}[metric].reshape(len(z), -1).sum(1)
        k = int(score.argmax())
        real = inp["target"][k, 0].numpy()
        arrays.update({f"{tag}/t2": inp["source"][k, 0].numpy(), f"{tag}/real": real, f"{tag}/gt": g[k],
                       f"{tag}/near": near[k], f"{tag}/brain": inp["brain"][k, 0].numpy() > 0, f"{tag}/real_seg": p_real[k]})
        for i, (label, _) in enumerate(METHODS):
            arrays[f"{tag}/pred{i}"] = preds[label][k]
            arrays[f"{tag}/seg{i}"] = seg(preds[label][k])
        selection.append({"tag": tag, "name": name, "rule": "%s F1@80k %s" % (rule, metric), "subject": subject,
                          "z": int(z[k]), "metrics": {l: {m: per_subject[l][subject][m] for m in
                                                          ("dice", "fp_volume", "miss_rate", "fp_lesions", "psnr")}
                                                      for l in per_subject}})
    SLICES.parent.mkdir(exist_ok=True)
    np.savez_compressed(SLICES, **{k: (v.astype(np.float16) if v.dtype.kind == "f" else v) for k, v in arrays.items()})
    (PAPER / "data" / "qualitative_selection.json").write_text(json.dumps(selection, indent=1) + "\n")
    print("wrote", SLICES, [(s["tag"], s["subject"], s["z"]) for s in selection])


# ----------------------------------------------------------------------------------------------- render (anywhere)
def crop_box(brain, pad=6):
    ys, xs = np.nonzero(brain)
    cy, cx = (ys.min() + ys.max()) / 2, (xs.min() + xs.max()) / 2
    half = max(ys.max() - ys.min(), xs.max() - xs.min()) / 2 + pad
    y0, x0 = int(round(cy - half)), int(round(cx - half))
    size = int(round(2 * half))
    y0, x0 = max(0, min(y0, brain.shape[0] - size)), max(0, min(x0, brain.shape[1] - size))
    return y0, x0, min(size, brain.shape[0], brain.shape[1])


def roi_center(mask, fallback):
    ys, xs = np.nonzero(mask)
    return (int(ys.mean()), int(xs.mean())) if ys.size else fallback


def render(path):
    sys.path.insert(0, str(Path(__file__).resolve().parent))
    import style
    style.apply()
    plt = style.plt
    from matplotlib.lines import Line2D
    from matplotlib.patches import Rectangle

    d = np.load(path)
    selection = {s["tag"]: s for s in json.loads((PAPER / "data" / "qualitative_selection.json").read_text())}
    trunk = json.loads((ROOT / "experiments/2026-11-24-trunk-bridge-fm/result.json").read_text())
    reference = {r["subject"]: r for r in trunk["per_subject"]["real_flair"]}  # S_eval on real FLAIR, same subjects
    labels = [l for l, _ in METHODS]
    display_labels = {
        "UNet-$\\ell_1$": "U-Net ($\\ell_1$)",
        "pix2pix": "pix2pix",
        "SelfRDB": "SelfRDB",
        "F0": "CFM-Noise",
        F1: "BBFM (ours)",
    }
    f1i = labels.index(F1)
    cols = ["T2 (input)"] + [display_labels[l] for l in labels] + ["FLAIR (reference)"]
    roi_halves = {"a": 27, "b": 24, "c": 26}  # half-size of the magnified region per case (pixels)

    # Layout: per case an image row and an error row; a thin spacer between cases; a legend row at the bottom.
    n = len(CASES)
    heights = []
    for i in range(n):
        heights += [1.0, 1.0] + ([0.12] if i < n - 1 else [])
    fig = plt.figure(figsize=(style.TEXT_W, 0.95 * sum(heights) + 0.25))
    gs = fig.add_gridspec(len(heights), len(cols), height_ratios=heights, hspace=0.04, wspace=0.03,
                          left=0.06, right=0.995, top=0.965, bottom=0.04)
    row = 0
    for tag, name, _, _ in CASES:
        g = lambda k: d[f"{tag}/{k}"].astype(np.float32) if d[f"{tag}/{k}"].dtype.kind == "f" else d[f"{tag}/{k}"]
        gt, near, real, brain = g("gt"), g("near"), g("real"), g("brain")
        y0, x0, size = crop_box(brain | (g("t2") > -0.99))
        if tag == "a":
            center = roi_center(gt, (96, 96))
        elif tag == "b":
            center = roi_center(g(f"seg{f1i}") & ~near, (96, 96))
        else:
            center = roi_center(gt & ~g(f"seg{f1i}"), roi_center(gt, (96, 96)))
        roi_half = roi_halves[tag]
        cy = min(max(center[0], roi_half), real.shape[0] - roi_half)
        cx = min(max(center[1], roi_half), real.shape[1] - roi_half)
        imgs = [g("t2")] + [g(f"pred{i}") for i in range(len(labels))] + [real]
        segs = [None] + [g(f"seg{i}") for i in range(len(labels))] + [g("real_seg")]
        for j, (img, sg) in enumerate(zip(imgs, segs)):
            ax = fig.add_subplot(gs[row, j])
            view = lambda a: a[y0:y0 + size, x0:x0 + size].T
            ax.imshow(view(img), cmap="gray", vmin=-1, vmax=1, origin="lower", interpolation="none")
            ax.contour(view(gt.astype(float)), levels=[0.5], colors=style.GT_COLOR, linewidths=0.45, origin="lower")
            if sg is not None and sg.any():
                ax.contour(view(sg.astype(float)), levels=[0.5], colors=style.SEG_COLOR, linewidths=0.45, origin="lower")
            # ROI box and magnified inset (lower right), both in display (transposed, cropped) coordinates
            bx, by = cy - roi_half - y0, cx - roi_half - x0
            ax.add_patch(Rectangle((bx, by), 2 * roi_half, 2 * roi_half, fill=False, ec="white", lw=0.5, ls=(0, (2, 1.5))))
            rx, ry = (cy - y0) / size, (cx - x0) / size  # ROI centre in axes fractions
            ins = ax.inset_axes([0.0 if rx > 0.5 else 0.58, 0.0 if ry > 0.5 else 0.58, 0.42, 0.42])
            sub = lambda a: a[cy - roi_half:cy + roi_half, cx - roi_half:cx + roi_half].T
            ins.imshow(sub(img), cmap="gray", vmin=-1, vmax=1, origin="lower", interpolation="none")
            ins.contour(sub(gt.astype(float)), levels=[0.5], colors=style.GT_COLOR, linewidths=0.45, origin="lower")
            if sg is not None and sub(sg).any():
                ins.contour(sub(sg.astype(float)), levels=[0.5], colors=style.SEG_COLOR, linewidths=0.45, origin="lower")
            for a in (ax, ins):
                a.set_xticks([])
                a.set_yticks([])
            for s in ins.spines.values():
                s.set_edgecolor("white")
                s.set_linewidth(0.6)
            for s in ax.spines.values():
                s.set_visible(False)
            if row == 0:
                ax.set_title(cols[j], fontsize=7.5, pad=2.5, fontweight="bold" if cols[j] == "BBFM (ours)" else "normal")
            if 1 <= j <= len(labels) + 1:
                m = (selection[tag]["metrics"][labels[j - 1]] if j <= len(labels)
                     else reference[selection[tag]["subject"]])
                inset_right, inset_top = rx <= 0.5, ry <= 0.5  # same rule as the inset placement above
                # the ROI box sits in the opposite corner of the inset, so the free top corner is:
                text_right = (not inset_right) if inset_top else inset_right
                tx = 0.97 if text_right else 0.03
                ax.text(tx, 0.97, "%.2f / %.1fk" % (m["dice"], m["fp_volume"] / 1e3), transform=ax.transAxes,
                        ha="right" if tx > 0.5 else "left", va="top", fontsize=5.6, color="white",
                        bbox=dict(boxstyle="square,pad=0.15", fc="black", ec="none", alpha=0.6))
            if j == 0:
                ax.text(-0.15, 0.5, "(%s) %s" % (tag, name), transform=ax.transAxes, rotation=90, ha="right", va="center",
                        fontsize=7.5)
                ax.text(-0.05, 0.5, GUIDE[tag], transform=ax.transAxes, rotation=90, ha="right", va="center",
                        fontsize=6, color=style.MUTED, style="italic")
                if not gt.any():
                    ax.text(0.03, 0.97, "no tumor on this slice", transform=ax.transAxes, ha="left", va="top",
                            fontsize=5.6, color=style.GT_COLOR,
                            bbox=dict(boxstyle="square,pad=0.15", fc="black", ec="none", alpha=0.6))
            if sg is not None and not sg.any() and gt.any():
                inset_right, inset_top = rx <= 0.5, ry <= 0.5
                dx = 0.03 if (inset_right or inset_top) else 0.97
                ax.text(dx, 0.03, "$\\mathcal{S}$:\nno detection", transform=ax.transAxes,
                        ha="left" if dx < 0.5 else "right", va="bottom",
                        fontsize=5.2, color=style.SEG_COLOR, linespacing=1.05,
                        bbox=dict(boxstyle="square,pad=0.15", fc="black", ec="none", alpha=0.65))
        for j in range(len(cols)):
            ax = fig.add_subplot(gs[row + 1, j])
            ax.set_xticks([])
            ax.set_yticks([])
            for s in ax.spines.values():
                s.set_visible(False)
            if 1 <= j <= len(labels):
                err = np.abs(imgs[j] - real) / 2
                im = ax.imshow(err[y0:y0 + size, x0:x0 + size].T, cmap="magma", vmin=0, vmax=0.4, origin="lower", interpolation="none")
                ax.contour(gt[y0:y0 + size, x0:x0 + size].T.astype(float), levels=[0.5], colors=style.GT_COLOR,
                           linewidths=0.35, origin="lower")
            elif j == 0:
                ax.text(0.5, 0.5, "subject %s\nslice %d" % (selection[tag]["subject"].split("_")[-1], selection[tag]["z"]),
                        transform=ax.transAxes, ha="center", va="center", fontsize=6.5, color=style.MUTED)
            else:
                cax = ax.inset_axes([0.06, 0.08, 0.08, 0.84])
                cb = fig.colorbar(im, cax=cax)
                cb.set_ticks([0, 0.2, 0.4])
                cb.ax.tick_params(labelsize=6, width=0.4, length=1.5)
                cb.outline.set_linewidth(0.4)
                ax.text(0.62, 0.5, "absolute\nerror", transform=ax.transAxes, ha="center", va="center", fontsize=6.5,
                        rotation=90)
        row += 3
    handles = [Line2D([], [], color=style.GT_COLOR, lw=1.0, label="ground-truth tumor"),
               Line2D([], [], color=style.SEG_COLOR, lw=1.0, label="reference segmenter $\\mathcal{S}$"),
               Line2D([], [], color=style.INK, lw=0.7, ls=(0, (2, 1.5)), label="magnified region (inset)")]
    fig.legend(handles=handles, loc="lower center", ncol=3, bbox_to_anchor=(0.52, -0.005), handlelength=1.6,
               columnspacing=1.6, fontsize=7)
    fig.savefig(PAPER / "figures" / "qualitative.pdf", dpi=300)
    plt.close(fig)
    overview_thumbnails(d)
    print("wrote qualitative.pdf and overview thumbnails")


def overview_thumbnails(d):
    """Image thumbnails for the overview figure, all from case (a); x_t is the training interpolant at t=0.5."""
    import matplotlib.pyplot as plt
    out = PAPER / "figures" / "overview"
    out.mkdir(exist_ok=True)
    f1i = [l for l, _ in METHODS].index(F1)
    g = lambda k: d[f"a/{k}"].astype(np.float32) if d[f"a/{k}"].dtype.kind == "f" else d[f"a/{k}"]
    t2, real, pred, brain, gt, seg = g("t2"), g("real"), g(f"pred{f1i}"), g("brain"), g("gt"), g(f"seg{f1i}")
    y0, x0, size = crop_box(brain | (t2 > -0.99))
    rng = np.random.default_rng(0)
    xt = np.clip(0.5 * t2 + 0.5 * real + 0.5 * np.sqrt(0.25) * rng.standard_normal(t2.shape), -1, 1)
    xt[~(brain | (t2 > -0.99))] = -1 + 0.5 * np.sqrt(0.25) * rng.standard_normal(t2.shape)[~(brain | (t2 > -0.99))]
    noise = np.clip(rng.standard_normal(t2.shape) * 0.6, -1, 1)
    view = lambda a: a[y0:y0 + size, x0:x0 + size].T[::-1]
    for name, img in [("t2", t2), ("xt", xt), ("f1", pred), ("real", real), ("noise", noise)]:
        plt.imsave(out / f"{name}.png", np.clip((view(img) + 1) / 2, 0, 1), cmap="gray", vmin=0, vmax=1)
    rgb = np.repeat(np.clip((view(pred) + 1) / 2, 0, 1)[..., None], 3, axis=2)
    over = view(seg.astype(float)) > 0.5
    rgb[over] = 0.55 * rgb[over] + 0.45 * np.array([1.0, 0.83, 0.0])
    edge = view(gt.astype(float)) > 0.5
    from scipy import ndimage as ndi  # boundary of the GT mask
    edge = edge & ~ndi.binary_erosion(edge)
    rgb[edge] = [0.0, 0.82, 1.0]
    plt.imsave(out / "seg.png", rgb)


def main():
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("--extract", action="store_true", help="cluster step: select slices and run S_eval")
    parser.add_argument("--slices", default=str(SLICES))
    args = parser.parse_args()
    if args.extract:
        extract()
    else:
        render(Path(args.slices))


if __name__ == "__main__":
    main()
