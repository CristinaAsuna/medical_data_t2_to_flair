"""Score the reader study (card experiments/2026-11-30-reader-study); runs on the Mac, numpy + scipy + matplotlib.

    python experiments/2026-11-30-reader-study/analyze.py --answers scratch/reader_study/reader_formal-seed0_R1.json \
        --key scratch/reader_study/reader.key.json --slices scratch/reader_study/slices.npz \
        --out experiments/2026-11-30-reader-study/result.json --figure experiments/2026-11-30-reader-study/figures/reader_study.png

Primary: among F0/F1 pair trials answered left or right, the share choosing F1; 95% CI by bootstrapping subjects
(10000, seed 0); two-sided sign test. Everything else is exploratory (see the card).
"""
import argparse
import hashlib
import json
import subprocess
from pathlib import Path

import numpy as np
from scipy import ndimage
from scipy.stats import binomtest

N_BOOT, SEED = 10000, 0
METHODS = ("unet", "f0", "f1")


def sha(path):
    return hashlib.sha256(Path(path).read_bytes()).hexdigest()


def boot_ratio(subjects, num, den, seed=SEED):
    """Ratio sum(num)/sum(den) with a subject-level bootstrap CI; inputs are per-trial arrays."""
    subjects, num, den = np.asarray(subjects), np.asarray(num, float), np.asarray(den, float)
    ids = sorted(set(subjects))
    if not ids or den.sum() == 0:
        return {"value": None, "ci95": [None, None], "n": int(den.sum())}
    per = np.array([[num[subjects == s].sum(), den[subjects == s].sum()] for s in ids])
    rng = np.random.default_rng(seed)
    idx = rng.integers(0, len(ids), size=(N_BOOT, len(ids)))
    tot = per[idx].sum(axis=1)
    ok = tot[:, 1] > 0
    boots = tot[ok, 0] / tot[ok, 1]
    return {"value": float(num.sum() / den.sum()), "ci95": [float(np.percentile(boots, 2.5)),
                                                             float(np.percentile(boots, 97.5))], "n": int(den.sum())}


def boot_mean(subjects, values, seed=SEED):
    subjects, values = np.asarray(subjects), np.asarray(values, float)
    ids = sorted(set(subjects))
    if not ids:
        return {"mean": None, "ci95": [None, None], "n": 0}
    per = np.array([[values[subjects == s].sum(), (subjects == s).sum()] for s in ids])
    rng = np.random.default_rng(seed)
    tot = per[rng.integers(0, len(ids), size=(N_BOOT, len(ids)))].sum(axis=1)
    boots = tot[:, 0] / tot[:, 1]
    return {"mean": float(values.mean()), "ci95": [float(np.percentile(boots, 2.5)), float(np.percentile(boots, 97.5))],
            "n": int(values.size)}


def preference(trials, a, b):
    """Share of decided (non-tie) trials of the pair {a, b} that chose b."""
    subj, num, den, ties = [], [], [], 0
    for key, ans in trials:
        if {key["left"], key["right"]} != {a, b}:
            continue
        choice = ans["choice"]
        if choice == "same":
            ties += 1
            continue
        winner = key["left"] if choice == "left" else key["right"]
        subj.append(key["slice"]["subject"])
        num.append(winner == b)
        den.append(1)
    out = boot_ratio(subj, num, den)
    k, n = int(sum(num)), len(den)
    out.update({"chosen": b, "over": a, "wins": k, "decided": n, "ties": ties,
                "sign_test_p": float(binomtest(k, n, 0.5).pvalue) if n else None})
    return out


def seg_calls(d, sid, name, fp_dilate=5, min_extra=10, miss_frac=0.25):
    """S_eval on one slice: missing = >= 25% of GT pixels uncovered; extra = a >= 10-pixel component of the mask
    outside dilate(GT, 5) (2D, 8-connectivity)."""
    gt, seg = d["%s/gt" % sid].astype(bool), d["%s/seg_%s" % (sid, name)].astype(bool)
    missing = bool(gt.sum() and (gt & ~seg).sum() >= miss_frac * gt.sum())
    yy, xx = np.mgrid[-fp_dilate:fp_dilate + 1, -fp_dilate:fp_dilate + 1]
    far = seg & ~ndimage.binary_dilation(gt, structure=yy ** 2 + xx ** 2 <= fp_dilate ** 2)
    labels, n = ndimage.label(far, structure=np.ones((3, 3), bool))
    sizes = ndimage.sum(np.ones_like(far), labels, index=np.arange(1, n + 1)) if n else np.zeros(0)
    return missing, bool((np.asarray(sizes) >= min_extra).any())


def kappa(a, b):
    a, b = np.asarray(a, bool), np.asarray(b, bool)
    if a.size == 0:
        return None
    po = float((a == b).mean())
    pe = float(a.mean() * b.mean() + (1 - a.mean()) * (1 - b.mean()))
    return None if pe == 1 else (po - pe) / (1 - pe)


def analyze(answers, key, slices=None):
    trials = key["trials"]
    got = answers["answers"]
    pair = [(trials[t], got[t]) for t in trials if trials[t]["task"] == "pair" and t in got and got[t].get("choice")]
    diff = [(trials[t], got[t]) for t in trials if trials[t]["task"] == "diff" and t in got and "sharp" in got[t]]
    metrics = {"primary_f1_over_f0": preference(pair, "f0", "f1"),
               "f0_over_unet": preference(pair, "unet", "f0"), "f1_over_unet": preference(pair, "unet", "f1")}
    by = {m: [(k, a) for k, a in diff if k["cand"] == m] for m in METHODS + ("real",)}
    metrics["per_method"] = {}
    for m in METHODS:
        rows = by[m]
        subj = [k["slice"]["subject"] for k, _ in rows]
        metrics["per_method"][m] = {
            "sharpness": boot_mean(subj, [a["sharp"] for _, a in rows]),
            "missing_rate": boot_ratio(subj, [a["missing"] for _, a in rows], [1] * len(rows)),
            "extra_rate": boot_ratio(subj, [a["extra"] for _, a in rows], [1] * len(rows))}
    sharp = {m: {k["slice"]["sid"]: a["sharp"] for k, a in by[m]} for m in METHODS}
    metrics["sharpness_diff"] = {}
    for a_, b_ in (("f0", "unet"), ("f1", "unet"), ("f1", "f0")):
        common = sorted(set(sharp[a_]) & set(sharp[b_]))
        subj = [next(k["slice"]["subject"] for k, _ in by[a_] if k["slice"]["sid"] == s) for s in common]
        metrics["sharpness_diff"]["%s-%s" % (a_, b_)] = boot_mean(subj, [sharp[a_][s] - sharp[b_][s] for s in common])
    catch = by["real"]
    metrics["catch_false_alarm"] = {"n": len(catch), "rate": float(np.mean([a["missing"] or a["extra"] for _, a in catch]))
                                    if catch else None}
    if slices is not None:
        d = np.load(slices)
        human_m, human_e, seg_m, seg_e, per = [], [], [], [], {}
        for m in METHODS:
            for k, a in by[m]:
                sm, se = seg_calls(d, k["slice"]["sid"], m)
                human_m.append(a["missing"]); human_e.append(a["extra"]); seg_m.append(sm); seg_e.append(se)
                per.setdefault(m, []).append((sm, se))
        metrics["agreement_with_s_eval"] = {
            "missing": {"agree": float(np.mean(np.equal(human_m, seg_m))), "kappa": kappa(human_m, seg_m)},
            "extra": {"agree": float(np.mean(np.equal(human_e, seg_e))), "kappa": kappa(human_e, seg_e)},
            "s_eval_rates": {m: {"missing": float(np.mean([x[0] for x in v])), "extra": float(np.mean([x[1] for x in v]))}
                             for m, v in per.items()}}
    return metrics


def figure(metrics, path):
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    fig, axes = plt.subplots(1, 2, figsize=(8, 3.2))
    rows = [("F1 over F0", metrics["primary_f1_over_f0"]), ("F0 over UNet-L1", metrics["f0_over_unet"]),
            ("F1 over UNet-L1", metrics["f1_over_unet"])]
    for i, (label, r) in enumerate(rows):
        if r["value"] is not None:
            axes[0].errorbar(r["value"], i, xerr=[[r["value"] - r["ci95"][0]], [r["ci95"][1] - r["value"]]], fmt="o",
                             color="#3d6fd6", capsize=3)
    axes[0].axvline(0.5, color="#888", lw=0.8, ls="--")
    axes[0].set_yticks(range(len(rows)), [r[0] for r in rows])
    axes[0].set_xlim(0, 1)
    axes[0].set_xlabel("preference (decided trials, 95% CI)")
    names = {"unet": "UNet-L1", "f0": "F0", "f1": "F1"}
    for i, m in enumerate(METHODS):
        r = metrics["per_method"][m]["sharpness"]
        if r["mean"] is not None:
            axes[1].errorbar(i, r["mean"], yerr=[[r["mean"] - r["ci95"][0]], [r["ci95"][1] - r["mean"]]], fmt="o",
                             color="#3d6fd6", capsize=3)
    axes[1].set_xticks(range(len(METHODS)), [names[m] for m in METHODS])
    axes[1].set_ylim(1, 5)
    axes[1].set_ylabel("sharpness score (1-5)")
    fig.tight_layout()
    Path(path).parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(path, dpi=150)


def main():
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("--answers", required=True)
    parser.add_argument("--key", required=True)
    parser.add_argument("--slices", default=None)
    parser.add_argument("--out", required=True)
    parser.add_argument("--figure", default=None)
    args = parser.parse_args()
    answers, key = json.loads(Path(args.answers).read_text()), json.loads(Path(args.key).read_text())
    if answers["version"] != key["version"]:
        raise SystemExit("answers are for %s but the key is for %s" % (answers["version"], key["version"]))
    metrics = analyze(answers, key, args.slices)
    try:
        commit = subprocess.run(["git", "rev-parse", "--short", "HEAD"], capture_output=True, text=True,
                                cwd=Path(__file__).parent).stdout.strip()
    except OSError:
        commit = None
    result = {"exp": "2026-11-30-reader-study", "commit": commit, "config": None,
              "eval_set": "main_val, %d slices (reader study)" % len({t["slice"]["sid"] for t in key["trials"].values()}),
              "rater": answers.get("rater"), "version": key["version"], "answered": len(answers["answers"]),
              "n_trials": len(key["trials"]), "metrics": metrics, "baseline": None, "runtime_sec": None,
              "inputs": {"answers_sha256": sha(args.answers), "key_sha256": sha(args.key),
                         "slices_sha256": sha(args.slices) if args.slices else None},
              "outputs": "mac:%s (answers, key and slices stay in scratch/)" % Path(args.answers).parent}
    Path(args.out).parent.mkdir(parents=True, exist_ok=True)
    Path(args.out).write_text(json.dumps(result, indent=1) + "\n")
    if args.figure:
        figure(metrics, args.figure)
    p = metrics["primary_f1_over_f0"]
    print("F1 over F0: %s (95%% CI %s, decided %d, ties %d, sign p %s)" % (p["value"], p["ci95"], p["decided"],
                                                                          p["ties"], p["sign_test_p"]))


if __name__ == "__main__":
    main()
