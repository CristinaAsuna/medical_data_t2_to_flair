"""Figures and generated tables for paper/main.tex (everything except the image figures of make_qualitative.py).

    PYTHONPATH=src uv run --offline --with numpy --with matplotlib --with scipy python3 paper/figures/make_figures.py

Writes paper/figures/*.pdf and paper/tables/*.tex. Numbers come from:
  experiments/<id>/result.json     model, identity and real-FLAIR metrics and paired comparisons on main_val
  data/f1_step50k_main_val.json    F1@50k evaluation (trunk step50k.pt; equal-update reference)
  data/convergence_curves.json     validation-subset EMA PSNR trajectories from cluster runs/*/model/log.jsonl
  data/literature.json             published T2->FLAIR results with their protocols (verified against primary sources)
"""
import json
import sys
from pathlib import Path

import numpy as np

PAPER = Path(__file__).resolve().parents[1]
ROOT = PAPER.parent
sys.path.insert(0, str(Path(__file__).resolve().parent))
sys.path.insert(0, str(ROOT / "src"))
import style  # noqa: E402
from t2flair.compare import _rows, compare_metric  # noqa: E402

style.apply()
plt = style.plt

FIG, TAB, DATA = PAPER / "figures", PAPER / "tables", PAPER / "data"
EXPS = {
    "f1_80k": "2026-11-24-trunk-bridge-fm",
    "unet_l1": "2026-11-26-baseline-unet-l1",
    "pix2pix": "2026-11-26-baseline-pix2pix",
    "selfrdb": "2026-11-27-baseline-selfrdb",
    "f0": "2026-11-28-f0-noise-start",
    "f1_sig0": "2026-11-28-f1-sigma0-ode",
    "repa_v1": "2026-11-28-h2-strain-repa",
}
VALIDITY = {
    "robust": "2026-11-30-robust-evaluator",
    "sensitivity": "2026-11-30-evaluator-sensitivity",
    "sharpness": "2026-11-29-sharpness-matched",
    "f1_100k": "2026-11-30-f1-100k",
}


def load_results():
    """Model metrics on main_val from each experiment's result.json (F1@50k from the trunk's step50k evaluation)."""
    res = {key: json.loads((ROOT / "experiments" / exp / "result.json").read_text()) for key, exp in EXPS.items()}
    res["f1_50k"] = json.loads((DATA / "f1_step50k_main_val.json").read_text())
    res.update({key: json.loads((ROOT / "experiments" / exp / "result.json").read_text()) for key, exp in VALIDITY.items()})
    for key, d in res.items():
        assert d["eval_set"] == "main_val", key
    return res


def num(v, fmt):
    return (fmt % v).replace("-", "$-$")


def signed(fmt, v):
    if abs(v) < 1e-12:
        v = 0.0
    return (fmt % v).replace("-", "$-$").replace("+", "$+$")


def pair_stats(a_res, b_res, metrics, seed=0, fallback_comp=None):
    """Compute paired per-subject statistics (A minus B), falling back to archived comparisons when per_subject is trimmed."""
    if "per_subject" in a_res and "per_subject" in b_res:
        a_rows, b_rows = _rows(a_res, "model"), _rows(b_res, "model")
        return {m: compare_metric(a_rows, b_rows, m, seed=seed) for m in metrics}
    comp = a_res.get("comparisons", {}).get(fallback_comp, {}).get("metrics", {}) if fallback_comp else {}
    out = {}
    for m in metrics:
        if m in comp:
            out[m] = comp[m]
        else:
            diff = a_res["metrics"]["model"][m]["mean"] - b_res["metrics"]["model"][m]["mean"]
            out[m] = {"diff": diff, "ci95": None, "p": None}
    return out


# --------------------------------------------------------------------------------------------- Fig.: convergence curves
def convergence_figure():
    """Validation-subset EMA PSNR trajectories demonstrating why F1 converges at 80k while UNet-L1 and F0 plateau by 50k."""
    data = json.loads((DATA / "convergence_curves.json").read_text())["curves"]
    fig, ax = plt.subplots(figsize=(style.COL_W, 1.85))

    series = [
        ("unet_l1", "UNet-$\\ell_1$", style.METHOD_COLORS["UNet-L1"], "-", "s"),
        ("f0", "F0 (noise)", style.METHOD_COLORS["F0"], "-", "^"),
        ("pix2pix", "pix2pix", style.METHOD_COLORS["pix2pix"], "-", "D"),
        ("f1_80k", "F1 (bridge)", style.METHOD_COLORS["F1"], "-", "o"),
    ]
    for key, label, col, ls, mk in series:
        pts = data[key]
        xs = [p["step"] / 1000.0 for p in pts]
        ys = [p["val_psnr"] for p in pts]
        ax.plot(xs, ys, color=col, ls=ls, marker=mk, markersize=2.6, lw=1.1, label=label, zorder=3)

    # Dashed extension of F1 from 80k to 100k showing saturation
    f1_ext = [data["f1_80k"][-1]] + data["f1_100k"]
    ax.plot(
        [p["step"] / 1000.0 for p in f1_ext],
        [p["val_psnr"] for p in f1_ext],
        color=style.METHOD_COLORS["F1"],
        ls="--",
        marker="o",
        markersize=2.3,
        markerfacecolor="white",
        lw=0.95,
        label="F1 (80k$\\to$100k)",
        zorder=2,
    )

    ax.axvline(50, color=style.MUTED, lw=0.6, ls=":", zorder=1)
    ax.axvline(80, color=style.METHOD_COLORS["F1"], lw=0.6, ls=":", alpha=0.75, zorder=1)
    ax.text(48.8, 15.65, "50k\n(UNet/F0 flat)", fontsize=6.2, color=style.MUTED, ha="right", va="bottom")
    ax.text(81.5, 19.85, "80k\n(F1 peak:\n21.09 dB)", fontsize=6.2, color=style.METHOD_COLORS["F1"], ha="left", va="top")

    ax.set_xlabel("Training updates ($\\times 10^3$)")
    ax.set_ylabel("Monitoring val PSNR (dB) $\\uparrow$")
    ax.set_xlim(3, 103)
    ax.set_ylim(15.2, 21.55)
    ax.set_xticks([10, 20, 30, 40, 50, 60, 70, 80, 90, 100])
    ax.legend(
        loc="lower right",
        bbox_to_anchor=(1.0, 0.02),
        ncol=1,
        fontsize=6.2,
        handlelength=1.6,
        borderpad=0.2,
        labelspacing=0.28,
    )
    fig.savefig(FIG / "convergence.pdf")
    plt.close(fig)


# --------------------------------------------------------------------------------------------- Table II
# (key, format, scale, higher is better, show s.d.)
COLS = [
    ("psnr", "%.2f", 1.0, True, True),
    ("ssim", "%.3f", 1.0, True, False),
    ("mae", "%.3f", 1.0, False, False),
    ("lpips", "%.3f", 1.0, False, True),
    ("dice", "%.3f", 1.0, True, True),
    ("hd95", "%.1f", 1.0, False, False),
    ("fp_volume", "%.2f", 1e-3, False, False),
    ("fp_lesions", "%.2f", 1.0, False, False),
    ("miss_rate", "%.3f", 1.0, False, False),
    ("missed_lesions", "%.2f", 1.0, False, False),
]
PRIMARY = [
    ("unet_l1", "UNet-$\\ell_1$", "50k", "1"),
    ("pix2pix", "pix2pix~\\cite{isola2017pix2pix}", "50k", "1"),
    ("selfrdb", "SelfRDB~\\cite{arslan2025selfrdb}$^{\\ast}$", "50k", "20"),
    ("f0", "F0 (noise-start)", "50k", "50"),
    ("f1_80k", "F1 (bridge, ours)", "80k", "50"),
]


def ours_table(res):
    """Table II: reference points, converged primary comparison (including F0 and F1@80k), and equal-update F1@50k."""
    trunk = res["f1_80k"]
    idt, up = trunk["baseline"]["identity_t2"], trunk["baseline"]["upper_bound_real_flair"]
    ranked = {k: res[k]["metrics"]["model"] for k, _, _, _ in PRIMARY}
    order = {}
    for key, fmt, scale, higher, _ in COLS:
        vals = sorted({round(m[key]["mean"] * scale, 6) for m in ranked.values()}, reverse=higher)
        order[key] = vals[:2]

    def cells(m, rank):
        out = []
        for key, fmt, scale, higher, sd in COLS:
            if key not in m:
                out.append("--")
                continue
            v = m[key]["mean"] * scale
            txt = num(v, fmt)
            if sd:
                txt += "{\\scriptsize$\\,\\pm\\,$%s}" % (fmt % (m[key]["std"] * scale))
            if rank and np.isclose(v, order[key][0]):
                txt = "\\textbf{%s}" % txt
            elif rank and len(order[key]) > 1 and np.isclose(v, order[key][1]):
                txt = "\\underline{%s}" % txt
            out.append(txt)
        return out

    ncols = 3 + len(COLS)
    lines = [
        "\\resizebox{\\textwidth}{!}{%",
        "\\begin{tabular}{@{}lcc" + "c" * len(COLS) + "@{}}",
        "\\toprule",
        "& & & \\multicolumn{4}{c}{Image quality} & \\multicolumn{6}{c}{Lesion level ($\\Seval$)} \\\\",
        "\\cmidrule(lr){4-7}\\cmidrule(l){8-13}",
        "Method & Steps & NFE & PSNR\\,(dB)\\,$\\uparrow$ & SSIM\\,$\\uparrow$ & MAE\\,$\\downarrow$ & LPIPS\\,$\\downarrow$ & "
        "Dice\\,$\\uparrow$ & HD95\\,$\\downarrow$ & FP vol.\\,($10^3$)\\,$\\downarrow$ & Inv.\\,$\\downarrow$ & "
        "Miss\\,$\\downarrow$ & Missed\\,$\\downarrow$ \\\\",
        "\\midrule",
        "\\multicolumn{%d}{@{}l}{\\emph{Reference points}} \\\\" % ncols,
        "\\quad Identity (T2 as FLAIR) & -- & 0 & " + " & ".join(cells(idt, False)) + " \\\\",
        "\\quad Real FLAIR & -- & -- & " + " & ".join(cells(up, False)) + " \\\\",
        "\\midrule",
        "\\multicolumn{%d}{@{}l}{\\emph{Primary comparison at convergence (bold: best, underlined: second best)}} \\\\" % ncols,
    ]
    for key, name, steps, nfe in PRIMARY:
        lines.append("\\quad %s & %s & %s & " % (name, steps, nfe) + " & ".join(cells(ranked[key], True)) + " \\\\")
    lines += [
        "\\midrule",
        "\\multicolumn{%d}{@{}l}{\\emph{Equal-update control (under-converged bridge)}} \\\\" % ncols,
        "\\quad F1 (bridge, ours) & 50k & 50 & " + " & ".join(cells(res["f1_50k"]["metrics"]["model"], False)) + " \\\\",
        "\\bottomrule",
        "\\end{tabular}}",
    ]
    (TAB / "ours.tex").write_text("\n".join(lines) + "\n")
    (TAB / "identity_psnr_inline.tex").write_text("%.2f\\unskip" % idt["psnr"]["mean"])


# --------------------------------------------------------------------------------------------- Tables III and VI
PAIR = [
    ("psnr", "PSNR\\,(dB)", "%+.2f", 1.0),
    ("ssim", "SSIM", "%+.3f", 1.0),
    ("lpips", "LPIPS", "%+.3f", 1.0),
    ("dice", "Dice", "%+.3f", 1.0),
    ("fp_volume", "FP vol.\\,($10^3$)", "%+.2f", 1e-3),
    ("miss_rate", "Miss rate", "%+.3f", 1.0),
]
PAIR_KEYS = [m for m, _, _, _ in PAIR]


def diff_cell(x, sign, fmt, scale):
    mark = "$^{\\dagger}$" if (x.get("p") is not None and x["p"] < 0.05) else ""
    if x.get("ci95") is None:
        return "%s%s" % (signed(fmt, sign * x["diff"] * scale), mark)
    lo, hi = sorted(sign * v * scale for v in x["ci95"])
    return "\\makecell{%s%s\\\\[-1pt]{\\scriptsize[%s, %s]}}" % (
        signed(fmt, sign * x["diff"] * scale),
        mark,
        signed(fmt, lo),
        signed(fmt, hi),
    )


def paired_table(res):
    """Table III: each converged competitor minus F1@80k (paired over 30 subjects, canonical compare_metric)."""
    competitors = [
        ("unet_l1", "UNet-$\\ell_1$ (50k)"),
        ("f0", "F0 (50k)"),
        ("pix2pix", "pix2pix (50k)"),
        ("selfrdb", "SelfRDB (50k)"),
    ]
    stats = {k: pair_stats(res[k], res["f1_80k"], PAIR_KEYS, seed=0) for k, _ in competitors}
    lines = [
        "\\begin{tabular}{@{}l" + "c" * len(competitors) + "@{}}",
        "\\toprule",
        "$\\Delta$ (col.\\ $-$ F1@80k) & " + " & ".join(lbl for _, lbl in competitors) + " \\\\",
        "\\midrule",
    ]
    for m, lbl, fmt, scale in PAIR:
        cells = [diff_cell(stats[k][m], 1, fmt, scale) for k, _ in competitors]
        lines.append(lbl + " & " + " & ".join(cells) + " \\\\")
    lines += ["\\bottomrule", "\\end{tabular}"]
    (TAB / "paired.tex").write_text("\n".join(lines) + "\n")


def ablation_table(res):
    """Table VI: convergence-budget ablations (vs F1@80k) and design ablations at equal budget (vs F1@50k)."""
    absfmt = {"psnr": "%.2f", "ssim": "%.3f", "lpips": "%.3f", "dice": "%.3f", "fp_volume": "%.2f", "miss_rate": "%.3f"}
    ref80 = res["f1_80k"]["metrics"]["model"]
    ref50 = res["f1_50k"]["metrics"]["model"]

    s_50_vs_80 = pair_stats(res["f1_50k"], res["f1_80k"], PAIR_KEYS, seed=0)
    s_100_vs_80 = pair_stats(res["f1_100k"], res["f1_80k"], PAIR_KEYS, seed=0, fallback_comp="f1_100k_vs_80k")
    s_f0_vs_50 = pair_stats(res["f0"], res["f1_50k"], PAIR_KEYS, seed=0)
    s_sig0_vs_50 = pair_stats(res["f1_sig0"], res["f1_50k"], PAIR_KEYS, seed=0, fallback_comp="f1_sig0_vs_f1_sde")
    s_repa_vs_50 = pair_stats(res["repa_v1"], res["f1_50k"], PAIR_KEYS, seed=0, fallback_comp="repa_vs_f1_50k")

    ncols = 3 + len(PAIR)
    lines = [
        "\\begin{tabular}{@{}llc" + "c" * len(PAIR) + "@{}}",
        "\\toprule",
        "ID & Variant & Ref. & " + " & ".join(lbl for _, lbl, _, _ in PAIR) + " \\\\",
        "\\midrule",
        "\\multicolumn{%d}{@{}l}{\\emph{Block A: Training convergence budget (deltas relative to converged F1@80k)}} \\\\" % ncols,
        "Ref. & F1@80k (converged trunk) & abs. & "
        + " & ".join(num(ref80[m]["mean"] * sc, absfmt[m]) for m, _, _, sc in PAIR)
        + " \\\\",
        "(a) & Under-converged budget (50k) & 80k & "
        + " & ".join(diff_cell(s_50_vs_80[m], 1, fmt, sc) for m, _, fmt, sc in PAIR)
        + " \\\\",
        "(b) & Extended budget (100k) & 80k & "
        + " & ".join(diff_cell(s_100_vs_80[m], 1, fmt, sc) for m, _, fmt, sc in PAIR)
        + " \\\\",
        "\\midrule",
        "\\multicolumn{%d}{@{}l}{\\emph{Block B: Design ablations at equal 50k updates (deltas relative to F1@50k)}} \\\\" % ncols,
        "Ref. & F1@50k (equal-update control) & abs. & "
        + " & ".join(num(ref50[m]["mean"] * sc, absfmt[m]) for m, _, _, sc in PAIR)
        + " \\\\",
        "(c) & Start point: T2 $\\to$ noise (F0, H1) & 50k & "
        + " & ".join(diff_cell(s_f0_vs_50[m], 1, fmt, sc) for m, _, fmt, sc in PAIR)
        + " \\\\",
        "(d) & Sampler: $\\sigma{=}0.5\\to 0$ ODE (no retrain) & 50k & "
        + " & ".join(diff_cell(s_sig0_vs_50[m], 1, fmt, sc) for m, _, fmt, sc in PAIR)
        + " \\\\",
        "(e) & $+$ $\\Strain$ alignment v1$^{\\ast}$ (H2) & 50k & "
        + " & ".join(diff_cell(s_repa_vs_50[m], 1, fmt, sc) for m, _, fmt, sc in PAIR)
        + " \\\\",
        "\\bottomrule",
        "\\end{tabular}",
    ]
    (TAB / "ablation.tex").write_text("\n".join(lines) + "\n")


# --------------------------------------------------------------------------------------------- Tables: evaluator validity
def known_answer_table(res):
    """Known-answer test of S_eval and S_eval-robust on perturbed real FLAIR (paired over 30 subjects)."""
    v = res["robust"]["robustness_validation"]
    lim = v["B_limits"]
    flag = lambda x, limit, fmt: ("\\textbf{%s}" if abs(x) >= limit else "%s") % signed(fmt, x)
    rows = [
        ("Blur, $\\sigma_{\\mathrm{blur}}{=}1$", "r_blur1"),
        ("Blur, $\\sigma_{\\mathrm{blur}}{=}2$", "r_blur2"),
        ("Noise, s.d.\\ 0.05", "r_noise005"),
        ("Noise, s.d.\\ 0.10", "r_noise010"),
    ]
    lines = [
        "\\begin{tabular}{@{}llcc@{}}",
        "\\toprule",
        "Change to real FLAIR & Quantity (expected) & $\\Seval$ & $\\Seval^{\\mathrm{rob}}$ \\\\",
        "\\midrule",
    ]
    for label, key in rows:
        bb = v["B"][key]
        lines.append(
            "%s & $\\Delta$ miss rate ($\\approx0$) & %s & %s \\\\"
            % (label, flag(bb["old_miss_rate"], lim["miss_rate"], "%+.3f"), flag(bb["miss_rate"], lim["miss_rate"], "%+.3f"))
        )
        lines.append(
            " & $\\Delta$ invented ($\\approx0$) & %s & %s \\\\"
            % (flag(bb["old_fp_lesions"], lim["fp_lesions"], "%+.2f"), flag(bb["fp_lesions"], lim["fp_lesions"], "%+.2f"))
        )
        lines.append("\\addlinespace[1pt]")
    e, i = v["C"]["r_erase"], v["C"]["r_insert_ball"]
    ci = lambda x: "\\makecell{%s\\\\[-1pt]{\\scriptsize[%s, %s]}}" % (
        (signed("%+.2f", x["diff"]),) + tuple(signed("%+.2f", c) for c in x["ci95"])
    )
    lines += [
        "\\midrule",
        "Erase one lesion & $\\Delta$ missed ($>0$) & %s & %s \\\\" % (signed("%+.2f", e["old_diff"]), ci(e)),
        "Insert one lesion & $\\Delta$ invented ($>0$) & %s & %s \\\\" % (signed("%+.2f", i["old_diff"]), ci(i)),
        "\\bottomrule",
        "\\end{tabular}",
    ]
    (TAB / "known_answer.tex").write_text("\n".join(lines) + "\n")


def evaluator_table(res):
    """Key paired comparisons under S_eval and S_eval-robust (A minus B, mean and 95% CI over 30 subjects)."""
    comps = res["sensitivity"]["evaluator_sensitivity"]["comparisons"]
    order = [
        ("unet_vs_f1_50k", "UNet-$\\ell_1$ $-$ F1@50k"),
        ("unet_vs_f0", "UNet-$\\ell_1$ $-$ F0"),
        ("f1_50k_vs_f0", "F1@50k $-$ F0"),
        ("f1_50k_vs_pix2pix", "F1@50k $-$ pix2pix"),
        ("f1_50k_vs_selfrdb", "F1@50k $-$ SelfRDB"),
    ]
    metrics = [
        ("dice", "Dice", "%+.3f", 1.0),
        ("miss_rate", "Miss rate", "%+.3f", 1.0),
        ("fp_volume", "FP vol.\\,($10^3$)", "%+.2f", 1e-3),
    ]

    def cell(x, fmt, scale):
        lo, hi = (c * scale for c in x["ci95"])
        mark = "$^{\\ast}$" if x["significant"] else ""
        return "\\makecell{%s%s\\\\[-1pt]{\\scriptsize[%s, %s]}}" % (
            signed(fmt, x["diff"] * scale),
            mark,
            signed(fmt, lo),
            signed(fmt, hi),
        )

    lines = [
        "\\begin{tabular}{@{}l" + "cc" * len(metrics) + "@{}}",
        "\\toprule",
        "& " + " & ".join("\\multicolumn{2}{c}{%s}" % lbl for _, lbl, _, _ in metrics) + " \\\\",
        "".join("\\cmidrule(%s){%d-%d}" % ("lr" if k < len(metrics) - 1 else "l", 2 + 2 * k, 3 + 2 * k) for k in range(len(metrics))),
        "Comparison & " + " & ".join("$\\Seval$ & $\\Seval^{\\mathrm{rob}}$" for _ in metrics) + " \\\\",
        "\\midrule",
    ]
    for key, label in order:
        c = comps[key]
        lines.append(label + " & " + " & ".join(cell(c[m][ev], f, sc) for m, _, f, sc in metrics for ev in ("old", "new")) + " \\\\")
    lines += ["\\bottomrule", "\\end{tabular}"]
    (TAB / "evaluator.tex").write_text("\n".join(lines) + "\n")


# --------------------------------------------------------------------------------------------- Fig.: per-subject lesion metrics
def persubject_figure(res):
    """Per-subject Dice and false-positive volume for converged primary models, with the two reference points."""
    trunk = res["f1_80k"]["per_subject"]
    rows = [
        ("Identity", trunk["identity"]),
        ("UNet-$\\ell_1$", res["unet_l1"]["per_subject"]["model"]),
        ("pix2pix", res["pix2pix"]["per_subject"]["model"]),
        ("SelfRDB", res["selfrdb"]["per_subject"]["model"]),
        ("F0", res["f0"]["per_subject"]["model"]),
        ("F1 (80k)", trunk["model"]),
        ("Real FLAIR", trunk["real_flair"]),
    ]
    color = {"UNet-$\\ell_1$": style.METHOD_COLORS["UNet-L1"], "F1 (80k)": style.METHOD_COLORS["F1"]}
    fig, axes = plt.subplots(1, 2, figsize=(style.COL_W, 1.95), sharey=True, gridspec_kw={"wspace": 0.18})
    rng = np.random.default_rng(0)
    for ax, key, xlabel in [
        (axes[0], "dice", "Lesion Dice $\\uparrow$"),
        (axes[1], "fp_volume", "False-positive volume (voxels) $\\downarrow$"),
    ]:
        ref = np.mean([r[key] for r in trunk["real_flair"]])
        ax.axvline(ref, color=style.MUTED, lw=0.6, ls=(0, (3, 2)), zorder=0)
        for y, (name, rs) in enumerate(rows):
            v = np.array([r[key] for r in rs], dtype=float)
            if key == "fp_volume":
                v = np.maximum(v, 1.0)
            c = color.get(name, style.METHOD_COLORS.get(name, style.INK))
            ax.scatter(v, y + rng.uniform(-0.18, 0.18, v.size), s=5, color=c, alpha=0.75, linewidths=0, zorder=2)
            m = np.mean(v)
            ax.plot([m, m], [y - 0.32, y + 0.32], color=style.INK, lw=1.2, zorder=3, solid_capstyle="butt")
        ax.set_xlabel(xlabel)
        ax.spines["left"].set_visible(False)
        ax.tick_params(axis="y", length=0)
    axes[1].set_xscale("log")
    axes[1].set_xlim(0.7, 1e5)
    axes[0].set_xlim(0, 1)
    axes[0].set_xticks([0, 0.25, 0.5, 0.75, 1.0], ["0", "0.25", "0.5", "0.75", "1"])
    axes[1].set_xticks([1, 1e2, 1e4])
    axes[0].set_yticks(range(len(rows)), [n for n, _ in rows])
    axes[0].invert_yaxis()
    fig.savefig(FIG / "persubject_lesion.pdf")
    plt.close(fig)


# --------------------------------------------------------------------------------------------- Table I and literature figure
def literature(lit):
    """Table I and Fig. (literature_protocols.pdf) from data/literature.json; prose stays in main.tex."""
    protos = {p["paper"]: p for p in lit["protocols"]}
    lines = [
        "\\begin{table*}[t]",
        "\\centering",
        "\\caption{Reported BraTS T2$\\to$FLAIR results. Values are copied from each paper's table; protocols differ, so "
        "rows from different papers are \\emph{not} comparable. SSIM in \\%%. %s}" % lit.get("caption_note", ""),
        "\\label{tab:lit}",
        "\\footnotesize",
        "\\setlength{\\tabcolsep}{4pt}",
        "\\resizebox{\\textwidth}{!}{%",
        "\\begin{tabular}{@{}llccll@{}}",
        "\\toprule",
        "Source & Method & PSNR (dB) & SSIM (\\%) & Source table & Protocol of the source \\\\",
        "\\midrule",
    ]
    for paper in lit["order"]:
        rows = [r for r in lit["rows"] if r["paper"] == paper]
        for i, r in enumerate(rows):
            proto = protos[paper]["short"] if i == 0 else ""
            cite = "%s~\\cite{%s}" % (protos[paper]["name"], protos[paper]["cite"]) if i == 0 else ""
            lines.append("%s & %s & %s & %s & %s & %s \\\\" % (cite, r["method"], r["psnr"], r["ssim"], r["table"] if i == 0 else "", proto))
        lines.append("\\addlinespace")
    lines[-1] = "\\bottomrule"
    lines += ["\\end{tabular}}", "\\end{table*}", ""]
    lines += [
        "\\begin{figure}[t]",
        "\\centering",
        "\\includegraphics[width=\\columnwidth]{figures/literature_protocols.pdf}",
        "\\caption{%s}" % lit["figure_caption"],
        "\\label{fig:lit}",
        "\\end{figure}",
        "",
    ]
    (TAB / "literature.tex").write_text("\n".join(lines))

    fams = {}
    for r in lit["rows"]:
        fams.setdefault(r["family"], []).append(r)
    fams = {k: v for k, v in fams.items() if len({r["paper"] for r in v}) >= 2}
    order = sorted(fams, key=lambda k: np.ptp([r["psnr_value"] for r in fams[k]]))
    markers = dict(zip(lit["order"], ["o", "s", "^", "D", "v", "P"]))
    fig, ax = plt.subplots(figsize=(style.COL_W, 1.85))
    for y, fam in enumerate(order):
        vals = [r["psnr_value"] for r in fams[fam]]
        ax.hlines(y, min(vals), max(vals), color=style.GRID, lw=2.2, zorder=1, capstyle="round")
        for r in fams[fam]:
            dup = "ddagger" in r["method"]
            ax.scatter(
                r["psnr_value"],
                y,
                marker=markers[r["paper"]],
                s=16,
                zorder=3,
                linewidths=0.7,
                facecolor="white" if dup else style.INK,
                edgecolor=style.INK,
            )
        ax.annotate(
            "%.1f dB" % np.ptp(vals),
            (max(vals), y),
            textcoords="offset points",
            xytext=(6, -2.5),
            fontsize=6.5,
            color=style.MUTED,
        )
    ax.set_xlim(right=max(r["psnr_value"] for r in lit["rows"]) + 2.0)
    ax.set_yticks(range(len(order)), order)
    ax.tick_params(axis="y", length=0)
    ax.spines["left"].set_visible(False)
    ax.set_xlabel("Reported PSNR on BraTS T2$\\rightarrow$FLAIR (dB)")
    handles = [
        ax.scatter([], [], marker=markers[p], s=16, facecolor=style.INK, edgecolor=style.INK, linewidths=0.7, label=p)
        for p in lit["order"]
        if any(r["paper"] == p and r["family"] in fams for r in lit["rows"])
    ]
    handles.append(
        ax.scatter([], [], marker="o", s=16, facecolor="white", edgecolor=style.INK, linewidths=0.7, label="WRB row matching SelfRDB")
    )
    ax.legend(handles=handles, ncol=4, loc="upper center", bbox_to_anchor=(0.45, -0.3), handletextpad=0.15, columnspacing=0.9, fontsize=6.5)
    fig.savefig(FIG / "literature_protocols.pdf")
    plt.close(fig)


def main():
    TAB.mkdir(exist_ok=True)
    res = load_results()
    convergence_figure()
    ours_table(res)
    paired_table(res)
    ablation_table(res)
    known_answer_table(res)
    evaluator_table(res)
    persubject_figure(res)
    literature(json.loads((DATA / "literature.json").read_text()))
    print("wrote", sorted(p.name for p in FIG.glob("*.pdf")), sorted(p.name for p in TAB.glob("*.tex")))


if __name__ == "__main__":
    main()
