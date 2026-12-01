"""Figures and generated tables for paper/main.tex (everything except the image figures of make_qualitative.py).

    python paper/figures/make_figures.py

Writes paper/figures/*.pdf and paper/tables/*.tex. Numbers come from:
  experiments/<id>/result.json  model, identity and real-FLAIR metrics and paired comparisons on main_val (final S_eval)
  data/f1_step50k_main_val.json F1@50k evaluation (trunk step50k.pt; copy of cluster scratch/eval/f1_step50k_result.json)
  data/literature.json          published T2->FLAIR results with their protocols (verified against the sources listed)
"""
import json
import sys
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parent))
import style  # noqa: E402

style.apply()
plt = style.plt

PAPER = Path(__file__).resolve().parents[1]
ROOT = PAPER.parent
FIG, TAB, DATA = PAPER / "figures", PAPER / "tables", PAPER / "data"
EXPS = {"f1_80k": "2026-11-24-trunk-bridge-fm", "unet_l1": "2026-11-26-baseline-unet-l1", "pix2pix": "2026-11-26-baseline-pix2pix",
        "selfrdb": "2026-11-27-baseline-selfrdb", "f0": "2026-11-28-f0-noise-start",
        "f1_sig0": "2026-11-28-f1-sigma0-ode", "repa_v1": "2026-11-28-h2-strain-repa"}
VALIDITY = {"robust": "2026-11-30-robust-evaluator", "sensitivity": "2026-11-30-evaluator-sensitivity",
            "sharpness": "2026-11-29-sharpness-matched", "f1_100k": "2026-11-30-f1-100k"}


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
    return (fmt % v).replace("-", "$-$").replace("+", "$+$")


# --------------------------------------------------------------------------------------------- Table II
# (key, format, scale, higher is better, show s.d.)
COLS = [("psnr", "%.2f", 1.0, True, True), ("ssim", "%.3f", 1.0, True, True), ("lpips", "%.3f", 1.0, False, True),
        ("dice", "%.3f", 1.0, True, True), ("hd95", "%.1f", 1.0, False, False), ("fp_volume", "%.2f", 1e-3, False, False),
        ("fp_lesions", "%.2f", 1.0, False, False), ("miss_rate", "%.3f", 1.0, False, False)]
RANKED = [("unet_l1", "UNet-$\\ell_1$", "1"), ("pix2pix", "pix2pix~\\cite{isola2017pix2pix}", "1"),
          ("selfrdb", "SelfRDB~\\cite{arslan2025selfrdb}", "20"), ("f1_50k", "F1 (ours)", "50")]


def ours_table(res):
    """Table II: reference points, the three baselines and F1, all at 50k updates; F1 at 80k below a rule."""
    trunk = res["f1_80k"]
    idt, up = trunk["baseline"]["identity_t2"], trunk["baseline"]["upper_bound_real_flair"]
    ranked = {k: res[k]["metrics"]["model"] for k, _, _ in RANKED}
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

    lines = ["\\begin{tabular}{@{}lc" + "c" * len(COLS) + "@{}}", "\\toprule",
             "& & \\multicolumn{3}{c}{Image quality} & \\multicolumn{5}{c}{Lesion level ($\\Seval$)} \\\\",
             "\\cmidrule(lr){3-5}\\cmidrule(l){6-10}",
             "Method & NFE & PSNR\\,(dB)\\,$\\uparrow$ & SSIM\\,$\\uparrow$ & LPIPS\\,$\\downarrow$ & Dice\\,$\\uparrow$ & "
             "HD95\\,$\\downarrow$ & FP vol.\\,($10^3$)\\,$\\downarrow$ & Inv.\\,$\\downarrow$ & Miss\\,$\\downarrow$ \\\\", "\\midrule",
             "\\multicolumn{%d}{@{}l}{\\emph{Reference points}} \\\\" % (2 + len(COLS)),
             "\\quad Identity (T2 as FLAIR) & 0 & " + " & ".join(cells(idt, False)) + " \\\\",
             "\\quad Real FLAIR & -- & " + " & ".join(cells(up, False)) + " \\\\",
             "\\multicolumn{%d}{@{}l}{\\emph{Generators, 50k updates}} \\\\" % (2 + len(COLS))]
    for key, name, nfe in RANKED:
        lines.append("\\quad %s & %s & " % (name, nfe) + " & ".join(cells(ranked[key], True)) + " \\\\")
    lines += ["\\midrule", "F1 (ours), 80k updates & 50 & " + " & ".join(cells(trunk["metrics"]["model"], False)) + " \\\\",
              "\\bottomrule", "\\end{tabular}"]
    (TAB / "ours.tex").write_text("\n".join(lines) + "\n")
    (TAB / "identity_psnr_inline.tex").write_text("%.1f\\unskip" % idt["psnr"]["mean"])


# --------------------------------------------------------------------------------------------- Tables III and IV
PAIR = [("psnr", "PSNR", "%+.2f", 1.0), ("lpips", "LPIPS", "%+.3f", 1.0), ("dice", "Dice", "%+.3f", 1.0),
        ("fp_volume", "FP vol.\\,($10^3$)", "%+.2f", 1e-3), ("fp_lesions", "Inv.", "%+.2f", 1.0), ("miss_rate", "Miss", "%+.3f", 1.0)]
# (experiment holding the comparison, comparison name, sign turning it into "row minus F1@50k", label)
BASELINE_PAIRS = [("unet_l1", "f1_50k_vs_unet_l1", -1, "UNet-$\\ell_1$"), ("pix2pix", "pix2pix_vs_f1_50k", 1, "pix2pix"),
                  ("selfrdb", "selfrdb_vs_f1_50k", 1, "SelfRDB")]
ABLATIONS = [("f0", "f1_50k_vs_f0", -1, "Start point: T2 $\\rightarrow$ noise (F0)", "H1"),
             ("f1_sig0", "f1_sig0_vs_f1_sde", 1, "Sampler: $\\sigma{=}0.5\\rightarrow0$, no retraining", "--"),
             ("repa_v1", "repa_vs_f1_50k", 1, "+ $\\Strain$ alignment, v1$^{*}$", "H2"),
             ("stopped", None, None, "+ $\\Strain$ alignment, centred", "H2"),
             (None, None, None, "+ lesion-weighted loss ($\\alpha{=}5$)", "H2")]


def diff_cell(c, metric, sign, fmt, scale):
    x = c["metrics"][metric]
    lo, hi = sorted(sign * v * scale for v in x["ci95"])
    mark = "$^{\\dagger}$" if x["p"] < 0.05 else ""
    return "\\makecell{%s%s\\\\[-1pt]{\\scriptsize[%s, %s]}}" % (
        signed(fmt, sign * x["diff"] * scale), mark, signed(fmt, lo), signed(fmt, hi))


def paired_table(res, metrics):
    """Table III: each baseline minus F1@50k (paired over subjects); metrics as rows so it fits one column."""
    lines = ["\\begin{tabular}{@{}l" + "c" * len(BASELINE_PAIRS) + "@{}}", "\\toprule",
             "$\\Delta$ to F1 & " + " & ".join(label for *_, label in BASELINE_PAIRS) + " \\\\", "\\midrule"]
    for m, lbl, f, scale in metrics:
        cells = [diff_cell(res[key]["comparisons"][name], m, sign, f, scale) for key, name, sign, _ in BASELINE_PAIRS]
        lines.append(lbl + " & " + " & ".join(cells) + " \\\\")
    lines += ["\\bottomrule", "\\end{tabular}"]
    (TAB / "paired.tex").write_text("\n".join(lines) + "\n")


def ablation_table(res):
    """Table IV: each variant minus F1@50k; the first row gives F1@50k's absolute values."""
    ref = res["f1_50k"]["metrics"]["model"]
    absfmt = {"psnr": "%.2f", "lpips": "%.3f", "dice": "%.3f", "fp_volume": "%.2f", "fp_lesions": "%.2f", "miss_rate": "%.3f"}
    lines = ["\\begin{tabular}{@{}llc" + "c" * len(PAIR) + "@{}}", "\\toprule",
             "Variant & Change to F1 & Test & " + " & ".join(lbl for _, lbl, _, _ in PAIR) + " \\\\", "\\midrule",
             "F1 & -- & -- & " + " & ".join(num(ref[m]["mean"] * s, absfmt[m]) for m, _, _, s in PAIR) + " \\\\", "\\midrule"]
    for i, (key, name, sign, label, test) in enumerate(ABLATIONS):
        variant = "(%s)" % "abcde"[i]
        if key in (None, "stopped"):
            filler = ("\\multicolumn{%d}{c}{\\textcolor{gray}{stopped at 38.6k of 50k updates; not evaluated}}" % len(PAIR)
                      if key == "stopped" else " & ".join(["\\pend"] * len(PAIR)))
            lines.append("%s & %s & %s & " % (variant, label, test) + filler + " \\\\")
            continue
        c = res[key]["comparisons"][name]
        lines.append("%s & %s & %s & " % (variant, label, test) + " & ".join(diff_cell(c, m, sign, f, s) for m, _, f, s in PAIR) + " \\\\")
    lines += ["\\bottomrule", "\\end{tabular}"]
    (TAB / "ablation.tex").write_text("\n".join(lines) + "\n")


# --------------------------------------------------------------------------------------------- Tables: evaluator validity
def known_answer_table(res):
    """Known-answer test of S_eval and S_eval-robust on perturbed real FLAIR (paired over 30 subjects)."""
    v = res["robust"]["robustness_validation"]
    lim = v["B_limits"]
    flag = lambda x, limit, fmt: ("\\textbf{%s}" if abs(x) >= limit else "%s") % signed(fmt, x)
    rows = [("Blur, $\\sigma{=}1$", "r_blur1"), ("Blur, $\\sigma{=}2$", "r_blur2"),
            ("Noise, s.d.\\ 0.05", "r_noise005"), ("Noise, s.d.\\ 0.10", "r_noise010")]
    lines = ["\\begin{tabular}{@{}llcc@{}}", "\\toprule",
             "Change to real FLAIR & Quantity (expected) & $\\Seval$ & $\\Seval^{\\mathrm{rob}}$ \\\\", "\\midrule"]
    for k, (label, key) in enumerate(rows):
        bb = v["B"][key]
        lines.append("%s & $\\Delta$ miss rate ($\\approx0$) & %s & %s \\\\" % (
            label, flag(bb["old_miss_rate"], lim["miss_rate"], "%+.3f"), flag(bb["miss_rate"], lim["miss_rate"], "%+.3f")))
        lines.append(" & $\\Delta$ invented ($\\approx0$) & %s & %s \\\\" % (
            flag(bb["old_fp_lesions"], lim["fp_lesions"], "%+.2f"), flag(bb["fp_lesions"], lim["fp_lesions"], "%+.2f")))
        lines.append("\\addlinespace[1pt]")
    e, i = v["C"]["r_erase"], v["C"]["r_insert_ball"]
    ci = lambda x: "\\makecell{%s\\\\[-1pt]{\\scriptsize[%s, %s]}}" % ((signed("%+.2f", x["diff"]),) + tuple(signed("%+.2f", c) for c in x["ci95"]))
    lines += ["\\midrule",
              "Erase one lesion & $\\Delta$ missed ($>0$) & %s & %s \\\\" % (signed("%+.2f", e["old_diff"]), ci(e)),
              "Insert one lesion & $\\Delta$ invented ($>0$) & %s & %s \\\\" % (signed("%+.2f", i["old_diff"]), ci(i)),
              "\\bottomrule", "\\end{tabular}"]
    (TAB / "known_answer.tex").write_text("\n".join(lines) + "\n")


def evaluator_table(res):
    """Key paired comparisons under S_eval and S_eval-robust (A minus B, mean and 95% CI over 30 subjects)."""
    comps = res["sensitivity"]["evaluator_sensitivity"]["comparisons"]
    order = [("unet_vs_f1_50k", "UNet-$\\ell_1$ $-$ F1"), ("unet_vs_f0", "UNet-$\\ell_1$ $-$ F0"), ("f1_50k_vs_f0", "F1 $-$ F0"),
             ("f1_50k_vs_pix2pix", "F1 $-$ pix2pix"), ("f1_50k_vs_selfrdb", "F1 $-$ SelfRDB")]
    metrics = [("dice", "Dice", "%+.3f", 1.0), ("miss_rate", "Miss rate", "%+.3f", 1.0), ("fp_volume", "FP vol.\\,($10^3$)", "%+.2f", 1e-3)]

    def cell(x, fmt, scale):
        lo, hi = (c * scale for c in x["ci95"])
        mark = "$^{\\ast}$" if x["significant"] else ""
        return "\\makecell{%s%s\\\\[-1pt]{\\scriptsize[%s, %s]}}" % (signed(fmt, x["diff"] * scale), mark, signed(fmt, lo), signed(fmt, hi))

    lines = ["\\begin{tabular}{@{}l" + "cc" * len(metrics) + "@{}}", "\\toprule",
             "& " + " & ".join("\\multicolumn{2}{c}{%s}" % lbl for _, lbl, _, _ in metrics) + " \\\\",
             "".join("\\cmidrule(%s){%d-%d}" % ("lr" if k < len(metrics) - 1 else "l", 2 + 2 * k, 3 + 2 * k) for k in range(len(metrics))),
             "Comparison & " + " & ".join("$\\Seval$ & $\\Seval^{\\mathrm{rob}}$" for _ in metrics) + " \\\\", "\\midrule"]
    for key, label in order:
        c = comps[key]
        lines.append(label + " & " + " & ".join(cell(c[m][ev], f, sc) for m, _, f, sc in metrics for ev in ("old", "new")) + " \\\\")
    lines += ["\\bottomrule", "\\end{tabular}"]
    (TAB / "evaluator.tex").write_text("\n".join(lines) + "\n")


# --------------------------------------------------------------------------------------------- Fig.: per-subject lesion metrics
def persubject_figure(res):
    """Per-subject Dice and false-positive volume for every method, with the two reference points."""
    trunk = res["f1_80k"]["per_subject"]
    rows = [("Identity", trunk["identity"]), ("UNet-$\\ell_1$", res["unet_l1"]["per_subject"]["model"]),
            ("pix2pix", res["pix2pix"]["per_subject"]["model"]), ("SelfRDB", res["selfrdb"]["per_subject"]["model"]),
            ("F0", res["f0"]["per_subject"]["model"]), ("F1", res["f1_50k"]["per_subject"]["model"]),
            ("Real FLAIR", trunk["real_flair"])]
    color = {"UNet-$\\ell_1$": style.METHOD_COLORS["UNet-L1"]}
    fig, axes = plt.subplots(1, 2, figsize=(style.COL_W, 1.95), sharey=True, gridspec_kw={"wspace": 0.18})
    rng = np.random.default_rng(0)
    for ax, key, xlabel in [(axes[0], "dice", "Lesion Dice $\\uparrow$"), (axes[1], "fp_volume", "False-positive volume (voxels) $\\downarrow$")]:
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
    """Table I and Fig. 2 from data/literature.json (see its 'rows' and 'protocols')."""
    protos = {p["paper"]: p for p in lit["protocols"]}
    lines = ["\\begin{table*}[t]", "\\centering",
             "\\caption{Reported BraTS T2$\\to$FLAIR results. Values are copied from each paper's table; protocols differ, so "
             "rows from different papers are \\emph{not} comparable. SSIM in \\%%. %s}" % lit.get("caption_note", ""),
             "\\label{tab:lit}", "\\footnotesize", "\\setlength{\\tabcolsep}{4pt}",
             "\\resizebox{\\textwidth}{!}{%", "\\begin{tabular}{@{}llccll@{}}", "\\toprule",
             "Source & Method & PSNR (dB) & SSIM (\\%) & Source table & Protocol of the source \\\\", "\\midrule"]
    for paper in lit["order"]:
        rows = [r for r in lit["rows"] if r["paper"] == paper]
        for i, r in enumerate(rows):
            proto = protos[paper]["short"] if i == 0 else ""
            cite = "%s~\\cite{%s}" % (protos[paper]["name"], protos[paper]["cite"]) if i == 0 else ""
            lines.append("%s & %s & %s & %s & %s & %s \\\\" % (cite, r["method"], r["psnr"], r["ssim"], r["table"] if i == 0 else "", proto))
        lines.append("\\addlinespace")
    lines[-1] = "\\bottomrule"
    lines += ["\\end{tabular}}", "\\end{table*}", ""]
    lines += ["\\begin{figure}[t]", "\\centering", "\\includegraphics[width=\\columnwidth]{figures/literature_protocols.pdf}",
              "\\caption{%s}" % lit["figure_caption"], "\\label{fig:lit}", "\\end{figure}", "", lit["paragraph"], ""]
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
            ax.scatter(r["psnr_value"], y, marker=markers[r["paper"]], s=16, zorder=3, linewidths=0.7,
                       facecolor="white" if dup else style.INK, edgecolor=style.INK)
        ax.annotate("%.1f dB" % np.ptp(vals), (max(vals), y), textcoords="offset points", xytext=(6, -2.5), fontsize=6.5,
                    color=style.MUTED)
    ax.set_xlim(right=max(r["psnr_value"] for r in lit["rows"]) + 2.0)
    ax.set_yticks(range(len(order)), order)
    ax.tick_params(axis="y", length=0)
    ax.spines["left"].set_visible(False)
    ax.set_xlabel("Reported PSNR on BraTS T2$\\rightarrow$FLAIR (dB)")
    handles = [ax.scatter([], [], marker=markers[p], s=16, facecolor=style.INK, edgecolor=style.INK, linewidths=0.7, label=p)
               for p in lit["order"] if any(r["paper"] == p and r["family"] in fams for r in lit["rows"])]
    handles.append(ax.scatter([], [], marker="o", s=16, facecolor="white", edgecolor=style.INK, linewidths=0.7,
                              label="WRB row matching SelfRDB"))
    ax.legend(handles=handles, ncol=4, loc="upper center", bbox_to_anchor=(0.45, -0.3), handletextpad=0.15,
              columnspacing=0.9, fontsize=6.5)
    fig.savefig(FIG / "literature_protocols.pdf")
    plt.close(fig)


def main():
    TAB.mkdir(exist_ok=True)
    res = load_results()
    ours_table(res)
    paired_table(res, PAIR)
    ablation_table(res)
    known_answer_table(res)
    evaluator_table(res)
    persubject_figure(res)
    literature(json.loads((DATA / "literature.json").read_text()))
    print("wrote", sorted(p.name for p in FIG.glob("*.pdf")), sorted(p.name for p in TAB.glob("*.tex")))


if __name__ == "__main__":
    main()
