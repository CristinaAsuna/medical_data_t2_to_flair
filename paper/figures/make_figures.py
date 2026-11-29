"""Figures and generated tables for paper/main.tex. Inputs are result.json files of the experiments and small JSON files in paper/data/.

    python paper/figures/make_figures.py

Writes paper/figures/*.pdf and paper/tables/*.tex. Numbers come from:
  experiments/<id>/result.json  model, identity and real-FLAIR metrics and paired comparisons on main_val (final S_eval)
  data/f1_step50k_main_val.json F1@50k evaluation (trunk step50k.pt; copy of cluster scratch/eval/f1_step50k_result.json)
  data/literature.json         published T2->FLAIR results with their protocols (verified against the sources listed)
"""
import json
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
import numpy as np  # noqa: E402

PAPER = Path(__file__).resolve().parents[1]
ROOT = PAPER.parent
EXPS = {"f1_80k": "2026-11-24-trunk-bridge-fm", "unet_l1": "2026-11-26-baseline-unet-l1", "pix2pix": "2026-11-26-baseline-pix2pix",
        "selfrdb": "2026-11-27-baseline-selfrdb", "f0": "2026-11-28-f0-noise-start",
        "f1_sig0": "2026-11-28-f1-sigma0-ode", "repa_v1": "2026-11-28-h2-strain-repa"}
FIG, TAB, DATA = PAPER / "figures", PAPER / "tables", PAPER / "data"
plt.rcParams.update({"font.size": 8, "axes.spines.top": False, "axes.spines.right": False,
                     "pdf.fonttype": 42, "savefig.bbox": "tight"})
INK, ACCENT, MUTED = "#1f2937", "#2563eb", "#9ca3af"


def ms(stat, digits, scale=1.0):
    return "%.*f$\\pm$%.*f" % (digits, stat["mean"] * scale, digits, stat["std"] * scale)


def load_results():
    """Model metrics on main_val from each experiment's result.json (F1@50k from the trunk's step50k evaluation)."""
    res = {key: json.loads((ROOT / "experiments" / exp / "result.json").read_text()) for key, exp in EXPS.items()}
    res["f1_50k"] = json.loads((DATA / "f1_step50k_main_val.json").read_text())
    for key, d in res.items():
        assert d["eval_set"] == "main_val" and d["checkpoints"]["s_eval"] == "last", key
    return res


IMG = [("psnr", 2, 1.0), ("ssim", 3, 1.0), ("mae", 3, 1.0), ("lpips", 3, 1.0)]


def lesion_cells(m):
    return ["%s" % ms(m["dice"], 3), "%.1f" % m["hd95"]["mean"], "%.2f" % (m["fp_volume"]["mean"] / 1e3),
            "%.2f" % m["fp_lesions"]["mean"], "%.3f" % m["miss_rate"]["mean"], "%.2f" % m["missed_lesions"]["mean"],
            "%.2f" % m["small_lesion_recall"]["pooled"], "%.3f" % m["empty_slice_false_alarm"]["pooled"]]


def ours_table(res):
    trunk = res["f1_80k"]
    idt, up = trunk["baseline"]["identity_t2"], trunk["baseline"]["upper_bound_real_flair"]
    head = ("\\resizebox{\\textwidth}{!}{%\n\\begin{tabular}{lccccc|cccccccc}\n\\toprule\n"
            "& & \\multicolumn{4}{c|}{Image quality (brain mask; LPIPS full slice)} & \\multicolumn{8}{c}{Lesion level ($S_{\\mathrm{eval}}$)} \\\\\n"
            "Method & NFE & PSNR$\\uparrow$ & SSIM$\\uparrow$ & MAE$\\downarrow$ & LPIPS$\\downarrow$ & Dice$\\uparrow$ & HD95$\\downarrow$ & "
            "FP vol.\\ ($10^3$)$\\downarrow$ & Inv.$\\downarrow$ & Miss$\\downarrow$ & Missed$\\downarrow$ & SLR$\\uparrow$ & EFA$\\downarrow$ \\\\\n\\midrule\n")
    rows = ["Identity (T2) & 0 & " + " & ".join(ms(idt[k], d) for k, d, _ in IMG) + " & " + " & ".join(lesion_cells(idt)) + " \\\\",
            "Real FLAIR (reference) & -- & -- & -- & -- & -- & " + " & ".join(lesion_cells(up)) + " \\\\", "\\midrule"]
    names = [("unet_l1", "UNet-$\\ell_1$", "1"), ("pix2pix", "pix2pix", "1"), ("selfrdb", "SelfRDB (retrained)", "20"),
             ("f0", "F0 (noise start)", "50"), ("f1_50k", "F1 (T2 start)", "50"),
             ("f1_sig0", "F1, $\\sigma{=}0$ sampling", "50"), ("repa_v1", "F1 + alignment v1$^{*}$", "50"),
             ("f1_80k", "F1, 80k steps (trunk)", "50")]
    for key, name, nfe in names:
        m = res[key]["metrics"]["model"]
        if key == "f1_80k":
            rows.append("\\midrule")
        rows.append("%s & %s & " % (name, nfe) + " & ".join(ms(m[k], d) for k, d, _ in IMG) + " & " + " & ".join(lesion_cells(m)) + " \\\\")
    for name in ["F1 + centred alignment (H2)", "F1 + lesion weight"]:
        rows.append(name + " & 50 & " + " & ".join(["\\pend"] * 12) + " \\\\")
    foot = ("\\bottomrule\n\\end{tabular}\n}\n\n\\vspace{2pt}\n{\\footnotesize All generators 50k updates and evaluated at their last step, "
            "except the trunk row (80k). NFE: network evaluations per slice at inference. HD95 in voxels; FP vol.: voxels of $P$ farther "
            "than 5 voxels from the tumor; Inv.: invented lesions per subject; Miss: miss rate; Missed: missed GT lesions per subject; "
            "SLR: small-lesion recall (%d GT lesions $<$1000 voxels, pooled); EFA: false-alarm rate on %d tumor-free slices (pooled). "
            "Lesion columns other than Dice: mean over subjects (s.d.\\ in the result files). "
            "$\\sigma{=}0$: the F1@50k weights sampled with the deterministic bridge ODE. "
            "$^{*}$Defective implementation (near-constant teacher features), reported for completeness.}\n") % (
        idt["small_lesion_recall"]["n_lesions"], idt["empty_slice_false_alarm"]["n_slices"])
    (TAB / "ours.tex").write_text(head + "\n".join(rows) + "\n" + foot)
    (TAB / "identity_psnr_inline.tex").write_text("%.1f\\unskip" % idt["psnr"]["mean"])


# Paired comparisons, oriented as F1@50k minus the other method. (experiment, comparison name, sign)
PAIRS = [("f0", "f1_50k_vs_f0", 1, "F0 (noise start)"), ("unet_l1", "f1_50k_vs_unet_l1", 1, "UNet-$\\ell_1$"),
         ("pix2pix", "pix2pix_vs_f1_50k", -1, "pix2pix"), ("selfrdb", "selfrdb_vs_f1_50k", -1, "SelfRDB"),
         ("f1_sig0", "f1_sig0_vs_f1_sde", -1, "F1, $\\sigma{=}0$ sampling"), ("repa_v1", "repa_vs_f1_50k", -1, "F1 + alignment v1")]
PAIR_METRICS = [("psnr", "PSNR (dB)", "%+.2f", 1.0), ("lpips", "LPIPS", "%+.4f", 1.0), ("dice", "Dice", "%+.3f", 1.0),
                ("fp_volume", "FP vol.\\ ($10^3$)", "%+.2f", 1e-3), ("fp_lesions", "Inv.", "%+.2f", 1.0),
                ("miss_rate", "Miss", "%+.3f", 1.0)]


def paired(res):
    out = []
    for key, name, sign, label in PAIRS:
        c = res[key]["comparisons"][name]
        rows = {}
        for m, _, _, scale in PAIR_METRICS:
            x = c["metrics"][m]
            lo, hi = sorted(sign * v * scale for v in x["ci95"])
            rows[m] = dict(diff=sign * x["diff"] * scale, lo=lo, hi=hi, p=x["p"])
        out.append((label, c, rows))
    return out


def fmt_p(p):
    if p < 1e-3:
        e = int(np.floor(np.log10(p)))
        return "$%.0f{\\times}10^{%d}$" % (p / 10 ** e, e)
    return "%.3f" % p


def signed(fmt, v):
    return (fmt % v).replace("-", "$-$").replace("+", "$+$")


def paired_table(res):
    lines = ["\\begin{tabular}{l" + "c" * len(PAIR_METRICS) + "}", "\\toprule",
             "F1@50k $-$ & " + " & ".join(lbl for _, lbl, _, _ in PAIR_METRICS) + " \\\\", "\\midrule"]
    for label, c, rows in paired(res):
        diffs = [signed(fmt, rows[m]["diff"]) for m, _, fmt, _ in PAIR_METRICS]
        cis = ["{\\scriptsize[%s, %s]}" % (signed(fmt, rows[m]["lo"]), signed(fmt, rows[m]["hi"])) for m, _, fmt, _ in PAIR_METRICS]
        ps = ["{\\scriptsize $p$=%s}" % fmt_p(rows[m]["p"]) for m, _, _, _ in PAIR_METRICS]
        lines += ["%s & %s \\\\" % (label, " & ".join(diffs)), " & %s \\\\" % " & ".join(cis), " & %s \\\\" % " & ".join(ps)]
        lines.append("\\midrule")
    lines[-1] = "\\bottomrule"
    lines.append("\\end{tabular}")
    (TAB / "paired.tex").write_text("\n".join(lines) + "\n")


def paired_figure(res):
    data = paired(res)
    sel = [m for m in PAIR_METRICS if m[0] in ("psnr", "lpips", "dice", "fp_volume")]
    fig, axes = plt.subplots(1, len(sel), figsize=(7.0, 2.1), sharey=True)
    for ax, (m, lbl, _, _) in zip(axes, sel):
        for y, (label, _, rows) in enumerate(data):
            r = rows[m]
            col = ACCENT if label.startswith("F0") else ("#ea580c" if "alignment" in label else INK)
            ax.hlines(y, r["lo"], r["hi"], color=col, lw=1.2)
            ax.scatter(r["diff"], y, color=col, s=14, zorder=3)
        ax.axvline(0, color=MUTED, lw=0.8, ls="--")
        if m == "psnr":
            ax.axvline(-0.5, color="#dc2626", lw=0.8, ls=":")
        ax.set_title(lbl.replace("\\ ", " ").replace("$10^3$", "10$^3$"), fontsize=8)
        ax.set_yticks(range(len(data)), [d[0].replace("$\\ell_1$", "L1").replace("$\\sigma{=}0$", "$\\sigma$=0") for d in data])
        ax.invert_yaxis() if ax is axes[0] else None
    axes[0].set_xlabel("F1@50k $-$ method", fontsize=7)
    fig.tight_layout()
    fig.savefig(FIG / "paired_f1_50k.pdf")
    plt.close(fig)


def identity_figure(res):
    ps = res["f1_80k"]["per_subject"]
    ident, real = ps["identity"], ps["real_flair"]
    fig, axes = plt.subplots(1, 3, figsize=(7.0, 2.1), gridspec_kw={"width_ratios": [1, 1, 1.4]})
    rng = np.random.default_rng(0)
    for ax, key, label in [(axes[0], "psnr", "PSNR (dB)"), (axes[1], "ssim", "SSIM")]:
        v = np.array([s[key] for s in ident])
        ax.boxplot(v, widths=0.5, showfliers=False, medianprops={"color": INK}, boxprops={"color": MUTED},
                   whiskerprops={"color": MUTED}, capprops={"color": MUTED})
        ax.scatter(1 + rng.uniform(-0.12, 0.12, v.size), v, s=8, color=ACCENT, alpha=0.8, zorder=3)
        ax.set_xticks([1], ["identity (T2)"])
        ax.set_ylabel(label)
        ax.set_title("%s: %.2f $\\pm$ %.2f" % (label.split()[0], v.mean(), v.std(ddof=1)), fontsize=8)
    by = {s["subject"]: s for s in real}
    pairs = np.array([(s["dice"], by[s["subject"]]["dice"]) for s in ident if s["subject"] in by])
    ax = axes[2]
    for a, b in pairs:
        ax.plot([0, 1], [a, b], color=MUTED, lw=0.6, zorder=1)
    ax.scatter(np.zeros(len(pairs)), pairs[:, 0], s=8, color=INK, zorder=3)
    ax.scatter(np.ones(len(pairs)), pairs[:, 1], s=8, color=ACCENT, zorder=3)
    ax.set_xticks([0, 1], ["identity (T2)", "real FLAIR"])
    ax.set_xlim(-0.4, 1.4)
    ax.set_ylim(0, 1)
    ax.set_ylabel("$S_{\\mathrm{eval}}$ Dice")
    ax.set_title("per-subject Dice, n=%d" % len(pairs), fontsize=8)
    fig.tight_layout()
    fig.savefig(FIG / "identity_baseline.pdf")
    plt.close(fig)


def literature(lit):
    """Table I and Fig. 2 from data/literature.json (see its 'rows' and 'protocols')."""
    protos = {p["paper"]: p for p in lit["protocols"]}
    lines = ["\\begin{table*}[t]", "\\centering",
             "\\caption{Reported BraTS T2$\\to$FLAIR results. Values are copied from each paper's table; protocols differ, so "
             "rows from different papers are \\emph{not} comparable. SSIM in \\%%. %s}" % lit.get("caption_note", ""),
             "\\label{tab:lit}", "\\footnotesize", "\\setlength{\\tabcolsep}{3pt}",
             "\\resizebox{\\textwidth}{!}{%", "\\begin{tabular}{llccl|l}", "\\toprule",
             "Source & Method & PSNR (dB) & SSIM (\\%) & Source table & Protocol of the source \\\\", "\\midrule"]
    for paper in lit["order"]:
        rows = [r for r in lit["rows"] if r["paper"] == paper]
        for i, r in enumerate(rows):
            proto = protos[paper]["short"] if i == 0 else ""
            cite = "%s~\\cite{%s}" % (protos[paper]["name"], protos[paper]["cite"]) if i == 0 else ""
            lines.append("%s & %s & %s & %s & %s & %s \\\\" % (cite, r["method"], r["psnr"], r["ssim"], r["table"] if i == 0 else "", proto))
        lines.append("\\midrule")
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
    colors = dict(zip(lit["order"], ["#2563eb", "#dc2626", "#16a34a", "#9333ea", "#ea580c", "#0891b2"]))
    fig, ax = plt.subplots(figsize=(3.4, 2.1))
    for y, fam in enumerate(order):
        vals = [r["psnr_value"] for r in fams[fam]]
        ax.hlines(y, min(vals), max(vals), color=MUTED, lw=1, zorder=1)
        for r in fams[fam]:
            dup = "ddagger" in r["method"]
            ax.scatter(r["psnr_value"], y, color=colors[r["paper"]], s=30 if dup else 18, zorder=5 if dup else 3,
                       marker="x" if dup else "o", linewidths=1.4)
        ax.annotate("%.1f dB" % np.ptp(vals), (max(vals), y), textcoords="offset points", xytext=(5, -3), fontsize=6.5, color=INK)
    ax.set_xlim(right=max(r["psnr_value"] for r in lit["rows"]) + 1.8)
    ax.set_yticks(range(len(order)), [f.replace("$^2$", "2") for f in order])
    ax.set_xlabel("reported PSNR on BraTS T2$\\to$FLAIR (dB)")
    for paper in lit["order"]:
        if any(r["paper"] == paper and r["family"] in fams for r in lit["rows"]):
            ax.scatter([], [], color=colors[paper], s=18, label=paper)
    ax.scatter([], [], color=MUTED, marker="x", s=18, label="digits match SelfRDB row")
    ax.legend(frameon=False, fontsize=6, loc="upper left", bbox_to_anchor=(1.02, 1.0))
    fig.savefig(FIG / "literature_protocols.pdf")
    plt.close(fig)


def main():
    TAB.mkdir(exist_ok=True)
    res = load_results()
    ours_table(res)
    paired_table(res)
    paired_figure(res)
    identity_figure(res)
    if (DATA / "literature.json").exists():
        literature(json.loads((DATA / "literature.json").read_text()))
    print("wrote", sorted(p.name for p in FIG.glob("*.pdf")), sorted(p.name for p in TAB.glob("*.tex")))


if __name__ == "__main__":
    main()
