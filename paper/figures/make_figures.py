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
LES = [("dice", "%.3f", 1.0, True), ("hd95", "%.1f", 1.0, False), ("fp_volume", "%.2f", 1e-3, False),
       ("fp_lesions", "%.2f", 1.0, False), ("miss_rate", "%.3f", 1.0, False), ("missed_lesions", "%.2f", 1.0, False),
       ("small_lesion_recall", "%.2f", 1.0, True), ("empty_slice_false_alarm", "%.3f", 1.0, False)]
HIGHER = {"psnr", "ssim", "dice", "small_lesion_recall"}
COMPARE = [("unet_l1", "UNet-$\\ell_1$", "1"), ("pix2pix", "pix2pix~\\cite{isola2017pix2pix}", "1"),
           ("selfrdb", "SelfRDB~\\cite{arslan2025selfrdb}", "20"), ("f1_50k", "F1 (ours), 50k", "50"),
           ("f1_80k", "F1 (ours), 80k (trunk)", "50")]


def value(m, key):
    v = m[key]
    return v["mean"] if "mean" in v else v["pooled"]


def cell(m, key, text, best):
    return "\\textbf{%s}" % text if best is not None and np.isclose(value(m, key), best) else text


def ours_table(res):
    """Table II: comparison with the reference points and the baselines (one message: who is best where)."""
    trunk = res["f1_80k"]
    idt, up = trunk["baseline"]["identity_t2"], trunk["baseline"]["upper_bound_real_flair"]
    trained = [res[k]["metrics"]["model"] for k, _, _ in COMPARE]
    best = {k: (max if k in HIGHER else min)(value(m, k) for m in trained) for k, *_ in IMG + LES}

    def img_cells(m, b):
        return [cell(m, k, ms(m[k], d), b and best[k]) for k, d, _ in IMG]

    def les_cells(m, b):
        out = []
        for k, fmt, scale, _ in LES:
            v = value(m, k)
            txt = ms(m[k], 3) if k == "dice" else fmt % (v * scale)
            out.append(cell(m, k, txt, b and best[k]))
        return out

    head = ("\\resizebox{\\textwidth}{!}{%\n\\begin{tabular}{lcccccccccccccc}\n\\toprule\n"
            "& & \\multicolumn{4}{c}{Image quality} & \\multicolumn{8}{c}{Lesion level ($S_{\\mathrm{eval}}$)} \\\\\n"
            "\\cmidrule(lr){3-6}\\cmidrule(lr){7-14}\n"
            "Method & NFE & PSNR (dB)$\\uparrow$ & SSIM$\\uparrow$ & MAE$\\downarrow$ & LPIPS$\\downarrow$ & Dice$\\uparrow$ & HD95$\\downarrow$ & "
            "FP vol.\\ ($10^3$)$\\downarrow$ & Inv.$\\downarrow$ & Miss$\\downarrow$ & Missed$\\downarrow$ & SLR$\\uparrow$ & EFA$\\downarrow$ \\\\\n\\midrule\n")
    rows = ["Identity (T2 as FLAIR) & 0 & " + " & ".join(img_cells(idt, False) + les_cells(idt, False)) + " \\\\",
            "Real FLAIR (evaluator reference) & -- & -- & -- & -- & -- & " + " & ".join(les_cells(up, False)) + " \\\\",
            "\\midrule"]
    for key, name, nfe in COMPARE:
        m = res[key]["metrics"]["model"]
        rows.append("%s & %s & " % (name, nfe) + " & ".join(img_cells(m, True) + les_cells(m, True)) + " \\\\")
    foot = ("\\bottomrule\n\\end{tabular}\n}\n\n\\vspace{2pt}\n{\\footnotesize Bold: best among the trained generators. "
            "NFE: network evaluations per slice. PSNR, SSIM, MAE in the brain mask; LPIPS on the full slice. HD95 in voxels; "
            "FP vol.: voxels of $P$ farther than 5 voxels from the tumor; Inv.: invented lesions per subject; Miss: miss rate; "
            "Missed: missed GT lesions per subject; SLR: small-lesion recall (%d GT lesions $<$1000 voxels, pooled); "
            "EFA: false-alarm rate on %d tumor-free slices (pooled). Lesion columns other than Dice: mean over subjects.}\n") % (
        idt["small_lesion_recall"]["n_lesions"], idt["empty_slice_false_alarm"]["n_slices"])
    (TAB / "ours.tex").write_text(head + "\n".join(rows) + "\n" + foot)
    (TAB / "identity_psnr_inline.tex").write_text("%.1f\\unskip" % idt["psnr"]["mean"])


PAIR_METRICS = [("psnr", "PSNR (dB)", "%+.2f", 1.0), ("lpips", "LPIPS", "%+.4f", 1.0), ("dice", "Dice", "%+.3f", 1.0),
                ("fp_volume", "FP vol.\\ ($10^3$)", "%+.2f", 1e-3), ("fp_lesions", "Inv.", "%+.2f", 1.0),
                ("miss_rate", "Miss", "%+.3f", 1.0)]
# (experiment holding the comparison, comparison name, sign that turns it into "row minus reference", row label)
BASELINE_PAIRS = [("unet_l1", "f1_50k_vs_unet_l1", 1, "vs.\\ UNet-$\\ell_1$"), ("pix2pix", "pix2pix_vs_f1_50k", -1, "vs.\\ pix2pix"),
                  ("selfrdb", "selfrdb_vs_f1_50k", -1, "vs.\\ SelfRDB")]
ABLATIONS = [("f0", "f1_50k_vs_f0", -1, "start point: T2 $\\to$ noise (F0)", "H1"),
             ("f1_sig0", "f1_sig0_vs_f1_sde", 1, "sampler: $\\sigma{=}0.5 \\to 0$ (no retraining)", "diag."),
             ("repa_v1", "repa_vs_f1_50k", 1, "+ alignment v1$^{*}$", "H2"),
             (None, None, None, "+ centred alignment", "H2"), (None, None, None, "+ lesion weight ($\\alpha{=}5$)", "H2")]


def signed(fmt, v):
    return (fmt % v).replace("-", "$-$").replace("+", "$+$")


def fmt_p(p):
    if p < 1e-3:
        e = int(np.floor(np.log10(p)))
        return "$%.0f{\\times}10^{%d}$" % (p / 10 ** e, e)
    return "%.3f" % p


def diff_rows(res, key, name, sign):
    c = res[key]["comparisons"][name]
    out = {}
    for m, _, _, scale in PAIR_METRICS:
        x = c["metrics"][m]
        lo, hi = sorted(sign * v * scale for v in x["ci95"])
        out[m] = dict(diff=sign * x["diff"] * scale, lo=lo, hi=hi, p=x["p"])
    return out


def diff_block(rows):
    diffs = [signed(fmt, rows[m]["diff"]) for m, _, fmt, _ in PAIR_METRICS]
    cis = ["{\\scriptsize[%s, %s]}" % (signed(fmt, rows[m]["lo"]), signed(fmt, rows[m]["hi"])) for m, _, fmt, _ in PAIR_METRICS]
    ps = ["{\\scriptsize $p$=%s}" % fmt_p(rows[m]["p"]) for m, _, _, _ in PAIR_METRICS]
    return diffs, cis, ps


def paired_table(res):
    """Table III: F1@50k minus each baseline, paired over subjects."""
    lines = ["\\begin{tabular}{l" + "c" * len(PAIR_METRICS) + "}", "\\toprule",
             "F1@50k & " + " & ".join(lbl for _, lbl, _, _ in PAIR_METRICS) + " \\\\", "\\midrule"]
    for i, (key, name, sign, label) in enumerate(BASELINE_PAIRS):
        diffs, cis, ps = diff_block(diff_rows(res, key, name, sign))
        lines += ["%s & %s \\\\" % (label, " & ".join(diffs)), " & %s \\\\" % " & ".join(cis), " & %s \\\\" % " & ".join(ps)]
        if i < len(BASELINE_PAIRS) - 1:
            lines.append("\\addlinespace")
    lines += ["\\bottomrule", "\\end{tabular}"]
    (TAB / "paired.tex").write_text("\n".join(lines) + "\n")


def ablation_table(res):
    """Table IV: each variant minus F1@50k (the reference row gives absolute values)."""
    ref = res["f1_50k"]["metrics"]["model"]
    lines = ["\\begin{tabular}{llc" + "c" * len(PAIR_METRICS) + "}", "\\toprule",
             "Variant of F1@50k & Test & " + " & ".join(lbl for _, lbl, _, _ in PAIR_METRICS) + " \\\\", "\\midrule",
             "F1@50k (reference, absolute) & -- & " + " & ".join(
                 ("%.2f" if m == "psnr" else "%.4f" if m == "lpips" else "%.3f" if m in ("dice", "miss_rate") else "%.2f")
                 % (ref[m]["mean"] * scale) for m, _, _, scale in PAIR_METRICS) + " \\\\", "\\midrule"]
    for i, (key, name, sign, label, test) in enumerate(ABLATIONS):
        if key is None:
            lines.append("%s & %s & " % (label, test) + " & ".join(["\\pend"] * len(PAIR_METRICS)) + " \\\\")
            continue
        diffs, cis, ps = diff_block(diff_rows(res, key, name, sign))
        lines += ["%s & %s & %s \\\\" % (label, test, " & ".join(diffs)), " & & %s \\\\" % " & ".join(cis),
                  " & & %s \\\\" % " & ".join(ps), "\\addlinespace"]
    lines += ["\\bottomrule", "\\end{tabular}"]
    (TAB / "ablation.tex").write_text("\n".join(lines).replace("{lc", "{lc").replace("{llc" + "c" * len(PAIR_METRICS),
                                                                                       "{ll" + "c" * len(PAIR_METRICS)) + "\n")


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
             "\\resizebox{\\textwidth}{!}{%", "\\begin{tabular}{llccll}", "\\toprule",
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
    ablation_table(res)
    identity_figure(res)
    if (DATA / "literature.json").exists():
        literature(json.loads((DATA / "literature.json").read_text()))
    print("wrote", sorted(p.name for p in FIG.glob("*.pdf")), sorted(p.name for p in TAB.glob("*.tex")))


if __name__ == "__main__":
    main()
