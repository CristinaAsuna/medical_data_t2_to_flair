"""Shared plotting style for every paper figure: Times-like serif to match IEEEtran, 8 pt text, thin recessive axes,
and one fixed colour per method (validated for colour-vision deficiency; every coloured mark also carries a text label)."""
import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402

COL_W, TEXT_W = 3.5, 7.16  # IEEEtran column and text width in inches

INK, MUTED, GRID = "#1f1f1f", "#8a8a86", "#e4e4e0"
METHOD_COLORS = {  # fixed per method, never by rank
    "F1": "#2a78d6", "BBFM": "#2a78d6", "F0": "#eb6834", "CFM-Noise": "#eb6834",
    "UNet-L1": "#1baf7a", "U-Net": "#1baf7a", "pix2pix": "#eda100", "SelfRDB": "#e87ba4",
    "Identity": "#b0b0aa", "Real FLAIR": "#4d4d49",
}
GT_COLOR, SEG_COLOR = "#00d0ff", "#ffd400"  # contours on grey MR images: GT tumour, S_eval segmentation


def apply():
    plt.rcParams.update({
        "font.family": "serif", "font.serif": ["STIXGeneral", "Times New Roman", "DejaVu Serif"],
        "mathtext.fontset": "stix", "font.size": 8, "axes.titlesize": 8, "axes.labelsize": 8,
        "xtick.labelsize": 7, "ytick.labelsize": 7, "legend.fontsize": 7,
        "axes.edgecolor": INK, "axes.linewidth": 0.6, "axes.labelcolor": INK, "text.color": INK,
        "xtick.color": INK, "ytick.color": INK, "xtick.major.width": 0.6, "ytick.major.width": 0.6,
        "xtick.major.size": 2.5, "ytick.major.size": 2.5,
        "axes.spines.top": False, "axes.spines.right": False, "axes.grid": False,
        "pdf.fonttype": 42, "ps.fonttype": 42, "savefig.bbox": "tight", "savefig.pad_inches": 0.01,
        "legend.frameon": False, "lines.linewidth": 1.0,
    })
