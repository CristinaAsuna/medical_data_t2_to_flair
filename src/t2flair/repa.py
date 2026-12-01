"""Lesion-aware representation alignment (H2 card 2026-11-28-h2-strain-repa); off unless train.repa is set.

REPA-style: a frozen teacher encodes the clean target FLAIR; a small MLP projects one feature map of the
generator (captured by a forward hook on model.net.down_blocks[gen_level]) to the teacher's channels; the loss
is 1 - mean per-position cosine similarity. The teacher is S_train (trained on real FLAIR of main_train only),
never S_eval, so the evaluator stays independent of training. Config (train.repa):
  teacher: s_train   teacher_level: 3 (BasicUNet down_3, H/8)   gen_level: 3   weight: 0.5
  teacher_center: false (card 2026-11-29-h2-repa-centered sets true)
BasicUNet features follow a LeakyReLU and are almost all positive, so any two such vectors already have a high
cosine similarity: a projector that outputs the mean direction scores 1 - cos of about 0.03 without carrying
lesion information (the first H2 run). teacher_center subtracts each channel's spatial mean per sample, so the
per-position vectors are mixed in sign and the cosine measures where the features differ, not their offset.
"""
import torch
import torch.nn.functional as F
from torch import nn


def center(z):
    """Subtract each channel's spatial mean, per sample (instance centering)."""
    return z - z.mean(dim=(2, 3), keepdim=True)


def teacher_features(net, x, level):
    """Encoder features of a segmenter. MONAI BasicUNet: conv_0 (H) then down_1..down_4 (H/2..H/16)."""
    if hasattr(net, "conv_0"):
        h = net.conv_0(x)
        for name in ("down_1", "down_2", "down_3", "down_4")[:level]:
            h = getattr(net, name)(h)
        return h
    if isinstance(net, nn.Sequential):  # the "tiny" segmenter of tests and smoke runs
        return net[1](net[0](x))
    raise ValueError("no encoder features for %s" % type(net).__name__)


class Projector(nn.Module):
    """Per-position 3-layer MLP (1x1 convolutions), generator channels -> teacher channels."""

    def __init__(self, c_in, c_out, hidden=1024):
        super().__init__()
        self.net = nn.Sequential(nn.Conv2d(c_in, hidden, 1), nn.SiLU(), nn.Conv2d(hidden, hidden, 1), nn.SiLU(),
                                 nn.Conv2d(hidden, c_out, 1))

    def forward(self, h):
        return self.net(h)


class Aligner:
    """Holds the frozen teacher, the hook on the generator and the projector (trained with the generator)."""

    def __init__(self, model, teacher, cfg_repa, cfg_model, dev, sample_size):
        if str(cfg_repa.get("teacher", "s_train")).startswith("s_eval"):
            raise ValueError("the evaluator S_eval must not be a training teacher")
        self.teacher = teacher.eval().requires_grad_(False)
        self.teacher_level = int(cfg_repa.get("teacher_level", 3))
        self.weight = float(cfg_repa.get("weight", 0.5))
        self.center = bool(cfg_repa.get("teacher_center", False))
        gen_level = int(cfg_repa.get("gen_level", 3))
        c_in = cfg_model["base_channels"] * cfg_model["channel_mult"][gen_level]
        with torch.no_grad():
            probe = torch.zeros(1, 1, sample_size, sample_size, device=dev)
            c_out = teacher_features(self.teacher, probe, self.teacher_level).shape[1]
        self.projector = Projector(c_in, c_out).to(dev)
        self.captured = None
        model.net.down_blocks[gen_level].register_forward_hook(self._hook)

    def _hook(self, module, inputs, output):
        self.captured = output[0] if isinstance(output, tuple) else output

    def loss(self, target):
        """Alignment loss for the generator forward pass that ran last (call right after the method's loss)."""
        h = self.captured
        self.captured = None
        if h is None:
            raise RuntimeError("generator features were not captured")
        with torch.no_grad():
            z = teacher_features(self.teacher, target.float(), self.teacher_level).float()
            if z.shape[-2:] != h.shape[-2:]:
                z = F.adaptive_avg_pool2d(z, h.shape[-2:])
            if self.center:
                z = center(z)
        p = self.projector(h.float())
        return 1.0 - F.cosine_similarity(p, z, dim=1).mean()
