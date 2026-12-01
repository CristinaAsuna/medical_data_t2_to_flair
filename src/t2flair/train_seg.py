"""Train a whole-tumor segmenter on real FLAIR slices of main_train.

    python -m t2flair.train_seg --config configs/trunk.yaml --role s_eval [--smoke]

s_train (BasicUNet, seed 1) is for the segmentation-consistency ablation; s_eval (SegResNet,
seed 2) is the independent evaluator and is never used to train a generator. Writes
runs/<seg.runs_exp>/<role>/{log.jsonl, checkpoints/{last,best}.pt}. best (mean 3D Dice over
main_val) is a diagnostic only; evaluation loads seg.ckpt (trunk: last, D-006).
s_eval_robust (card 2026-11-30-robust-evaluator) is an evaluator trained the same way plus image-quality
augmentation (seg.<role>.augment, off unless set): inside the brain, each slice independently gets with probability
p a Gaussian blur, Gaussian noise, a gamma change and a linear intensity change, and with p_lowres a down/up-sampling;
the tumor mask is unchanged, so the segmenter learns that image quality does not change the lesion.
"""
import argparse

import numpy as np
import torch
import torch.nn.functional as F
from torch.utils.data import DataLoader

from . import artifacts, config
from .common import JsonlLog, device, infinite, seed_all, seg_run, to_device
from .data import SliceDataset, load_volume, volume_inputs
from .metrics import dice
from .models import build_segmenter, count_params
from .splits import load_split


def seg_loss(logits, target):
    prob = torch.sigmoid(logits)
    dims = (1, 2, 3)
    inter = (prob * target).sum(dims)
    soft_dice = 1 - (2 * inter + 1) / (prob.sum(dims) + target.sum(dims) + 1)
    return soft_dice.mean() + F.binary_cross_entropy_with_logits(logits, target)


def _gauss_blur(x, sigma):
    """x: (1, 1, H, W); separable in-plane Gaussian blur with reflect padding."""
    r = max(1, int(np.ceil(3 * sigma)))
    k = torch.exp(-0.5 * (torch.arange(-r, r + 1, device=x.device, dtype=x.dtype) / sigma) ** 2)
    k = k / k.sum()
    x = F.conv2d(F.pad(x, (r, r, 0, 0), mode="reflect"), k.view(1, 1, 1, -1))
    return F.conv2d(F.pad(x, (0, 0, r, r), mode="reflect"), k.view(1, 1, -1, 1))


@torch.no_grad()
def quality_augment(image, brain, aug, generator=None):
    """image, brain: (B, 1, H, W); image in [-1, 1]. Returns the augmented image; background stays as it was."""
    p, p_low = float(aug.get("p", 0.5)), float(aug.get("p_lowres", 0.25))
    out = image.clone()
    inside = brain > 0
    def u(lo_hi):
        lo, hi = (float(v) for v in lo_hi)
        return lo + (hi - lo) * float(torch.rand((), generator=generator))
    def coin(q):
        return float(torch.rand((), generator=generator)) < q
    h, w = image.shape[-2:]
    for i in range(image.shape[0]):
        x = out[i:i + 1]
        if "blur_sigma" in aug and coin(p):
            sigma = u(aug["blur_sigma"])
            if sigma > 0.05:
                x = _gauss_blur(x, sigma)
        if "lowres" in aug and coin(p_low):
            f = u(aug["lowres"])
            small = F.interpolate(x, size=(max(8, int(round(h / f))), max(8, int(round(w / f)))), mode="bilinear",
                                  align_corners=False)
            x = F.interpolate(small, size=(h, w), mode="bilinear", align_corners=False)
        if "gamma" in aug and coin(p):
            lo, hi = (float(v) for v in aug["gamma"])
            gamma = float(np.exp(u((np.log(lo), np.log(hi)))))
            x = ((x.clamp(-1, 1) + 1) / 2) ** gamma * 2 - 1
        if ("scale" in aug or "shift" in aug) and coin(p):
            x = x * u(aug.get("scale", (1, 1))) + u(aug.get("shift", (0, 0)))
        if "noise_std" in aug and coin(p):
            x = x + u(aug["noise_std"]) * torch.randn(x.shape, device=x.device, dtype=x.dtype, generator=generator)
        out[i:i + 1] = torch.where(inside[i:i + 1], x.clamp(-1, 1), image[i:i + 1])
    return out


@torch.no_grad()
def predict_volume(net, images, dev, threshold, batch=64):
    """images: (N,1,H,W) float in [-1,1] -> bool mask (N,H,W)."""
    net.eval()
    out = []
    for i in range(0, images.shape[0], batch):
        x = images[i:i + batch].to(dev)
        with torch.autocast(dev.type, dtype=torch.bfloat16, enabled=dev.type == "cuda"):
            out.append((torch.sigmoid(net(x).float()) > threshold)[:, 0].cpu().numpy())
    return np.concatenate(out)


def load_segmenter(cfg, role, dev, smoke=False):
    run = seg_run(cfg, role, smoke=smoke)
    state = artifacts.load_checkpoint(run, cfg["seg"].get("ckpt", "best"))
    net = build_segmenter(state["arch"]).to(dev)
    net.load_state_dict(state["model"])
    net.eval()
    return net


def main():
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    config.add_args(parser)
    parser.add_argument("--role", choices=["s_train", "s_eval", "s_eval_robust"], required=True)
    parser.add_argument("--smoke", action="store_true")
    args = parser.parse_args()
    cfg = config.from_args(args)
    s = cfg["seg"]
    arch, seed = s[args.role]["arch"], s[args.role]["seed"]
    augment = s[args.role].get("augment")
    seed_all(seed)
    dev = device()
    run = seg_run(cfg, args.role, smoke=args.smoke)
    run.mkdir(parents=True, exist_ok=True)
    log = JsonlLog(run / "log.jsonl")

    data = SliceDataset(cfg["data"]["processed"], load_split(cfg["data"]["splits"], "train"), flip=True)
    loader = DataLoader(data, batch_size=s["batch_size"], shuffle=True, drop_last=True,
                        num_workers=cfg["train"]["num_workers"], pin_memory=dev.type == "cuda",
                        persistent_workers=cfg["train"]["num_workers"] > 0)
    val = [volume_inputs(load_volume(cfg["data"]["processed"], v)) for v in load_split(cfg["data"]["splits"], "val")]

    net = build_segmenter(arch).to(dev)
    opt = torch.optim.AdamW(net.parameters(), lr=s["lr"])
    step = 0
    if (run / "checkpoints" / "last.pt").exists():
        state = artifacts.load_checkpoint(run, "last")
        net.load_state_dict(state["model"])
        opt.load_state_dict(state["opt"])
        step = state["step"]
    log.write(event="start", role=args.role, arch=arch, seed=seed, step=step, params=count_params(net), augment=augment)

    batches = infinite(loader)
    running = []
    net.train()
    while step < s["steps"]:
        b = to_device(next(batches), dev)
        image = quality_augment(b["target"], b["brain"], augment) if augment else b["target"]
        with torch.autocast(dev.type, dtype=torch.bfloat16, enabled=dev.type == "cuda"):
            logits = net(image)
        loss = seg_loss(logits.float(), b["tumor"])
        opt.zero_grad(set_to_none=True)
        loss.backward()
        opt.step()
        step += 1
        running.append(loss.item())
        if step % cfg["train"]["log_every"] == 0:
            log.write(event="train", step=step, loss=round(float(np.mean(running)), 5))
            running = []
        if step % s["val_every"] == 0 or step == s["steps"]:
            scores = [dice(predict_volume(net, v["target"], dev, s["threshold"]), v["tumor"][:, 0].numpy() > 0)
                      for v in val]
            score = float(np.mean(scores))
            state = {"model": net.state_dict(), "opt": opt.state_dict(), "step": step, "arch": arch, "seed": seed}
            improved = artifacts.save_checkpoint(run, state, metric=score, lower_is_better=False)
            log.write(event="val", step=step, val_dice=round(score, 4), best=improved)
            net.train()
    log.write(event="done", step=step)


if __name__ == "__main__":
    main()
