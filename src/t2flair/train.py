"""Train the generator: F1 bridge FM (trunk) or an in-house baseline (method.name, see baselines.py).

    python -m t2flair.train --config configs/trunk.yaml [--exp configs/exp/<id>.yaml] [--smoke]

Writes runs/<exp>/model/{log.jsonl, checkpoints/{last,best}.pt}. best.pt is chosen by
brain-mask PSNR of EMA samples on a fixed main_val subset (never main_test). Resumes from
last.pt when it exists.
"""
import argparse
import copy

import numpy as np
import torch
import torch.nn.functional as F
from torch.utils.data import DataLoader

from . import artifacts, baselines, bridge, config
from .anchor import FrozenAnchor
from .common import JsonlLog, device, infinite, run_path, seed_all, to_device
from .data import SliceDataset, load_volume, volume_inputs
from .metrics import psnr
from .models import Generator, count_params
from .splits import load_split


def val_subset(cfg, anchor_samples=None):
    """Fixed subset: first N val subjects, evenly spaced kept slices."""
    t = cfg["train"]
    out = []
    for subject in load_split(cfg["data"]["splits"], "val")[: t["val_subjects"]]:
        inp = volume_inputs(load_volume(cfg["data"]["processed"], subject, anchor_samples))
        n = inp["cond"].shape[0]
        pick = np.unique(np.linspace(0, n - 1, t["val_slices_per_subject"]).round().astype(int))
        out.append({k: v[pick] for k, v in inp.items() if k != "z"})
    return out


@torch.no_grad()
def validate(model, subset, cfg, dev):
    model.eval()
    gen = torch.Generator(device=dev).manual_seed(1234)
    scores = []
    for item in subset:
        b = to_device(item, dev)
        with torch.autocast(dev.type, dtype=torch.bfloat16, enabled=cfg["train"]["bf16"] and dev.type == "cuda"):
            pred = baselines.generate(model, b["source"], b["cond"], cfg, cfg["train"]["val_steps"], gen)
        scores.append(psnr(pred[:, 0].cpu().numpy(), item["target"][:, 0].numpy(), item["brain"][:, 0].numpy() > 0))
    model.train()
    return float(np.mean(scores))


def main():
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    config.add_args(parser)
    parser.add_argument("--smoke", action="store_true", help="write to scratch/smoke instead of runs/")
    args = parser.parse_args()
    cfg = config.from_args(args)
    method = cfg["method"]["name"]
    if method not in baselines.METHODS:
        raise NotImplementedError("method.name=%s" % method)
    t = cfg["train"]
    seed_all(t["seed"])
    dev = device()
    run = run_path(cfg, "model", smoke=args.smoke)
    log = JsonlLog(run / "log.jsonl")

    anchor = FrozenAnchor(cfg, args.config) if "anchor" in cfg["data"] else None
    source_train = anchor.samples("train") if anchor else None
    source_val = anchor.samples("val") if anchor else None
    data = SliceDataset(cfg["data"]["processed"], load_split(cfg["data"]["splits"], "train"), flip=True,
                        anchor_samples=source_train)
    shuffle = torch.Generator().manual_seed(t["seed"]) if anchor else None
    loader = DataLoader(data, batch_size=t["batch_size"], shuffle=True, drop_last=True,
                        num_workers=t["num_workers"], pin_memory=dev.type == "cuda",
                        persistent_workers=t["num_workers"] > 0, generator=shuffle)
    subset = val_subset(cfg, source_val)

    model = Generator(cfg["model"], sample_size=cfg["data"]["crop"]).to(dev)
    ema = copy.deepcopy(model).requires_grad_(False)
    betas = tuple(t.get("betas", (0.9, 0.999)))
    opt = torch.optim.AdamW(model.parameters(), lr=t["lr"], betas=betas, weight_decay=t["weight_decay"])
    disc = opt_d = None
    if method == "pix2pix":  # pix2pix: same optimizer settings for D as for G (set in the exp config)
        disc = baselines.PatchDiscriminator().to(dev)
        opt_d = torch.optim.Adam(disc.parameters(), lr=t["lr"], betas=betas)
    repa = None
    if t.get("repa"):  # H2 lesion-aware representation alignment (repa.py); the projector trains with the generator
        from .repa import Aligner
        from .train_seg import load_segmenter
        teacher = load_segmenter(cfg, t["repa"].get("teacher", "s_train"), dev, smoke=args.smoke)
        repa = Aligner(model, teacher, t["repa"], cfg["model"], dev, cfg["data"]["crop"])
        opt.add_param_group({"params": list(repa.projector.parameters())})
    sched = torch.optim.lr_scheduler.LambdaLR(opt, lambda s: min(1.0, (s + 1) / max(1, t["warmup"])))
    step = 0
    if (run / "checkpoints" / "last.pt").exists():
        state = artifacts.load_checkpoint(run, "last")
        if state.get("anchor") != (anchor.identity if anchor else None):
            raise ValueError("cannot resume with a different frozen anchor")
        model.load_state_dict(state["model"])
        ema.load_state_dict(state["ema"])
        opt.load_state_dict(state["opt"])
        sched.load_state_dict(state["sched"])
        if disc is not None:
            disc.load_state_dict(state["disc"])
            opt_d.load_state_dict(state["opt_d"])
        if repa is not None:
            repa.projector.load_state_dict(state["proj"])
        step = state["step"]
        print("resumed from step", step, flush=True)
    sources = {"anchor": anchor.identity, "anchor_train": source_train.name, "anchor_val": source_val.name} if anchor else {}
    log.write(event="start", step=step, train_slices=len(data), params=count_params(model), device=str(dev), **sources)

    swan = None
    swan_mode = t.get("swanlab")
    if swan_mode:
        import swanlab
        swan = swanlab.init(project="t2-to-flair", experiment_name=cfg["exp"], config=cfg,
                            mode=str(swan_mode), logdir=str(run / "swanlog"))

    def checkpoint():
        score = validate(ema, subset, cfg, dev)
        state = {"model": model.state_dict(), "ema": ema.state_dict(), "opt": opt.state_dict(),
                 "sched": sched.state_dict(), "step": step, "config": cfg, **sources}
        if disc is not None:
            state.update(disc=disc.state_dict(), opt_d=opt_d.state_dict())
        if repa is not None:
            state["proj"] = repa.projector.state_dict()
        improved = artifacts.save_checkpoint(run, state, metric=score, lower_is_better=False)
        log.write(event="val", step=step, val_psnr=round(score, 4), best=improved)
        if swan is not None:
            swan.log({"val/psnr": round(score, 4), "val/best": int(improved)}, step=step)

    batches = infinite(loader)
    model.train()
    running, running_align = [], []
    try:
        while step < t["steps"]:
            batch = to_device(next(batches), dev)
            with torch.autocast(dev.type, dtype=torch.bfloat16, enabled=t["bf16"] and dev.type == "cuda"):
                if method == "bridge":
                    loss = bridge.training_loss(model, batch, cfg["method"]["sigma"])
                elif method == "noise_fm":
                    loss = bridge.noise_training_loss(model, batch)
                elif method in ("regression", "regression_mse"):
                    loss_fn = F.mse_loss if method == "regression_mse" else F.l1_loss
                    loss, _ = baselines.regression_loss(model, batch, loss_fn)
                else:
                    loss, parts = baselines.pix2pix_step(model, disc, opt_d, batch, cfg["method"].get("l1_weight", 100.0))
                if repa is not None:
                    align = repa.loss(batch["target"])
                    loss = loss + repa.weight * align
                    running_align.append(align.item())
            if not torch.isfinite(loss):
                log.write(event="nan", step=step)
                raise FloatingPointError("non-finite loss at step %d" % step)
            opt.zero_grad(set_to_none=True)
            loss.backward()
            torch.nn.utils.clip_grad_norm_(model.parameters(), t["grad_clip"])
            opt.step()
            sched.step()
            with torch.no_grad():
                for p_ema, p in zip(ema.parameters(), model.parameters()):
                    p_ema.lerp_(p, 1.0 - t["ema"])
                for b_ema, b in zip(ema.buffers(), model.buffers()):
                    b_ema.copy_(b)
            step += 1
            running.append(loss.item())
            if step % t["log_every"] == 0:
                loss_mean = round(float(np.mean(running)), 6)
                lr_now = sched.get_last_lr()[0]
                extra = {k: round(v, 5) for k, v in parts.items()} if method == "pix2pix" else {}
                if running_align:
                    extra["align"] = round(float(np.mean(running_align)), 5)
                    running_align = []
                log.write(event="train", step=step, loss=loss_mean, lr=lr_now, **extra)
                if swan is not None:
                    swan.log({"train/loss": loss_mean, "train/lr": lr_now,
                              **{"train/" + k: v for k, v in extra.items()}}, step=step)
                running = []
            if step % t["val_every"] == 0 or step == t["steps"]:
                checkpoint()
        log.write(event="done", step=step)
    finally:
        if swan is not None:
            swan.finish()


if __name__ == "__main__":
    main()
