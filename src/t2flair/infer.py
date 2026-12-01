"""Generate FLAIR for every kept slice of a split with the EMA weights of one checkpoint.

    python -m t2flair.infer --config configs/trunk.yaml --split val --steps 50 --seed 0

Uses the checkpoint named by infer.ckpt (trunk: last = final step, no selection on main_val;
D-006). Output: artifacts.cache_dir("samples", ...) keyed by exp, checkpoint (name plus its
step or best metric), split, steps, seed, sigma and any configured anchor; one <subject>.npz (pred float16 (N,H,W), z)
per subject. The same key is generated once; t2flair.evaluate finds it with samples_dir().
"""
import argparse
import json
import os
import time

import numpy as np
import torch

from . import artifacts, baselines, config
from .anchor import FrozenAnchor
from .common import device, run_path, to_device
from .data import load_volume, volume_inputs
from .models import Generator
from .sample_cache import checkpoint_key, checkpoint_sha256, ckpt_name, samples_dir
from .splits import load_split


def subject_generator(dev, seed, subject):
    return torch.Generator(device=dev).manual_seed(seed * 1_000_003 + int(subject[-5:]))


def predict_case(model, inp, cfg, steps, generator, batch_size, dev):
    preds = []
    for start in range(0, inp["cond"].shape[0], batch_size):
        batch = to_device({k: inp[k][start:start + batch_size] for k in ("cond", "source")}, dev)
        with torch.autocast(dev.type, dtype=torch.bfloat16, enabled=dev.type == "cuda"):
            pred = baselines.generate(model, batch["source"], batch["cond"], cfg, steps, generator)
        preds.append(pred[:, 0].float().cpu().numpy())
    return np.concatenate(preds)


def load_generator(cfg, state, dev):
    model = Generator(cfg["model"], sample_size=cfg["data"]["crop"]).to(dev)
    model.load_state_dict(state["ema"])
    return model.eval()


def benchmark(model, cfg, anchor, args, steps, seed, dev):
    """Time the live two-stage path for the first three validation subjects."""
    first_stage = load_generator(anchor.cfg, artifacts.load_checkpoint(anchor.run, "last"), dev)
    subjects = load_split(cfg["data"]["splits"], "val")[:3]
    elapsed, slices = 0.0, 0
    for subject in subjects:
        inp = volume_inputs(load_volume(cfg["data"]["processed"], subject))
        gen = subject_generator(dev, seed, subject)
        if dev.type == "cuda":
            torch.cuda.synchronize(dev)
        start = time.perf_counter()
        pred = predict_case(first_stage, inp, anchor.cfg, 1, None, args.batch, dev)
        # Match the precision of the frozen prediction cache.
        inp["source"] = torch.from_numpy(pred.astype(np.float16)[:, None]).float()
        pred = predict_case(model, inp, cfg, steps, gen, args.batch, dev)
        elapsed += time.perf_counter() - start  # predict_case returns CPU arrays
        if not np.isfinite(pred).all():
            raise ValueError(f"nonfinite benchmark prediction: {subject}")
        slices += len(pred)
    print(json.dumps({"end_to_end_sec": elapsed, "sec_per_slice": elapsed / slices,
                      "subjects": len(subjects), "slices": slices, "batch_size": args.batch,
                      "anchor_nfe": 1, "refiner_nfe": steps, "device": str(dev)}), flush=True)


def write_metadata(path, metadata):
    tmp = path.with_name(f".{path.name}.{os.getpid()}.tmp")
    tmp.write_text(json.dumps(metadata))
    os.replace(tmp, path)


def main():
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    config.add_args(parser)
    parser.add_argument("--split", default="val", choices=["train", "val", "test"])
    parser.add_argument("--steps", type=int, default=None)
    parser.add_argument("--seed", type=int, default=None)
    parser.add_argument("--batch", type=int, default=64)
    parser.add_argument("--smoke", action="store_true")
    parser.add_argument("--benchmark", action="store_true", help="time live two-stage inference without writing samples")
    args = parser.parse_args()
    cfg = config.from_args(args)
    steps = args.steps or cfg["infer"]["steps"]
    seed = cfg["infer"]["seed"] if args.seed is None else args.seed
    anchor = FrozenAnchor(cfg, args.config) if "anchor" in cfg["data"] else None
    if args.benchmark and (anchor is None or args.split != "val"):
        parser.error("--benchmark requires a frozen anchor and the val split")
    dev = device()
    if not args.benchmark:
        out = samples_dir(cfg, args.split, steps, seed, smoke=args.smoke)
        if artifacts.is_complete(out):
            if anchor and json.loads((out / "meta.json").read_text())["anchor"] != anchor.identity:
                raise ValueError(f"cached inference uses a different frozen anchor: {out}")
            print("already complete:", out)
            return
    run = run_path(cfg, "model", smoke=args.smoke)
    which = ckpt_name(cfg)
    state = artifacts.load_checkpoint(run, which)
    if state.get("anchor") != (anchor.identity if anchor else None):
        raise ValueError("inference checkpoint uses a different frozen anchor")
    model = load_generator(cfg, state, dev)
    if args.benchmark:
        benchmark(model, cfg, anchor, args, steps, seed, dev)
        return
    source = anchor.samples(args.split) if anchor else None
    subjects = load_split(cfg["data"]["splits"], args.split)
    metadata = {"ckpt": which, "ckpt_step": state["step"], "subjects": len(subjects)}
    metadata_path = out / "meta.json"
    if anchor:
        metadata.update(anchor=anchor.identity, anchor_train_cache=state["anchor_train"],
                        anchor_cache=str(source.resolve()))
    elif args.split == "train" and cfg["method"]["name"] == "regression":
        metadata["ckpt_sha256"] = checkpoint_sha256(run / "checkpoints" / f"{which}.pt")
    if anchor or "ckpt_sha256" in metadata:
        if not args.smoke and which == "last" and checkpoint_key(run, which)["ckpt_step"] != state["step"]:
            raise ValueError("last.pt step does not match the completed validation log")
        if metadata_path.exists():
            existing = json.loads(metadata_path.read_text())
            if any(existing.get(key) != value for key, value in metadata.items()):
                raise ValueError(f"cached predictions have a different checkpoint identity: {out}")
        else:
            if any(out.glob("*.npz")):
                raise ValueError(f"partial prediction cache has no checkpoint identity: {out}")
            write_metadata(metadata_path, metadata)
    start = time.monotonic()
    written = 0
    for i, subject in enumerate(subjects, 1):
        target = out / (subject + ".npz")
        if target.exists():
            continue
        inp = volume_inputs(load_volume(cfg["data"]["processed"], subject, source))
        gen = subject_generator(dev, seed, subject)
        pred = predict_case(model, inp, cfg, steps, gen, args.batch, dev)
        tmp = out / f"{subject}.{os.getpid()}.tmp.npz"
        if anchor and not np.isfinite(pred).all():
            raise ValueError(f"nonfinite refined prediction: {subject}")
        np.savez_compressed(tmp, pred=pred.astype(np.float16), z=inp["z"])
        os.replace(tmp, target)
        written += 1
        print("infer %d/%d %s" % (i, len(subjects), subject), flush=True)
    if anchor:
        metadata.update(sampling_wall_sec=round(time.monotonic() - start, 1), subjects_generated=written)
    write_metadata(metadata_path, metadata)
    artifacts.mark_complete(out)
    print("samples:", out)


if __name__ == "__main__":
    main()
