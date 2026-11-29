"""Check frozen-source alignment and the two real entry-point paths on small volumes."""
import json
import os
import sys
import tempfile
import unittest
from pathlib import Path
from unittest.mock import patch

import numpy as np
import torch
import yaml

from t2flair import anchor, config, evaluate, infer, train, train_seg
from t2flair.data import SliceDataset, load_volume, volume_inputs
from t2flair.sample_cache import samples_dir


SUBJECT = "BraTS2021_90001"


def make_volume(root, subject):
    rng = np.random.default_rng(int(subject[-5:]))
    shape = (5, 8, 8)
    tumor = np.zeros(shape, dtype=bool)
    tumor[1:4, 1:4, 2:5] = True
    arrays = {
        "t2": rng.uniform(-0.9, 0.5, shape).astype(np.float16),
        "flair": rng.uniform(-0.5, 0.9, shape).astype(np.float16),
        "brain": np.ones(shape, dtype=bool), "tumor": tumor,
        "keep": np.array([False, True, False, True, True]), "z": np.arange(60, 65),
    }
    np.savez(root / f"{subject}.npz", **arrays)
    return arrays


def run(module, *args):
    with patch.object(sys, "argv", [module.__name__, *map(str, args)]):
        module.main()


class FrozenAnchorTest(unittest.TestCase):
    def test_kept_slices_and_flip(self):
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            vol = make_volume(root, SUBJECT)
            cache = root / "cache"
            cache.mkdir()
            pred = np.arange(3 * 8 * 8, dtype=np.float16).reshape(3, 8, 8) / 200
            path = cache / f"{SUBJECT}.npz"
            z = vol["z"][vol["keep"]]
            np.savez(path, pred=pred, z=z)
            inputs = volume_inputs(load_volume(root, SUBJECT, cache))
            np.testing.assert_array_equal(inputs["source"][:, 0], pred)
            dataset = SliceDataset(root, [SUBJECT], flip=True, anchor_samples=cache)
            with patch("t2flair.data.torch.rand", return_value=torch.tensor(0.0)):
                item = dataset[1]
            np.testing.assert_array_equal(item["source"][0], pred[1, :, ::-1])
            np.testing.assert_array_equal(item["target"][0], vol["flair"][3, :, ::-1])
            np.testing.assert_array_equal(item["cond"][1], vol["t2"][3, :, ::-1])
            np.savez(path, pred=pred, z=z[::-1])
            with self.assertRaisesRegex(ValueError, "slice index mismatch"):
                load_volume(root, SUBJECT, cache)

    def test_shared_anchor_pipeline(self):
        with tempfile.TemporaryDirectory() as tmp, patch.dict(
            os.environ, {"LAB_DATA_DIR": tmp, "PROJECT_RUNS_ROOT": str(Path(tmp) / "runs")}
        ):
            root = Path(tmp)
            split_prefix = root / "cases"
            for split, subjects in (("train", [SUBJECT, "BraTS2021_90002"]), ("val", ["BraTS2021_90010"])):
                (root / f"cases_{split}.txt").write_text("\n".join(subjects) + "\n")
                for subject in subjects:
                    make_volume(root, subject)
            cfg = config.load()
            cfg["data"].update(processed=str(root), splits=str(split_prefix), crop=8)
            cfg["model"].update(base_channels=8, channel_mult=[1, 2], layers_per_block=1,
                                attn_levels=[1], attn_head_dim=4)
            cfg["train"].update(steps=2, batch_size=2, num_workers=0, log_every=1, val_every=2,
                                val_subjects=1, val_slices_per_subject=2, val_steps=2)
            cfg["seg"].update(runs_exp="anchor-test-seg", steps=1, batch_size=2, val_every=1)
            cfg["seg"]["s_eval"]["arch"] = "tiny"
            cfg["eval"]["lpips"] = False
            base = root / "base.yaml"
            base.write_text(yaml.safe_dump(cfg))
            common = ("--config", base)
            first = root / "first.yaml"
            first.write_text(yaml.safe_dump({"exp": "anchor-test-first", "method": {"name": "regression"},
                                            "infer": {"steps": 1}}))
            run(train, *common, "--exp", first)
            for split in ("train", "val"):
                run(infer, *common, "--exp", first, "--split", split)
            run(train_seg, *common, "--role", "s_eval")

            source = {"exp": str(first), "step": 2}
            for method, steps in (("bridge", 2), ("regression_mse", 1)):
                exp = root / f"{method}.yaml"
                exp.write_text(yaml.safe_dump({"exp": f"anchor-test-{method}", "data": {"anchor": source},
                                               "method": {"name": method}, "infer": {"steps": steps}}))
                opts = (*common, "--exp", exp)
                run(train, *opts)
                run(infer, *opts, "--split", "val")
                run(infer, *opts, "--split", "val", "--benchmark")
                result_path = root / f"{method}.json"
                run(evaluate, *opts, "--out", result_path)
                result = json.loads(result_path.read_text())
                self.assertEqual(result["anchor"]["ckpt_step"], 2)
                self.assertEqual(result["sampling"]["refiner_nfe"], steps)
                self.assertEqual(result["metrics"]["model"]["psnr"]["n"], 1)
                pred_cache = samples_dir(config.load(base, exp), "val", steps, 0, create=False)
                with np.load(pred_cache / "BraTS2021_90010.npz") as sample:
                    self.assertEqual(sample["z"].tolist(), [61, 63, 64])
                identity = anchor.FrozenAnchor(config.load(base, exp), base).identity
                self.assertEqual(result["anchor"], identity)
            output = root / "anchor-diagnostic.json"
            run(anchor, *common, "--exp", exp, "--out", output)
            self.assertEqual(json.loads(output.read_text())["splits"]["train"]["brain"]["n"], 2)

            baseline = anchor.FrozenAnchor(config.load(base, exp), base)
            path = baseline.run / "checkpoints" / "last.pt"
            with path.open("ab") as handle:
                handle.write(b"changed")
            changed = anchor.FrozenAnchor(config.load(base, exp), base)
            with self.assertRaisesRegex(ValueError, "fingerprint mismatch"):
                changed.samples("train")
