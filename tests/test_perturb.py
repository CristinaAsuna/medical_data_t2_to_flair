"""Known-answer perturbations (analysis card 2026-11-29-metric-sensitivity)."""
import json
import os
import shutil

import numpy as np
import pytest

from t2flair import perturb, prep
from tests.test_core import synthetic_volume
from tests.test_smoke import ROOT, run


def volume(n=10, size=64):
    """(N, H, W) FLAIR in [-1, 1] with a disk brain, two bright lesions (one small), uniform background tissue."""
    yy, xx = np.mgrid[:size, :size]
    brain = np.repeat(((yy - 32) ** 2 + (xx - 32) ** 2 < 26 ** 2)[None], n, axis=0)
    rng = np.random.default_rng(0)
    flair = np.where(brain, -0.2 + 0.02 * rng.standard_normal(brain.shape), -1.0).astype(np.float32)
    tumor = np.zeros_like(brain)
    tumor[3:7, 20:30, 20:30] = True            # 400 voxels
    tumor[4:6, 40:44, 40:44] = True            # 32 voxels, below the 50-voxel lesion size
    tumor[2:6, 12:16, 36:40] = True            # 64 voxels: the smallest counted lesion
    flair[tumor] = 0.8
    return flair, brain, tumor


def test_erase_removes_the_smallest_counted_lesion_only():
    flair, brain, tumor = volume()
    out, info = perturb.apply({"name": "e", "kind": "erase", "param": 50}, flair, brain, tumor, None, seed=0)
    small = np.zeros_like(tumor)
    small[2:6, 12:16, 36:40] = True
    assert info["lesion_voxels"] == 64
    assert out[small].mean() < -0.1                      # now looks like the surrounding tissue
    assert np.allclose(out[3:7, 22:28, 22:28], 0.8)      # the large lesion is untouched
    assert np.array_equal(out[~brain], flair[~brain])     # background never changes


def test_insert_pastes_a_donor_lesion_away_from_the_tumor():
    flair, brain, tumor = volume()
    out, info = perturb.apply({"name": "i", "kind": "insert", "param": 3000}, flair, brain, tumor,
                              (flair, tumor), seed=3)
    assert info["lesion_voxels"] == 64
    changed = np.abs(out - flair) > 0.3
    assert changed.sum() >= 32
    from scipy import ndimage
    assert not (changed & ndimage.binary_dilation(tumor, iterations=8)).any()
    assert np.array_equal(out[~brain], flair[~brain])


def test_blur_and_noise_stay_inside_the_brain_and_are_deterministic():
    flair, brain, tumor = volume()
    for spec in ({"name": "b", "kind": "blur", "param": 2}, {"name": "n", "kind": "noise", "param": 0.1}):
        a, _ = perturb.apply(spec, flair, brain, tumor, None, seed=5)
        b, _ = perturb.apply(spec, flair, brain, tumor, None, seed=5)
        assert np.array_equal(a, b)
        assert np.array_equal(a[~brain], flair[~brain])
        assert a.min() >= -1 and a.max() <= 1
        assert not np.allclose(a[brain], flair[brain])


def test_references_only_evaluation_with_perturbations(tmp_path):
    """The single entry evaluates identity, real FLAIR and each perturbation without generator samples."""
    exp = "smoke-perturb"
    shutil.rmtree(ROOT / "scratch" / "smoke" / exp, ignore_errors=True)
    processed = tmp_path / "processed"
    processed.mkdir()
    ids = {"train": ["BraTS2021_9200%d" % i for i in range(3)], "val": ["BraTS2021_92010", "BraTS2021_92011"],
           "test": ["BraTS2021_92020"]}
    for n, (name, subjects) in enumerate(ids.items()):
        (tmp_path / ("smoke_%s.txt" % name)).write_text("\n".join(subjects) + "\n")
        for j, subject in enumerate(subjects):
            arrays, _ = prep.process_arrays(*synthetic_volume(size=80, depth=16, seed=70 + 10 * n + j), crop=64)
            np.savez_compressed(processed / (subject + ".npz"), **arrays)
    env = dict(os.environ, PYTHONPATH=str(ROOT / "src"), PROJECT_RUNS_ROOT=str(tmp_path / "runs"))
    specs = ('[{name: erase, kind: erase, param: 50}, {name: insert, kind: insert, param: 3000}, '
             '{name: blur2, kind: blur, param: 2}, {name: noise01, kind: noise, param: 0.1}]')
    common = ["--set", "exp=%s" % exp, "data.processed=%s" % processed, "data.splits=%s" % (tmp_path / "smoke"),
              "data.crop=64", "seg.runs_exp=%s" % exp, "seg.steps=2", "seg.batch_size=4", "seg.val_every=2",
              "seg.s_eval.arch=tiny", "eval.lpips=false", "eval.perturbations=%s" % specs, "--smoke"]
    run("train_seg", "--role", "s_eval", *common, env=env)
    robust = common[:-1] + ["seg.s_eval_robust={arch: tiny, seed: 3, augment: {p: 1.0, blur_sigma: [0, 2], "
                            "noise_std: [0, 0.1], p_lowres: 0.5, lowres: [1, 2]}}", "eval.segmenter=s_eval_robust",
                            "--smoke"]
    run("train_seg", "--role", "s_eval_robust", *robust, env=env)
    rob = tmp_path / "robust.json"
    run("evaluate", "--split", "val", "--references-only", "--out", str(rob), *robust, env=env)
    assert json.loads(rob.read_text())["checkpoints"]["segmenter"] == "s_eval_robust"
    out = tmp_path / "result.json"
    run("evaluate", "--split", "val", "--references-only", "--out", str(out), *common, env=env)
    result = json.loads(out.read_text())
    assert result["checkpoints"]["model"] is None and "model" not in result["per_subject"]
    assert set(result["perturbations"]["metrics"]) == {"erase", "insert", "blur2", "noise01"}
    rows = result["per_subject"]["perturb_blur2"]
    assert len(rows) == 2 and all(np.isfinite(r["psnr"]) for r in rows)
    bad = common[:-2] + ['eval.perturbations=[{name: m, kind: blur, param: 1, base: model}]', "--smoke"]
    with pytest.raises(Exception):
        run("evaluate", "--split", "val", "--references-only", "--out", str(tmp_path / "bad.json"), *bad, env=env)


def test_match_blur_reaches_the_target_sharpness():
    flair, brain, tumor = volume()
    flair = np.where(brain, flair + 0.1 * np.random.default_rng(1).standard_normal(flair.shape), flair).astype(np.float32)
    s0 = perturb.sharpness(flair, brain)
    soft = perturb.masked_blur(flair, brain, 1.5)
    target = perturb.sharpness(soft, brain)
    curve = [perturb.sharpness(perturb.masked_blur(flair, brain, x), brain) for x in (0, 0.5, 1, 2, 4, 6)]
    assert target < s0 and all(a > b for a, b in zip(curve, curve[1:]))   # monotone in sigma
    out, info = perturb.match_blur(flair, brain, target)
    assert info["matched"] == 1 and 0.5 < info["sigma"] < 3.0
    assert abs(perturb.sharpness(out, brain) - target) <= 0.005 * target
    assert np.array_equal(out[~brain], flair[~brain])
    same, info = perturb.match_blur(soft, brain, s0)    # already blurrier than the target: unchanged
    assert info["sigma"] == 0.0 and info["matched"] == 1 and np.array_equal(same, soft)
    assert perturb.hf_energy(soft, brain) < perturb.hf_energy(flair, brain)


def test_insert_ball_works_when_the_donor_has_only_a_large_lesion():
    flair, brain, tumor = volume(n=20)
    donor_tumor = np.zeros_like(tumor)
    donor_tumor[2:18, 10:30, 10:30] = True                # one big lesion (6400 voxels): `insert` finds nothing
    donor = np.where(donor_tumor, 0.7, flair).astype(np.float32)
    _, info = perturb.apply({"name": "i", "kind": "insert", "param": 3000}, flair, brain, tumor, (donor, donor_tumor), 0)
    assert info["lesion_voxels"] == 0
    recipient = np.zeros_like(tumor)
    recipient[8:12, 20:26, 20:26] = True
    out, info = perturb.apply({"name": "b", "kind": "insert_ball", "param": 4}, flair, brain, recipient,
                              (donor, donor_tumor), 0)
    assert 150 < info["lesion_voxels"] <= 4 / 3 * np.pi * 4 ** 3 + 1
    assert (np.abs(out - flair) > 0.3).sum() >= 100
    assert np.array_equal(out[~brain], flair[~brain])


def test_quality_augment_keeps_background_and_changes_brain():
    import torch
    from t2flair.train_seg import quality_augment
    flair, brain, _ = volume(n=4)
    x = torch.from_numpy(flair[:, None])
    b = torch.from_numpy(brain[:, None])
    aug = {"p": 1.0, "blur_sigma": [1, 2], "noise_std": [0.05, 0.1], "gamma": [0.7, 1.5], "scale": [0.9, 1.1],
           "shift": [-0.1, 0.1], "p_lowres": 1.0, "lowres": [1.5, 2]}
    out = quality_augment(x, b, aug, generator=torch.Generator().manual_seed(0))
    assert out.shape == x.shape and torch.isfinite(out).all() and out.abs().max() <= 1
    assert torch.equal(out[~b], x[~b])
    assert (out[b] - x[b]).abs().mean() > 0.01
