"""Reader study scripts (card 2026-11-30-reader-study): page build -> simulated answers -> analysis."""
import importlib.util
import json
from pathlib import Path

import numpy as np

HERE = Path(__file__).resolve().parents[1] / "experiments" / "2026-11-30-reader-study"


def load(name):
    spec = importlib.util.spec_from_file_location("reader_" + name, HERE / (name + ".py"))
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    return mod


def slices(tmp_path, n_subjects=6):
    rng = np.random.default_rng(0)
    arrays, meta = {}, []
    yy, xx = np.mgrid[:64, :64]
    for i in range(n_subjects):
        for rule in ("max", "rand"):
            sid = "s%03d" % len(meta)
            brain = (yy - 32) ** 2 + (xx - 32) ** 2 < 26 ** 2
            gt = (yy - 30) ** 2 + (xx - 36) ** 2 < 6 ** 2
            real = np.where(brain, np.where(gt, 0.8, -0.2), -1.0) + 0.02 * rng.standard_normal((64, 64))
            arrays.update({sid + "/real": real, sid + "/gt": gt, sid + "/brain": brain, sid + "/seg_real": gt})
            for m, blur in (("unet", 1.5), ("f0", 0.3), ("f1", 0.3)):
                from scipy import ndimage
                arrays["%s/%s" % (sid, m)] = ndimage.gaussian_filter(real, blur)
                arrays["%s/seg_%s" % (sid, m)] = gt if m != "f0" else gt & (xx < 36)   # F0 misses half the lesion
            meta.append({"sid": sid, "subject": "BraTS2021_%05d" % i, "z": 70 + 7 * (rule == "rand"), "rule": rule})
    path = tmp_path / "slices.npz"
    np.savez_compressed(path, **arrays)
    path.with_suffix(".json").write_text(json.dumps(meta))
    return path


def test_page_and_analysis_recover_a_known_preference(tmp_path):
    page, analyze = load("make_page"), load("analyze")
    path = slices(tmp_path)
    images, trials, key = page.build(page.load_slices(path), seed=0, n_catch=3)
    assert len([t for t in trials if t["task"] == "pair"]) == 12 * 3
    assert len([t for t in trials if t["task"] == "diff"]) == 6 * 3 + 3
    page_json = json.dumps({"trials": trials, "ids": list(images)})
    for word in ("unet", "f0", "f1", "real", "_key", "subject"):  # blinded page: nothing names a method or subject
        assert word not in page_json
    answers = {}
    for t in trials:  # simulated rater: always prefers F1, then F0, then UNet-L1; flags missing on F0
        k = key[t["id"]]
        if k["task"] == "pair":
            rank = {"f1": 2, "f0": 1, "unet": 0}
            answers[t["id"]] = {"choice": "left" if rank[k["left"]] > rank[k["right"]] else "right"}
        else:
            answers[t["id"]] = {"missing": k["cand"] == "f0", "extra": False, "sharp": 2 if k["cand"] == "unet" else 4}
    m = analyze.analyze({"answers": answers}, {"trials": key}, path)
    p = m["primary_f1_over_f0"]
    assert p["value"] == 1.0 and p["decided"] == 12 and p["ties"] == 0 and p["sign_test_p"] < 0.001
    assert m["f0_over_unet"]["value"] == 1.0
    assert m["per_method"]["unet"]["sharpness"]["mean"] == 2 and m["sharpness_diff"]["f1-unet"]["mean"] == 2
    assert m["per_method"]["f0"]["missing_rate"]["value"] == 1.0 and m["catch_false_alarm"]["rate"] == 0.0
    assert m["agreement_with_s_eval"]["missing"]["agree"] == 1.0
    out = tmp_path / "page.html"
    out.write_text(page.TEMPLATE.replace("__DATA__", json.dumps({"study": "x", "version": "t", "images": images,
                                                                 "trials": trials})))
    assert out.stat().st_size > 10000


def test_export_pick_skips_pilot_slices():
    export = load("export")
    z = np.arange(60, 80)
    area = np.zeros(20)
    area[14] = 900   # z 74: largest, but a pilot slice
    area[10] = 800   # z 70
    area[2:6] = 100  # z 62-65
    k_max, k_rand = export.pick("BraTS2021_01125", z, area, {("BraTS2021_01125", 74)})
    assert z[k_max] == 70 and k_rand is not None and abs(z[k_rand] - 70) >= 5 and area[k_rand] >= 50
    again = export.pick("BraTS2021_01125", z, area, {("BraTS2021_01125", 74)})
    assert again == (k_max, k_rand)  # deterministic
