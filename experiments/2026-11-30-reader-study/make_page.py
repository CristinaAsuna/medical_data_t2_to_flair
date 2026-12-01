"""Build the blinded reader-study page (card experiments/2026-11-30-reader-study) from exported slices.

    python experiments/2026-11-30-reader-study/make_page.py --slices scratch/reader_study/slices.npz \
        --out scratch/reader_study/reader.html            # formal study (seed 0)
    python experiments/2026-11-30-reader-study/make_page.py --pilot scratch/reader_study/pilot_source.npz \
        --out scratch/reader_study/pilot.html             # UI test on the paper's qualitative slices; answers discarded

Slices file: for each slice id s, arrays s/real, s/gt, s/brain and one array per method (s/unet, s/f0, s/f1), all
(H, W) with intensities in [-1, 1]; plus slices.json next to it ([{sid, subject, z, rule}]). Output: one
self-contained HTML (images embedded) and <out>.key.json, which maps the anonymous trial ids to methods and is never
shown to the rater. Only numpy, matplotlib and the standard library are needed.

Tasks (fixed here, see the card):
  pair   reference (real FLAIR) on top, two outputs below in random left/right order; which is closer to the
         reference, especially inside the box? left / about the same / right. Every slice x every method pair.
  diff   reference left, one output right: compared with the reference, is a bright area clearly missing inside the
         box? is there a bright spot that the reference does not have? sharpness 1-5. Only the "max" slices, every
         method, plus catch trials where the output is the real FLAIR itself (false-alarm baseline).
The box is the bounding box of the ground-truth tumor on that slice, padded by 6 pixels, drawn as an overlay.
"""
import argparse
import base64
import io
import json
from pathlib import Path

import numpy as np

METHODS = ("unet", "f0", "f1")
PAIRS = (("unet", "f0"), ("unet", "f1"), ("f0", "f1"))
N_CATCH = 10
STUDY = "2026-11-30-reader-study"


def crop_box(brain, pad=6):
    ys, xs = np.nonzero(brain)
    cy, cx = (ys.min() + ys.max()) / 2, (xs.min() + xs.max()) / 2
    half = max(ys.max() - ys.min(), xs.max() - xs.min()) / 2 + pad
    size = min(int(round(2 * half)), brain.shape[0], brain.shape[1])
    y0 = int(max(0, min(round(cy - half), brain.shape[0] - size)))
    x0 = int(max(0, min(round(cx - half), brain.shape[1] - size)))
    return y0, x0, size


def lesion_box(gt, crop, pad=6):
    """GT bounding box inside the crop, as fractions of the crop size (top, left, height, width)."""
    y0, x0, size = crop
    ys, xs = np.nonzero(gt[y0:y0 + size, x0:x0 + size])
    if ys.size == 0:
        return None
    top, left = max(0, ys.min() - pad), max(0, xs.min() - pad)
    bottom, right = min(size, ys.max() + 1 + pad), min(size, xs.max() + 1 + pad)
    return [top / size, left / size, (bottom - top) / size, (right - left) / size]


def png(image, crop):
    import matplotlib.pyplot as plt
    y0, x0, size = crop
    buf = io.BytesIO()
    plt.imsave(buf, np.asarray(image, dtype=np.float32)[y0:y0 + size, x0:x0 + size], cmap="gray", vmin=-1, vmax=1,
               format="png")
    return "data:image/png;base64," + base64.b64encode(buf.getvalue()).decode()


def load_slices(path):
    d = np.load(path)
    meta = json.loads(Path(path).with_suffix(".json").read_text())
    return [(m, {k: d["%s/%s" % (m["sid"], k)] for k in ("real", "gt", "brain") + METHODS}) for m in meta]


def load_pilot(path):
    """The paper's qualitative slices (paper/figures/make_qualitative.py): pred0 UNet-L1, pred3 F0, pred4 F1@50k."""
    d = np.load(path)
    sel = json.loads((Path(__file__).resolve().parents[2] / "paper/data/qualitative_selection.json").read_text())
    out = []
    for s in sel:
        t = s["tag"]
        out.append(({"sid": "p" + t, "subject": s["subject"], "z": s["z"], "rule": "max"},
                    {"real": d[t + "/real"], "gt": d[t + "/gt"], "brain": d[t + "/brain"], "unet": d[t + "/pred0"],
                     "f0": d[t + "/pred3"], "f1": d[t + "/pred4"]}))
    return out


def orient(a):
    """Display orientation of the paper figures (make_qualitative.py: transpose, origin lower) = rot90."""
    return np.rot90(np.asarray(a))


def build(slices, seed=0, n_catch=N_CATCH):
    rng = np.random.default_rng(seed)
    images, key, pair_trials, diff_trials = {}, {}, [], []
    for meta, arr in slices:
        arr = {k: orient(v) for k, v in arr.items()}
        crop = crop_box(arr["brain"] > 0)
        box = lesion_box(arr["gt"] > 0, crop)
        sid = meta["sid"]
        for name in ("real",) + METHODS:
            images["%s_%s" % (sid, name)] = png(arr[name], crop)
        for a, b in PAIRS:
            left, right = (a, b) if rng.random() < 0.5 else (b, a)
            pair_trials.append({"task": "pair", "ref": sid + "_real", "left": "%s_%s" % (sid, left),
                                "right": "%s_%s" % (sid, right), "box": box,
                                "_key": {"slice": meta, "left": left, "right": right}})
        if meta.get("rule") == "max":
            for m in METHODS:
                diff_trials.append({"task": "diff", "ref": sid + "_real", "cand": "%s_%s" % (sid, m), "box": box,
                                    "_key": {"slice": meta, "cand": m}})
    max_slices = [(m, a) for m, a in slices if m.get("rule") == "max"]
    for i in rng.choice(len(max_slices), size=min(n_catch, len(max_slices)), replace=False):
        meta = max_slices[int(i)][0]
        box = next(t["box"] for t in diff_trials if t["_key"]["slice"]["sid"] == meta["sid"])
        diff_trials.append({"task": "diff", "ref": meta["sid"] + "_real", "cand": meta["sid"] + "_real", "box": box,
                            "_key": {"slice": meta, "cand": "real"}})
    trials = []
    for block in (pair_trials, diff_trials):
        for j in rng.permutation(len(block)):
            trials.append(block[int(j)])
    # blind the page: image ids are random tokens, so neither the ids nor the order reveal the method
    names = sorted(images)
    token = {name: "i%04d" % j for name, j in zip(names, rng.permutation(len(names)))}
    images = {token[name]: data for name, data in images.items()}
    page_trials = []
    for n, t in enumerate(trials):
        tid = "t%03d" % n
        key[tid] = {"task": t["task"], **t.pop("_key")}
        page_trials.append({"id": tid, **{k: (token[v] if k in ("ref", "left", "right", "cand") else v)
                                          for k, v in t.items()}})
    images = dict(sorted(images.items()))
    return images, page_trials, key


def main():
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    src = parser.add_mutually_exclusive_group(required=True)
    src.add_argument("--slices")
    src.add_argument("--pilot")
    parser.add_argument("--out", required=True)
    parser.add_argument("--seed", type=int, default=0)
    args = parser.parse_args()
    slices = load_pilot(args.pilot) if args.pilot else load_slices(args.slices)
    images, trials, key = build(slices, seed=args.seed, n_catch=1 if args.pilot else N_CATCH)
    version = "pilot" if args.pilot else "formal-seed%d" % args.seed
    html = TEMPLATE.replace("__DATA__", json.dumps({"study": STUDY, "version": version, "images": images,
                                                   "trials": trials}))
    out = Path(args.out)
    out.parent.mkdir(parents=True, exist_ok=True)
    out.write_text(html)
    out.with_suffix(".key.json").write_text(json.dumps({"study": STUDY, "version": version, "seed": args.seed,
                                                       "trials": key}, indent=1))
    print("wrote %s (%d trials: %d pair, %d diff) and %s" % (
        out, len(trials), sum(t["task"] == "pair" for t in trials), sum(t["task"] == "diff" for t in trials),
        out.with_suffix(".key.json")))


TEMPLATE = r"""<!doctype html>
<html lang="zh-CN"><head><meta charset="utf-8"><meta name="viewport" content="width=device-width, initial-scale=1">
<title>Reader Study</title>
<style>
:root { --bg:#111317; --panel:#1b1e24; --text:#e8e8ea; --muted:#9aa0aa; --accent:#f2c14e; --btn:#2a2f38; --btn-on:#3d6fd6; }
* { box-sizing:border-box; }
body { margin:0; background:var(--bg); color:var(--text); font:15px/1.5 -apple-system, "PingFang SC", "Noto Sans SC", sans-serif; }
main { max-width:980px; margin:0 auto; padding:16px; }
header { display:flex; justify-content:space-between; align-items:center; gap:12px; flex-wrap:wrap; margin-bottom:12px; }
.progress { color:var(--muted); font-variant-numeric:tabular-nums; }
.bar { height:4px; background:var(--btn); border-radius:2px; overflow:hidden; margin-bottom:16px; }
.bar > div { height:100%; background:var(--btn-on); width:0; }
.panel { background:var(--panel); border-radius:10px; padding:16px; }
.row { display:flex; gap:12px; justify-content:center; flex-wrap:wrap; }
figure { margin:0; text-align:center; }
figcaption { color:var(--muted); font-size:13px; margin-top:4px; }
.img { position:relative; width:min(44vw, 340px); aspect-ratio:1; background:#000; }
.img img { width:100%; height:100%; display:block; }
.img .box { position:absolute; border:1.5px solid var(--accent); pointer-events:none; }
.trio .img { width:min(28vw, 300px); }
.q { margin:16px 0 0; text-align:center; }
.q p { margin:0 0 8px; }
button { background:var(--btn); color:var(--text); border:1px solid #3a404b; border-radius:8px; padding:10px 18px;
  font:inherit; cursor:pointer; min-width:96px; }
button:hover { border-color:#5a6270; }
button.on { background:var(--btn-on); border-color:var(--btn-on); }
button:disabled { opacity:.4; cursor:default; }
.opts { display:flex; gap:8px; justify-content:center; flex-wrap:wrap; }
.nav { display:flex; justify-content:space-between; margin-top:16px; gap:8px; flex-wrap:wrap; }
.intro h2 { margin-top:0; } .intro li { margin:6px 0; } .muted { color:var(--muted); }
input { background:var(--btn); color:var(--text); border:1px solid #3a404b; border-radius:8px; padding:8px 10px; font:inherit; }
kbd { background:var(--btn); border-radius:4px; padding:1px 6px; font-size:12px; }
</style></head>
<body><main>
<header><strong>盲评 · <span id="ver"></span></strong><span class="progress" id="prog"></span></header>
<div class="bar"><div id="bar"></div></div>
<div class="panel" id="view"></div>
</main>
<script>
const DATA = __DATA__;
const STORE = "reader-" + DATA.study + "-" + DATA.version;
let state = { rater: "", started: null, answers: {}, i: -1 };
try { const s = JSON.parse(localStorage.getItem(STORE) || "null"); if (s) state = s; } catch (e) {}
const save = () => { try { localStorage.setItem(STORE, JSON.stringify(state)); } catch (e) {} };
const T = DATA.trials, N = T.length;
let shownAt = performance.now();
document.getElementById("ver").textContent = DATA.version;

function img(id, box, cls) {
  const b = box ? `<div class="box" style="top:${box[0]*100}%;left:${box[1]*100}%;height:${box[2]*100}%;width:${box[3]*100}%"></div>` : "";
  return `<div class="img ${cls||""}"><img src="${DATA.images[id]}" alt="">${b}</div>`;
}
function progress() {
  const done = Object.keys(state.answers).length;
  document.getElementById("prog").textContent = `${Math.max(state.i + 1, 0)} / ${N}（已答 ${done}）`;
  document.getElementById("bar").style.width = (100 * done / N) + "%";
}
function intro() {
  const nPair = T.filter(t => t.task === "pair").length, nDiff = N - nPair;
  return `<div class="intro"><h2>说明</h2><ul>
  <li>共 ${N} 题，分两部分：<b>比较</b> ${nPair} 题、<b>找不同</b> ${nDiff} 题。进度自动保存在本浏览器，可随时关闭再回来。</li>
  <li>每题都有一张<b>参照图（真实 FLAIR）</b>，其余图片是不同方法生成的，不标方法名，顺序和左右随机。</li>
  <li>黄色框标出肿瘤所在区域，请重点看框内和框附近。FLAIR 上病灶表现为<b>亮区</b>。不需要医学知识，只比较亮暗、形状和清晰度。</li>
  <li>凭第一印象作答，每题几秒钟即可；不要回头对照之前的题目。</li></ul>
  <p>评分人代号：<input id="rater" value="${state.rater}" placeholder="例如 R1"></p>
  <div class="nav"><span></span><button onclick="start()">开始</button></div></div>`;
}
function start() {
  state.rater = document.getElementById("rater").value.trim() || "R1";
  if (!state.started) state.started = new Date().toISOString();
  state.i = 0; save(); render();
}
function pairView(t, a) {
  const pick = v => `<button class="${a && a.choice === v ? "on" : ""}" onclick="answer({choice:'${v}'}, true)">${{left:"左边更像",same:"差不多",right:"右边更像"}[v]}</button>`;
  return `<div class="row trio"><figure>${img(t.left, t.box)}<figcaption>左</figcaption></figure>
  <figure>${img(t.ref, t.box)}<figcaption><b>参照：真实 FLAIR</b></figcaption></figure>
  <figure>${img(t.right, t.box)}<figcaption>右</figcaption></figure></div>
  <div class="q"><p>哪张更接近参照，尤其是框内？ <span class="muted">键盘 <kbd>←</kbd> <kbd>↓</kbd> <kbd>→</kbd></span></p>
  <div class="opts">${pick("left")}${pick("same")}${pick("right")}</div></div>`;
}
function diffView(t, a) {
  a = a || {};
  const yn = (k, v, label) => `<button class="${a[k] === v ? "on" : ""}" onclick="answer({${k}:${v}})">${label}</button>`;
  const sharp = [1,2,3,4,5].map(v => `<button class="${a.sharp === v ? "on" : ""}" style="min-width:52px" onclick="answer({sharp:${v}})">${v}</button>`).join("");
  return `<div class="row"><figure>${img(t.ref, t.box)}<figcaption>参照：真实 FLAIR</figcaption></figure>
  <figure>${img(t.cand, t.box)}<figcaption>待评图</figcaption></figure></div>
  <div class="q"><p>1. 和参照比，<b>框内</b>是否明显<b>缺少</b>一块亮区？</p><div class="opts">${yn("missing", true, "有缺少")}${yn("missing", false, "没有")}</div></div>
  <div class="q"><p>2. 待评图上是否有<b>参照里没有</b>的亮斑（框内框外都算）？</p><div class="opts">${yn("extra", true, "有多出")}${yn("extra", false, "没有")}</div></div>
  <div class="q"><p>3. 待评图的清晰度（1 很模糊 … 5 和参照一样清晰）</p><div class="opts">${sharp}</div></div>`;
}
function complete(t, a) { return a && (t.task === "pair" ? !!a.choice : (a.missing !== undefined && a.extra !== undefined && a.sharp !== undefined)); }
function render() {
  progress();
  const v = document.getElementById("view");
  if (state.i < 0) { v.innerHTML = intro(); return; }
  if (state.i >= N) { v.innerHTML = finish(); return; }
  const t = T[state.i], a = state.answers[t.id];
  const first = state.i === 0 || T[state.i - 1].task !== t.task;
  const head = first ? `<p class="muted" style="margin-top:0">${t.task === "pair" ? "第一部分：比较。" : "第二部分：找不同。三个问题都答完才能进入下一题。"}</p>` : "";
  v.innerHTML = head + (t.task === "pair" ? pairView(t, a) : diffView(t, a)) +
    `<div class="nav"><button onclick="go(-1)" ${state.i === 0 ? "disabled" : ""}>上一题</button>
     <button onclick="download()">下载答案</button>
     <button onclick="go(1)" ${complete(t, a) ? "" : "disabled"}>下一题</button></div>`;
  shownAt = performance.now();
}
function answer(part, advance) {
  const t = T[state.i];
  const a = Object.assign({}, state.answers[t.id] || {}, part);
  a.rt_ms = Math.round(performance.now() - shownAt) + (state.answers[t.id] ? state.answers[t.id].rt_ms || 0 : 0);
  state.answers[t.id] = a; save();
  if (advance && complete(t, a)) { state.i++; save(); }
  render();
}
function go(d) { state.i = Math.min(Math.max(state.i + d, 0), N); save(); render(); }
function finish() {
  const done = Object.keys(state.answers).length;
  return `<div class="intro"><h2>完成</h2><p>已答 ${done} / ${N} 题。请点下面的按钮下载答案文件，原样发回。</p>
  <div class="nav"><button onclick="go(-1)">返回上一题</button><button onclick="download()">下载答案</button></div></div>`;
}
function download() {
  const out = { study: DATA.study, version: DATA.version, rater: state.rater, started: state.started,
                finished: new Date().toISOString(), n_trials: N, answers: state.answers };
  const blob = new Blob([JSON.stringify(out, null, 1)], { type: "application/json" });
  const url = URL.createObjectURL(blob);
  const el = document.createElement("a");
  el.href = url; el.download = `reader_${DATA.version}_${state.rater || "R1"}.json`; el.click();
  setTimeout(() => URL.revokeObjectURL(url), 1000);
}
document.addEventListener("keydown", e => {
  if (state.i < 0 || state.i >= N || T[state.i].task !== "pair") return;
  const m = { ArrowLeft: "left", ArrowDown: "same", ArrowRight: "right" }[e.key];
  if (m) { e.preventDefault(); answer({ choice: m }, true); }
});
render();
</script></body></html>
"""

if __name__ == "__main__":
    main()
