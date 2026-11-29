"""Known-answer perturbations of a FLAIR image (analysis card 2026-11-29-metric-sensitivity).

The image is the real FLAIR (evaluator validity) or a model output (metric sensitivity); eval.perturbations
entries are {name, kind, param, base: real | model}. Each function takes the kept slices of one subject as
(N, H, W) float arrays in [-1, 1] plus boolean brain and
tumor masks, and returns (perturbed_flair, info). The ground-truth tumor mask is never changed, so an erased
lesion must show up as a missed lesion and an inserted one as an invented lesion. Everything is deterministic
given the rng. Kinds:
  erase   remove the smallest GT lesion component (>= min_voxels): fill dilate(component, 2) with the median of a
          ring of non-tumor brain around it plus smoothed noise of the ring's spread, blended with a soft edge
  insert  paste the smallest donor lesion (<= param voxels) with its FLAIR intensities into non-tumor brain,
          at least 10 voxels away from the recipient's tumor, blended with a soft edge
  blur    in-plane Gaussian blur with sigma = param pixels inside the brain
  noise   Gaussian noise with std = param (intensity units of [-1, 1]) inside the brain
"""
import numpy as np
from scipy import ndimage

from .metrics import _ball, _components


def _soft(mask, sigma=1.0):
    """Soft edge for blending: a mask smoothed in-plane only (slices are not resampled)."""
    return np.clip(ndimage.gaussian_filter(mask.astype(np.float32), sigma=(0, sigma, sigma)), 0.0, 1.0) * \
        ndimage.binary_dilation(mask, iterations=2)


def _keep_brain(new, flair, brain):
    return np.where(brain, np.clip(new, -1.0, 1.0), flair).astype(np.float32)


def erase(flair, brain, tumor, rng, min_voxels=50):
    labels, index, sizes = _components(tumor)
    ok = index[sizes >= min_voxels]
    if ok.size == 0:
        return flair.copy(), {"changed_voxels": 0, "lesion_voxels": 0}
    comp = labels == ok[np.argmin(sizes[sizes >= min_voxels])]
    region = ndimage.binary_dilation(comp, structure=_ball(2)) & brain
    ring = ndimage.binary_dilation(region, structure=_ball(6)) & brain & ~ndimage.binary_dilation(tumor, structure=_ball(2))
    if ring.sum() < 20:
        ring = brain & ~ndimage.binary_dilation(tumor, structure=_ball(2))
    values = flair[ring]
    texture = ndimage.gaussian_filter(rng.standard_normal(flair.shape).astype(np.float32), sigma=(0, 1, 1))
    texture *= values.std() / max(float(texture.std()), 1e-6)
    fill = np.median(values) + texture
    alpha = _soft(region)
    out = _keep_brain(alpha * fill + (1 - alpha) * flair, flair, brain)
    return out, {"changed_voxels": int((np.abs(out - flair) > 1e-4).sum()), "lesion_voxels": int(comp.sum())}


def insert(flair, brain, tumor, donor_flair, donor_tumor, rng, max_voxels=3000, tries=2000):
    labels, index, sizes = _components(donor_tumor)
    ok = index[(sizes >= 50) & (sizes <= max_voxels)]
    if ok.size == 0:
        return flair.copy(), {"changed_voxels": 0, "lesion_voxels": 0}
    comp = labels == ok[np.argmin(sizes[np.isin(index, ok)])]
    zs, ys, xs = np.nonzero(comp)
    box = (slice(zs.min(), zs.max() + 1), slice(ys.min(), ys.max() + 1), slice(xs.min(), xs.max() + 1))
    patch_mask, patch_vals = comp[box], donor_flair[box]
    dz, dy, dx = patch_mask.shape
    allowed = ndimage.binary_erosion(brain, structure=_ball(2)) & ~ndimage.binary_dilation(tumor, structure=_ball(10))
    n, h, w = flair.shape
    if dz > n or dy > h or dx > w:
        return flair.copy(), {"changed_voxels": 0, "lesion_voxels": 0}
    for _ in range(tries):
        z0, y0, x0 = rng.integers(0, n - dz + 1), rng.integers(0, h - dy + 1), rng.integers(0, w - dx + 1)
        target = (slice(z0, z0 + dz), slice(y0, y0 + dy), slice(x0, x0 + dx))
        if allowed[target][patch_mask].all():
            placed = np.zeros_like(brain)
            placed[target] = patch_mask
            values = np.zeros_like(flair)
            values[target] = patch_vals
            alpha = _soft(placed)
            alpha[~ndimage.binary_dilation(placed, iterations=2)] = 0
            # the donor's own surroundings are not pasted: outside the lesion the soft edge blends towards the
            # recipient, and inside it the donor intensities are kept
            src = np.where(placed, values, flair)
            out = _keep_brain(alpha * src + (1 - alpha) * flair, flair, brain)
            return out, {"changed_voxels": int((np.abs(out - flair) > 1e-4).sum()), "lesion_voxels": int(placed.sum())}
    return flair.copy(), {"changed_voxels": 0, "lesion_voxels": 0}


def blur(flair, brain, sigma):
    out = _keep_brain(ndimage.gaussian_filter(flair, sigma=(0, sigma, sigma)), flair, brain)
    return out, {"changed_voxels": int((np.abs(out - flair) > 1e-4).sum()), "lesion_voxels": 0}


def noise(flair, brain, std, rng):
    out = _keep_brain(flair + std * rng.standard_normal(flair.shape).astype(np.float32), flair, brain)
    return out, {"changed_voxels": int((np.abs(out - flair) > 1e-4).sum()), "lesion_voxels": 0}


def apply(spec, flair, brain, tumor, donor, seed):
    """spec: {name, kind, param}; donor: (flair, tumor) of another subject, used by insert only."""
    rng = np.random.default_rng(seed)
    kind, param = spec["kind"], spec.get("param")
    if kind == "erase":
        return erase(flair, brain, tumor, rng, min_voxels=int(param or 50))
    if kind == "insert":
        return insert(flair, brain, tumor, donor[0], donor[1], rng, max_voxels=int(param or 3000))
    if kind == "blur":
        return blur(flair, brain, float(param))
    if kind == "noise":
        return noise(flair, brain, float(param), rng)
    raise ValueError("unknown perturbation kind %s" % kind)
