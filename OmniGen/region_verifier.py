"""Region-level symbolic verifier for generated images.

Adapted from *OmniVerifier-M1: Multimodal Meta-Verifier with Explicit
Structured Recalibration* (https://arxiv.org/abs/2605.28805v1).

The paper's central finding is that **symbolic** verifier outputs (e.g.
bounding boxes that localize errors) are a stronger meta-verification
signal than free-form textual rationales, because they enable cheap,
rule-based rewards instead of relying on a model-based judge. The full
method trains a multimodal verifier with reinforcement learning, which is
out of scope for this inference-only repository.

This module ports the *interpretation* layer of that idea into a
lightweight, dependency-free heuristic: it scans a generated image,
flags suspect grid cells with cheap statistical rules, merges them into
symbolic bounding boxes, and emits a binary verdict plus per-region
rationales. The bounding-box report is exactly the kind of structured
signal the paper argues for, and it can drive a region-level
recalibration / regeneration loop around ``OmniGenPipeline`` output.

What is implemented here vs. the paper:
  * implemented: symbolic (bounding-box) error localization, rule-based
    scoring + binary verdict over real pipeline output.
  * not implemented: the trained neural verifier, decoupled RL reward
    optimization, and the M1-TTS agentic self-correction policy.
"""

from typing import Dict, List, Union

import numpy as np

try:  # PIL is a hard repo dependency; import defensively for type checks.
    from PIL import Image
except Exception:  # pragma: no cover - PIL is always present at runtime
    Image = None


# Reasons attached to a flagged region. Ordered by reporting priority.
REASON_CLIPPED = "clipped_region"      # mostly pure black / white -> blown exposure or missing content
REASON_FLAT = "flat_region"            # near-constant patch -> dropped / undrawn object
REASON_NOISY = "noisy_region"          # high-frequency speckle -> texture artifact / distortion


def _to_gray_array(image: Union["Image.Image", np.ndarray]) -> np.ndarray:
    """Return an (H, W) float32 luminance array in [0, 255]."""
    if Image is not None and isinstance(image, Image.Image):
        arr = np.asarray(image.convert("RGB"), dtype=np.float32)
    else:
        arr = np.asarray(image, dtype=np.float32)
        if arr.ndim == 2:
            arr = arr[..., None].repeat(3, axis=-1)
        # Accept float images in [0, 1] (e.g. a detached torch "pt" frame).
        if arr.max() <= 1.0 + 1e-6:
            arr = arr * 255.0
    if arr.ndim == 3:
        arr = arr[..., :3]
        gray = 0.299 * arr[..., 0] + 0.587 * arr[..., 1] + 0.114 * arr[..., 2]
    else:
        gray = arr
    return gray.astype(np.float32)


def _cell_metrics(cell: np.ndarray) -> Dict[str, float]:
    """Cheap per-cell statistics used by the rule-based checks."""
    clip_frac = float(np.mean((cell <= 2.0) | (cell >= 253.0)))
    var = float(np.var(cell))
    if cell.shape[0] > 1 and cell.shape[1] > 1:
        gy = np.abs(np.diff(cell, axis=0)).mean()
        gx = np.abs(np.diff(cell, axis=1)).mean()
        grad = float((gx + gy) / 2.0)
    else:
        grad = 0.0
    return {"clip_frac": clip_frac, "var": var, "grad": grad}


def _classify_cell(m: Dict[str, float], blank_var_thresh: float,
                   clip_frac_thresh: float, noise_grad_thresh: float):
    """Return (reason, severity) for a cell, or (None, 0.0) if it looks clean."""
    if m["clip_frac"] >= clip_frac_thresh:
        return REASON_CLIPPED, min(1.0, m["clip_frac"])
    if m["var"] <= blank_var_thresh:
        sev = (blank_var_thresh - m["var"]) / max(blank_var_thresh, 1e-6)
        return REASON_FLAT, float(min(1.0, max(0.0, sev)))
    if m["grad"] >= noise_grad_thresh:
        sev = (m["grad"] - noise_grad_thresh) / max(noise_grad_thresh, 1e-6)
        return REASON_NOISY, float(min(1.0, max(0.0, sev)))
    return None, 0.0


def _merge_components(flagged: List[List[bool]]) -> List[List[tuple]]:
    """4-connectivity connected components over the flagged grid.

    Returns a list of components, each a list of (row, col) cell indices.
    """
    gh, gw = len(flagged), len(flagged[0]) if flagged else 0
    seen = [[False] * gw for _ in range(gh)]
    components: List[List[tuple]] = []
    for r in range(gh):
        for c in range(gw):
            if not flagged[r][c] or seen[r][c]:
                continue
            stack, comp = [(r, c)], []
            seen[r][c] = True
            while stack:
                cr, cc = stack.pop()
                comp.append((cr, cc))
                for dr, dc in ((1, 0), (-1, 0), (0, 1), (0, -1)):
                    nr, nc = cr + dr, cc + dc
                    if 0 <= nr < gh and 0 <= nc < gw and flagged[nr][nc] and not seen[nr][nc]:
                        seen[nr][nc] = True
                        stack.append((nr, nc))
            components.append(comp)
    return components


def verify_image(image: Union["Image.Image", np.ndarray],
                 grid_size: int = 8,
                 blank_var_thresh: float = 6.0,
                 clip_frac_thresh: float = 0.6,
                 noise_grad_thresh: float = 55.0,
                 pass_threshold: float = 0.85) -> Dict:
    """Symbolically verify a single generated image.

    Returns a report dict::

        {
          "passed": bool,            # verdict (score >= pass_threshold)
          "score": float,            # 1.0 - severity-weighted flagged area
          "regions": [               # symbolic error localization
              {"box": [x0, y0, x1, y1], "reason": str, "severity": float},
              ...
          ],
          "num_regions": int,
          "image_size": [width, height],
        }
    """
    gray = _to_gray_array(image)
    h, w = gray.shape
    grid_size = max(1, int(grid_size))
    gh = min(grid_size, h)
    gw = min(grid_size, w)

    ys = [int(round(i * h / gh)) for i in range(gh + 1)]
    xs = [int(round(j * w / gw)) for j in range(gw + 1)]

    flagged = [[False] * gw for _ in range(gh)]
    info = [[None] * gw for _ in range(gh)]
    for r in range(gh):
        for c in range(gw):
            cell = gray[ys[r]:ys[r + 1], xs[c]:xs[c + 1]]
            if cell.size == 0:
                continue
            reason, severity = _classify_cell(
                _cell_metrics(cell), blank_var_thresh, clip_frac_thresh, noise_grad_thresh
            )
            if reason is not None:
                flagged[r][c] = True
                info[r][c] = (reason, severity)

    total_area = float(h * w)
    penalty = 0.0
    regions: List[Dict] = []
    for comp in _merge_components(flagged):
        rmin = min(p[0] for p in comp)
        rmax = max(p[0] for p in comp)
        cmin = min(p[1] for p in comp)
        cmax = max(p[1] for p in comp)
        box = [xs[cmin], ys[rmin], xs[cmax + 1], ys[rmax + 1]]
        # Reason = the most severe cell's reason; severity = max severity.
        best = max((info[r][c] for (r, c) in comp), key=lambda t: t[1])
        regions.append({"box": box, "reason": best[0], "severity": round(best[1], 4)})
        for (r, c) in comp:
            cell_area = (ys[r + 1] - ys[r]) * (xs[c + 1] - xs[c])
            penalty += (cell_area / total_area) * info[r][c][1]

    score = float(max(0.0, 1.0 - penalty))
    return {
        "passed": bool(score >= pass_threshold),
        "score": round(score, 4),
        "regions": regions,
        "num_regions": len(regions),
        "image_size": [w, h],
    }


def verify_images(images, **kwargs) -> List[Dict]:
    """Verify a list of generated images; returns one report per image."""
    if images is None:
        return []
    return [verify_image(img, **kwargs) for img in images]


def summarize_reports(reports: List[Dict]) -> Dict:
    """Aggregate verdicts across a batch into a single summary."""
    n = len(reports)
    flagged = [r for r in reports if not r["passed"]]
    mean_score = float(np.mean([r["score"] for r in reports])) if n else 1.0
    return {
        "num_images": n,
        "num_flagged": len(flagged),
        "mean_score": round(mean_score, 4),
        "flagged_indices": [i for i, r in enumerate(reports) if not r["passed"]],
    }
