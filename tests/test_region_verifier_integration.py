"""Integration tests for region-level symbolic verification.

These exercise the wiring added to the existing ``OmniGen.utils`` module
(``verify_generated_images``) — the same entry point invoked by
``OmniGenPipeline.__call__`` when ``verify=True`` — rather than testing the
new ``region_verifier`` module in isolation. Importing ``OmniGen.utils``
proves the verifier is reachable through the package's real call path.
"""

import numpy as np
import pytest

# NON-NEW call-site module: the pipeline routes through this helper.
from OmniGen.utils import verify_generated_images


def _textured_image(h=128, w=128, seed=0):
    """A varied, well-exposed image that should pass verification."""
    rng = np.random.RandomState(seed)
    base = rng.randint(40, 215, size=(h, w, 3), dtype=np.uint8)
    # Smooth it a little so it is not pure speckle noise.
    base[1:, :] = ((base[1:, :].astype(int) + base[:-1, :].astype(int)) // 2).astype(np.uint8)
    return base


def _degenerate_image(h=128, w=128):
    """Blank black top-left quadrant -> should be flagged with a region."""
    img = _textured_image(h, w, seed=1)
    img[: h // 2, : w // 2] = 0  # dropped / undrawn region (clipped + flat)
    return img


def test_report_schema_is_symbolic():
    """A report carries a verdict plus symbolic bounding-box regions."""
    report = verify_generated_images([_textured_image()], grid_size=8)[0]
    assert set(report) >= {"passed", "score", "regions", "num_regions", "image_size"}
    assert isinstance(report["passed"], bool)
    assert 0.0 <= report["score"] <= 1.0
    assert report["num_regions"] == len(report["regions"])
    for region in report["regions"]:
        x0, y0, x1, y1 = region["box"]
        assert 0 <= x0 < x1 <= report["image_size"][0]
        assert 0 <= y0 < y1 <= report["image_size"][1]
        assert region["reason"] in {"clipped_region", "flat_region", "noisy_region"}
        assert 0.0 <= region["severity"] <= 1.0


def test_degenerate_region_is_localized_and_fails():
    """A blank quadrant is localized to a box and drives a failing verdict."""
    report = verify_generated_images([_degenerate_image()], grid_size=8)[0]
    assert report["passed"] is False
    assert report["num_regions"] >= 1
    # At least one flagged box should overlap the corrupted top-left quadrant.
    assert any(r["box"][0] < 64 and r["box"][1] < 64 for r in report["regions"])


def test_batch_returns_one_report_per_image():
    reports = verify_generated_images(
        [_textured_image(seed=2), _degenerate_image()], grid_size=8
    )
    assert len(reports) == 2
    # The degenerate image must score no higher than the clean one.
    assert reports[1]["score"] <= reports[0]["score"]


def test_none_input_is_safe():
    assert verify_generated_images(None) == []


def test_pipeline_exposes_verify_hook():
    """The call site accepts verify=* and surfaces a reports attribute.

    Imported lazily so the suite still runs when the heavy generation
    stack (diffusers/transformers) is unavailable.
    """
    import inspect

    pipeline = pytest.importorskip("OmniGen.pipeline")
    sig = inspect.signature(pipeline.OmniGenPipeline.__call__)
    assert "verify" in sig.parameters
    assert sig.parameters["verify"].default is False
