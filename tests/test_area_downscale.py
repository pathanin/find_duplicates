"""area_downscale() replaces cv2's INTER_AREA shrink inside analyze(), and
must stay the same filter.

cv2's general INTER_AREA is the slowest thing analyze() did to a big photo:
two shrinks (to 512x512 for sharpness, to 2048 px for the spectrum) cost
more than decoding the JPEG. area_downscale collapses the rows itself with
BLAS and leaves cv2 only the columns. It builds cv2's own weight table, so
the result differs from cv2's only in summation order -- the last bit or two
of a float32.

That bound is the point of this file. The scoring trap in AGENTS.md is about
drift: score_group min-max normalizes within a group, so a metric that moves
by a fraction of a percent can flip a suggested pick, and --auto moves files
on it. A "faster resize" that was merely close -- a different filter, an
off-by-one in the weight table, a shortcut through an integer pre-shrink --
would land in exactly that range and still look fine on tests/Test-image.
So: pixels within float32 rounding of cv2's, at ratios that exercise every
branch of the weight table, and anything that isn't a float32 shrink handed
to cv2 untouched.

Run: python3 tests/test_area_downscale.py
"""

import sys
from pathlib import Path

import cv2
import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

import compare_image_quality as ciq


def textured(h: int, w: int, seed: int) -> np.ndarray:
    rng = np.random.default_rng(seed)
    base = rng.integers(0, 256, size=(h // 8 + 1, w // 8 + 1), dtype=np.uint8)
    img = cv2.resize(base, (w, h), interpolation=cv2.INTER_CUBIC).astype(np.float32)
    return np.clip(img + rng.normal(0, 6, img.shape).astype(np.float32), 0, 255)


def test_matches_cv2_within_float32_rounding() -> None:
    """Fractional ratios, integer ratios, a ratio barely over 1, a shrink on
    one axis only, sizes that leave a ragged last band, and dimensions that
    put a cell edge within cv2's 1e-3 tolerance of a pixel boundary."""
    cases = [
        # (h, w) -> (height, width)
        ((1500, 1200), (512, 512)),     # tests/Test-image's size
        ((4000, 6000), (512, 512)),
        ((4000, 6000), (1365, 2048)),
        ((2731, 4096), (1365, 2048)),   # ~2.0007: cell edges graze pixel edges
        ((1024, 2048), (512, 512)),     # integer both ways
        ((513, 700), (512, 512)),       # barely a shrink
        ((999, 512), (512, 512)),       # rows only
        ((777, 1301), (100, 37)),
        ((3001, 2003), (17, 2000)),
        ((530, 530), (527, 529)),
    ]
    worst = 0.0
    for (h, w), (height, width) in cases:
        gray = textured(h, w, seed=h + w)
        want = cv2.resize(gray, (width, height), interpolation=cv2.INTER_AREA)
        got = ciq.area_downscale(gray, width, height)
        assert got.shape == want.shape and got.dtype == np.float32, (h, w, got.shape, got.dtype)
        err = float(np.abs(got - want).max())
        worst = max(worst, err)
        # Pixels are 0-255; float32 carries ~7 digits. 1e-3 would already be
        # a different filter.
        assert err < 5e-4, f"{h}x{w} -> {height}x{width}: off by {err} from cv2's INTER_AREA"
    print(f"  ok  {len(cases)} shrink ratios within float32 rounding of cv2 (worst {worst:.1e} on 0-255)")


def test_sharpness_and_cutoff_unmoved() -> None:
    """The two metrics that sit on the shrink: sharpness (a Laplacian
    variance, which amplifies pixel error) stays within 1e-5 relative, and
    the spectrum cutoff -- an integer ring index -- does not move at all."""
    real = ciq.area_downscale
    for h, w in ((3000, 4500), (2600, 2100), (4000, 6000)):
        gray = textured(h, w, seed=h * 7 + w)
        got = ciq.laplacian_sharpness(gray), ciq.effective_resolution(gray)
        ciq.area_downscale = lambda g, width, height: cv2.resize(g, (width, height), interpolation=cv2.INTER_AREA)
        try:
            want = ciq.laplacian_sharpness(gray), ciq.effective_resolution(gray)
        finally:
            ciq.area_downscale = real
        assert abs(got[0] - want[0]) <= 1e-5 * want[0], (h, w, got[0], want[0])
        assert got[1] == want[1], (h, w, got[1], want[1])
    print("  ok  sharpness within 1e-5 and the spectrum cutoff identical, against cv2's shrink")


def test_everything_else_goes_to_cv2() -> None:
    """INTER_AREA is not an area filter when it enlarges (cv2 switches to a
    linear one), and the BLAS path is float32-only. Those must come back
    bit-identical to cv2 -- which also keeps small images, the whole of
    tests/Test-image's 512-wide thumbnails included, exactly as they were."""
    for (h, w), (height, width), dtype in [
        ((300, 400), (512, 512), np.float32),    # enlarges both
        ((300, 4000), (512, 512), np.float32),   # enlarges rows, shrinks columns
        ((4000, 300), (512, 512), np.float32),   # the other way round
        ((512, 900), (512, 512), np.float32),    # rows unchanged
        ((2250, 3000), (1536, 2048), np.float64),
        ((2250, 3000), (1536, 2048), np.uint8),
    ]:
        gray = textured(h, w, seed=h ^ w).astype(dtype)
        want = cv2.resize(gray, (width, height), interpolation=cv2.INTER_AREA)
        got = ciq.area_downscale(gray, width, height)
        assert got.dtype == want.dtype and np.array_equal(got, want), (h, w, height, width, dtype)
    print("  ok  enlargements and non-float32 input are cv2's result, bit for bit")


def test_weights_are_a_mean_within_bounds() -> None:
    """Each output sample is a weighted mean over rows inside the source. A
    table that wasn't would shift brightness, or read past the last row.

    The sum is 1 only to within 2e-3: cv2 drops a partial pixel narrower
    than 1e-3 at either end of a cell without renormalizing (2731 -> 1365
    does it on every sample), and matching cv2 means dropping it too."""
    for ssize, dsize in ((4000, 512), (6000, 2048), (2731, 1365), (513, 512), (1024, 512), (7, 3), (2, 1)):
        table = ciq._area_weights(ssize, dsize)
        assert len(table) == dsize
        for first, weights in table:
            assert first >= 0 and first + len(weights) <= ssize, (ssize, dsize, first, len(weights))
            assert len(weights) and abs(float(weights.sum()) - 1.0) < 2e-3, (ssize, dsize, weights)
    print("  ok  every output sample's weights are a mean (sum 1 within cv2's tolerance) and stay in bounds")


def test_cached_bands_depend_only_on_row_counts() -> None:
    """A second width and different pixels can reuse the row weights, but
    no pixels may leak from a previous image. A panorama taller than the
    cache limit must still shrink without retaining its weights."""
    ciq._cached_area_bands.cache_clear()
    first = textured(1277, 800, 42)
    second = textured(1277, 900, 43)
    ciq.area_downscale(first, 500, 512)
    warm = ciq.area_downscale(second, 491, 512)
    assert ciq._cached_area_bands.cache_info().hits == 1
    ciq._cached_area_bands.cache_clear()
    assert np.array_equal(warm, ciq.area_downscale(second, 491, 512))
    tall = textured(20000, 40, 44)
    got = ciq.area_downscale(tall, 30, 1024)
    want = cv2.resize(tall, (30, 1024), interpolation=cv2.INTER_AREA)
    assert np.abs(got - want).max() < 5e-4
    assert ciq._cached_area_bands.cache_info().currsize == 1
    print("  ok  shared row weights preserve pixels and unusually tall plans stay uncached")


def main() -> None:
    tests = [
        test_matches_cv2_within_float32_rounding,
        test_sharpness_and_cutoff_unmoved,
        test_everything_else_goes_to_cv2,
        test_weights_are_a_mean_within_bounds,
        test_cached_bands_depend_only_on_row_counts,
    ]
    for test in tests:
        print(f"{test.__name__}:")
        test()
    print("all area-downscale tests passed")


if __name__ == "__main__":
    try:
        main()
    except AssertionError as e:
        print(f"FAIL: {e}", file=sys.stderr)
        sys.exit(1)
