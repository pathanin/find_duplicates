"""
compare_image_quality.py

Compares two images to determine which has better *actual* quality,
independent of pixel dimensions (i.e. resistant to fake upscaling).

Usage:
    python compare_image_quality.py imageA.jpg imageB.jpg

Requires:
    pip install opencv-python numpy scipy
Optional (for BRISQUE/NIQE/MUSIQ no-reference scores):
    pip install pyiqa torch
"""

import math
import sys
from functools import lru_cache

import cv2
import numpy as np
from PIL import Image as PILImage

# HEIC/HEIF (the default format Apple Photos/iPhone exports) has no reliable
# OS-level decoder behind cv2.imread, so PIL needs this optional plugin
# registered before PIL.Image.open can read those files. Mirrors the
# brisque/pyiqa pattern below: a missing optional dependency must never
# crash a scan, HEIC files just fail to decode and get treated the same as
# any other unreadable file.
try:
    import pillow_heif
    pillow_heif.register_heif_opener()
except ImportError:
    pass

# Pillow's decompression-bomb guard (warn above ~89 MP, raise above ~179 MP)
# is for untrusted uploads; these are the user's own files, and 100 MP JPEGs
# are ordinary. Past 2x the limit the error is swallowed and the photo becomes
# a gray placeholder (or a HEIC drops out of the scan). Keep a ceiling, but
# one in cv2's ballpark, since cv2 decodes the same files on the scan path.
# Module level so every importer (core, web, standalone) gets it
# (tests/test_large_image.py).
PILImage.MAX_IMAGE_PIXELS = 1 << 30

# Maximum image dimension for FFT-based analysis. Images larger than this on
# either side are downsampled before FFT to cap memory: a 6K×4K image (192 MB
# float64) would peak at over 1.5 GB through the FFT pipeline (complex128 FFT,
# power spectrum, index arrays, radial sum); capping at 2048 keeps peak per-worker
# memory under ~35 MB without meaningful loss of frequency-cutoff accuracy (the
# metric is a fraction of Nyquist, which is scale-invariant). This constant is a
# safety bound and should not be raised without re-verifying memory usage against
# the largest images your typical scan encounters.
EFFECTIVE_RES_MAX_PX = 2048


def _load_bgr_via_pil(path):
    """Fallback decode for formats cv2 can't read at all (currently just
    HEIC/HEIF), via PIL + the registered pillow-heif opener. Returns BGR
    uint8 to match cv2's channel convention, since callers (load_gray's
    cvtColor, brisque_score) both expect BGR like every cv2.imread result.
    Returns None (rather than raising) on any decode failure -- a HEIC file
    with no HEIF plugin installed, or a genuinely corrupt file, is treated
    the same as any other unreadable file."""
    try:
        with PILImage.open(path) as pil_img:
            rgb = np.array(pil_img.convert("RGB"))
        return cv2.cvtColor(rgb, cv2.COLOR_RGB2BGR)
    except Exception:
        return None


def _load_bgr(path):
    # Decodes color even though brisque (the only consumer of the BGR image)
    # is usually not installed. Decoding IMREAD_GRAYSCALE instead is ~4 ms/
    # image faster and was tried; it is NOT bit-identical, because libjpeg
    # hands back Y before chroma upsampling where BGR2GRAY weights the
    # upsampled channels. That drift is sub-1% per metric but score_group
    # min-max normalizes *within a group*, so drift that flips the sign of a
    # near-tie becomes a full 0-to-1 swing: measured over 126 synthetic
    # near-duplicate groups it moved the suggested pick in 5 of them, with no
    # evidence either arm picks better. suggested_idx is what --auto moves
    # files on. Not worth 4 ms. (tests/Test-image cannot show this -- see the
    # note in AGENTS.md's Traps about why it is blind to scoring changes.)
    img = cv2.imread(path, cv2.IMREAD_COLOR)
    if img is None:
        img = _load_bgr_via_pil(path)
    if img is None:
        raise FileNotFoundError(path)
    return img


def load_gray(path):
    img = _load_bgr(path)
    # float32, not float64: every metric below shares this one buffer, and at
    # multi-megapixel native resolution it's the dominant memory-bandwidth
    # cost in analyze() (noise_estimate/blockiness_score both do multiple
    # full-array passes over it). float32 halves that traffic; verified
    # against real photos in tests/Test-image at ~1e-7 relative drift on
    # every metric -- far below anything that could flip a quality_score
    # ranking, since float32 still carries ~7 decimal digits of precision
    # against inputs that are 8-bit pixel data to begin with.
    gray = cv2.cvtColor(img, cv2.COLOR_BGR2GRAY).astype(np.float32)
    return img, gray


# EXIF orientations that swap width and height. cv2 applies the orientation
# itself on decode, so a JPEG carrying one of these comes out (h, w).
_TRANSPOSING_ORIENTATIONS = {5, 6, 7, 8}


def decode_plan(path):
    """(width, height, route) from the header alone, or None if PIL can't
    read it. route is how analyze() will decode the file, which sets its
    peak memory -- duplicates_core._analyze_cost prices a file by it:

    - "in_place": straight into the gray buffer (see _imread_into). JPEG
      only, and not one an EXIF rotation transposes, since that changes the
      shape cv2 hands back.
    - "cv2": any other format cv2 reads, via the plain imread.
    - "pil": HEIC/HEIF, which only PIL (with pillow-heif) can decode."""
    try:
        with PILImage.open(path) as im:
            w, h = im.size
            if im.format == "HEIF":
                route = "pil"
            elif im.format == "JPEG" and (
                    w == h or im.getexif().get(0x0112) not in _TRANSPOSING_ORIENTATIONS):
                route = "in_place"
            else:
                route = "cv2"
    except Exception:
        return None
    return w, h, route


# Seeds the bytes _imread_into presets in the last row of its buffer.
_UNDECODED_MARKER_SEED = 0x5EED


def _imread_into(path, buf):
    """cv2.imread(path, IMREAD_COLOR) decoded straight into *buf* (an
    (h, w, 3) uint8 array), or None if that didn't happen -- the caller then
    falls back to _load_bgr, which fails or succeeds exactly as it always has.

    The plain call allocates its result twice over: a 3 B/px BGR image
    peaks at 6 B/px while it decodes. The dst overload decodes in place at
    3, pixel-identical -- but is silent about failure, handing back the
    untouched buffer for a missing, corrupt or unsupported file. Hence the
    marker: libjpeg writes rows top to bottom, so a buffer that still ends
    in it never finished decoding (decode_plan keeps other formats off this
    path; an interlaced PNG fills its last row before its last pass). A
    photo whose own last row matched the random bytes exactly would only
    cost the fallback. A shape cv2 disagrees with raises, and is also None."""
    marker = np.random.default_rng(_UNDECODED_MARKER_SEED).integers(
        0, 256, size=buf[-1].shape, dtype=np.uint8)
    buf[-1] = marker
    try:
        out = cv2.imread(path, buf, cv2.IMREAD_COLOR)
    except cv2.error:
        return None
    if out is not buf or np.array_equal(buf[-1], marker):
        return None
    return buf


def _gray_and_brisque(path):
    """load_gray()'s float32 gray, bit-identical, in about half the memory,
    plus brisque_score() of the color image it came from.

    analyze() runs several of these at once, and on a 100 MP photo memory,
    not cores, is what limits how many: duplicates_core admits work against
    a byte budget priced per pixel (ANALYZE_BYTES_PER_PIXEL). So the color
    image is decoded into the gray buffer's own memory -- 3 of its 4 bytes
    per pixel -- and overwritten by the gray once brisque, its only other
    reader, is done with it."""
    plan = decode_plan(path)
    gray = img = None
    if plan is not None and plan[2] == "in_place":
        w, h, _ = plan
        gray = np.empty((h, w), np.float32)
        img = _imread_into(path, gray.reshape(-1).view(np.uint8)[: h * w * 3].reshape(h, w, 3))
    if img is None:
        img = _load_bgr(path)
    g8 = cv2.cvtColor(img, cv2.COLOR_BGR2GRAY)
    brisque = brisque_score(img)
    del img
    if gray is not None and gray.size == g8.size:
        gray = gray.reshape(g8.shape)
        np.copyto(gray, g8, casting="unsafe")  # exactly g8.astype(np.float32)
    else:
        gray = g8.astype(np.float32)
    return gray, brisque


def _area_weights(ssize, dsize):
    """cv2's INTER_AREA weights for shrinking *ssize* samples to *dsize*, as
    [(first source index, float32 weights)] per output sample -- the same
    table resize.cpp's computeResizeAreaTab builds, 1e-3 edge tolerance and
    all, so the only difference left is the order the products are summed."""
    scale = 1.0 / (dsize / ssize)
    tab = []
    for d in range(dsize):
        f1 = d * scale
        f2 = f1 + scale
        cell = min(scale, ssize - f1)
        s2 = min(math.floor(f2), ssize - 1)
        s1 = min(math.ceil(f1), s2)
        first, weights = s1, []
        if s1 - f1 > 1e-3:
            first = s1 - 1
            weights.append((s1 - f1) / cell)
        weights += [1.0 / cell] * (s2 - s1)
        if f2 - s2 > 1e-3:
            weights.append(min(f2 - s2, 1.0, cell) / cell)
        tab.append((first, np.array(weights, np.float32)))
    return tab


# Output rows area_downscale collapses per BLAS call.
_AREA_ROWS_PER_CALL = 16


def _area_bands(h, height):
    table = _area_weights(h, height)
    for d in range(0, height, _AREA_ROWS_PER_CALL):
        band = table[d:d + _AREA_ROWS_PER_CALL]
        lo = band[0][0]
        hi = band[-1][0] + len(band[-1][1])
        weights = np.zeros((len(band), hi - lo), np.float32)
        for i, (first, row_weights) in enumerate(band):
            weights[i, first - lo:first - lo + len(row_weights)] = row_weights
        weights.flags.writeable = False
        yield d, lo, hi, weights


@lru_cache(maxsize=16)
def _cached_area_bands(h, height):
    # Same-sized exports share the whole plan. Building thousands of short
    # rows in Python serializes otherwise parallel analyses on the GIL.
    return tuple(_area_bands(h, height))


def area_downscale(gray, width, height):
    """cv2.resize(gray, (width, height), interpolation=cv2.INTER_AREA) for a
    float32 image, several times faster when it shrinks a big one.

    cv2's general INTER_AREA walks every source pixel through a weight table
    one scalar at a time: 90 ms on 24 MP, 150-200 ms on 45 MP, and analyze()
    does it twice -- together that was about half of an analysis, more than
    the JPEG decode. Area averaging is separable, so the rows are collapsed
    first, as a small weight matrix times the band of source rows under a
    few output rows (BLAS, one pass over the image at memory speed), and cv2
    is left the columns of an image already *height* rows tall. 24 MP to
    512x512: 89 ms -> 13 ms; to 2048 wide: 93 -> 28.

    A band of output rows per call rather than one: the product is the same
    (the extra weights are zeros), but numpy drops and retakes the GIL
    around each call, and a pool of threads each making two thousand
    microsecond-long calls per image spends its time handing the GIL around.

    Same weights as cv2, summed in a different order, so not bit-identical:
    pixels differ in the last float32 bit or two (~6e-7 relative), sharpness
    by ~2e-7. That is the drift load_gray's float32 switch already accepted,
    five orders below the sub-1% drift _load_bgr's comment warns about.
    tests/test_area_downscale.py holds it there.

    Anything that isn't a float32 shrink on both axes goes to cv2 unchanged:
    it answers an enlargement with a different (linear) filter altogether."""
    h, w = gray.shape
    if gray.dtype != np.float32 or not (h > height and w >= width):
        return cv2.resize(gray, (width, height), interpolation=cv2.INTER_AREA)
    # Bound retained weights to ~1 MiB per plan. Stream unusually tall
    # images one band at a time as before.
    bands = _cached_area_bands(h, height) if h <= 16384 and height <= 2048 else _area_bands(h, height)
    rows = np.empty((height, w), np.float32)
    for d, lo, hi, weights in bands:
        np.dot(weights, gray[lo:hi], out=rows[d:d + len(weights)])
    return cv2.resize(rows, (width, height), interpolation=cv2.INTER_AREA)


def laplacian_sharpness(gray, target_size=(512, 512)):
    """Scale-normalized sharpness. Resize to a common size first,
    since Laplacian variance is not comparable across resolutions."""
    resized = area_downscale(gray, *target_size)
    # CV_32F, matching gray's dtype -- cv2.Laplacian doesn't support a
    # float32 source with a float64 destination depth.
    lap = cv2.Laplacian(resized, cv2.CV_32F)
    # float(): lap.var() on a float32 array returns np.float32, which --
    # unlike np.float64 -- isn't a subclass of Python float and isn't
    # JSON-serializable, breaking find_duplicates.py's on-disk analyze cache.
    return float(lap.var())


def _half_power_spectrum(gray):
    """|FFT|^2 of a real image over the half-plane rfft2 computes, with the
    columns whose mirror image it leaves out counted twice -- so summing this
    over any set of frequencies that is symmetric about the origin (a ring)
    gives what the full spectrum would.

    A real image's spectrum is its own mirror: the full FFT computes every
    coefficient twice, then fftshift, abs and the radial sum each walk both
    copies. rfft2 on the 2048-capped image is 11 ms against fft2's 35, and
    everything downstream handles half the data. This step was half of
    analyze()'s wall time on a busy thread pool, where its big temporaries
    hurt most. Works at any size: numpy's FFT has no slow dimensions (the
    cv2.dft this replaced was only fast on 5-smooth ones, and slower than
    this even there).

    Column 0 is its own mirror, and so is the Nyquist column of an even
    width; every other column stands for two."""
    f = np.fft.rfft2(gray)
    power = f.real ** 2
    power += f.imag ** 2
    power[:, 1:(gray.shape[1] + 1) // 2] *= 2
    return power


@lru_cache(maxsize=2)
def _positive_radii(side):
    # Every spectrum uses the same quadrant, just cropped to its size.
    # np.intp is bincount's native index type, avoiding another full copy.
    d2 = np.arange(side + 1) ** 2
    radii = np.sqrt(d2[:, None] + d2[None, :]).astype(np.intp)
    radii.flags.writeable = False
    return radii


def _ring_indices(h, w):
    # Round up to a power of two so even unrelated image sizes share the
    # lookup. With the 2048 px cap the two largest tables total ~10 MiB.
    side = 1 << (max(h, w) // 2 - 1).bit_length()
    # In unshifted FFT order row i is frequency i or i - h, whichever
    # is nearer zero. Gather those rows in the original summation order.
    rows = np.arange(h)
    return _positive_radii(side)[np.minimum(rows, h - rows), :w // 2 + 1]


def effective_resolution(gray):
    """
    Estimate the true information cutoff frequency via the radially
    averaged power spectrum. Returns:
      - cutoff_fraction: fraction of Nyquist frequency where real signal
        ends (1.0 = uses full native resolution, lower = effectively
        upscaled/soft beyond that point)
      - equivalent_pixels: cutoff_fraction * min(h, w), a rough proxy for
        "true" linear resolution regardless of stored dimensions
    """
    h, w = gray.shape
    if h < 3 or w < 3:
        return 0.0, 0.0  # too small for any meaningful frequency analysis

    # Downsample large images before FFT to cap memory. The cutoff_fraction
    # is a fraction of Nyquist (scale-invariant), so this doesn't change the
    # result. equivalent_pixels below uses the ORIGINAL min(h, w) so the
    # absolute estimate remains correct regardless of downsampling.
    orig_min_side = min(h, w)
    if max(h, w) > EFFECTIVE_RES_MAX_PX:
        scale = EFFECTIVE_RES_MAX_PX / max(h, w)
        new_h, new_w = max(1, int(h * scale)), max(1, int(w * scale))
        gray = area_downscale(gray, new_w, new_h)
        h, w = gray.shape
        if h < 3 or w < 3:
            return 0.0, 0.0  # extreme aspect ratio: too thin after the cap

    power = _half_power_spectrum(gray)

    cy, cx = h // 2, w // 2
    r = _ring_indices(h, w)
    max_r = min(cx, cy)

    radial_power = np.bincount(r.ravel(), power.ravel())[:max_r]
    radial_power = radial_power / (np.arange(1, max_r + 1))  # normalize by ring area
    log_power = np.log(radial_power + 1e-8)

    # Smooth and find where the spectrum flattens into the noise floor.
    kernel = np.ones(5) / 5
    smoothed = np.convolve(log_power, kernel, mode="same")

    noise_floor = np.median(smoothed[-max(5, max_r // 20):])
    threshold = noise_floor + 0.5  # tolerance above floor

    cutoff_idx = 1  # fallback: near-zero when no ring exceeds the floor
    for i in range(max_r - 1, 0, -1):
        if smoothed[i] > threshold:
            cutoff_idx = i
            break

    cutoff_fraction = cutoff_idx / max_r
    equivalent_pixels = cutoff_fraction * orig_min_side
    return cutoff_fraction, equivalent_pixels


# Rows per pass in noise_estimate and blockiness_score: about 4 MB of float32
# pixels -- small enough to stay in cache between the calls that share a
# tile, large enough that a 24 MP image is a few dozen calls rather than
# hundreds (see area_downscale on why call count matters) -- and a multiple
# of the 8-row JPEG block.
def _tile_rows(w):
    return max(8, (1 << 20) // max(w, 1) // 8 * 8)


def noise_estimate(gray):
    """Fast noise sigma estimate (Immerkaer's method).

    Filtered a tile of rows at a time into a tile-sized buffer, not whole
    into a second full-size array: every pixel's filtered value is the same
    (each tile carries the row above and below it), but the image is read
    from memory once instead of read, written and read again -- and memory
    traffic, not arithmetic, is what a pool of these waits on. It also means
    analyze() holds one full-size array, not two."""
    h, w = gray.shape
    if h < 3 or w < 3:
        return 0.0  # noise indistinguishable from signal at this size
    M = [[1, -2, 1], [-2, 4, -2], [1, -2, 1]]
    # float32, matching gray's dtype -- cv2.filter2D with ddepth=-1 (same
    # depth as source) needs the kernel's dtype to match the source's.
    M = np.array(M, dtype=gray.dtype)
    step = _tile_rows(w)
    buf = np.empty((min(h, step + 2), w), gray.dtype)
    l1 = 0.0
    for a in range(0, h, step):
        b = min(a + step, h)
        lo, hi = max(a - 1, 0), min(b + 1, h)
        conv = cv2.filter2D(gray[lo:hi], -1, M, dst=buf[:hi - lo])
        # cv2.norm(..., NORM_L1), not np.sum(np.abs(conv)): fuses the abs and
        # the reduction into one C call instead of two numpy passes.
        l1 += cv2.norm(conv[a - lo:b - lo], cv2.NORM_L1)
    sigma = l1 * np.sqrt(0.5 * np.pi) / (6 * (w - 2) * (h - 2))
    return sigma


def blockiness_score(gray, block_size=8):
    """Detects JPEG-style blocking artifacts by measuring discontinuity
    strength at block boundaries vs within blocks.

    Each mean absolute difference is one cv2.norm(a, b, NORM_L1) between two
    shifted views -- subtract, abs and sum in a single call that writes
    nothing -- taken a tile of rows at a time so the strided boundary views
    are copied out of cache rather than gathered from all over the image.
    The sums accumulate in float64, where the full-size float32 difference
    arrays this replaced were averaged in float32: same quantity, agreeing
    to ~1e-6 (tests/test_analyze_in_place.py)."""
    h, w = gray.shape
    n_cols = len(range(block_size - 1, w - 1, block_size))
    n_rows = len(range(block_size - 1, h - 1, block_size))
    step = max(block_size, _tile_rows(w) // block_size * block_size)
    sum_h = sum_v = edge_h = edge_v = 0.0
    for a in range(0, h, step):
        b = min(a + step, h)
        tile = gray[a:b]
        if w > 1:
            sum_h += cv2.norm(tile[:, 1:], tile[:, :-1], cv2.NORM_L1)
        if n_cols:
            edge_h += cv2.norm(tile[:, block_size::block_size], tile[:, block_size - 1:-1:block_size], cv2.NORM_L1)
        # Row pairs (y - 1, y) for y in this tile; the tile above lends y = a.
        lo = max(a - 1, 0)
        above = gray[lo:b]
        if len(above) > 1:
            sum_v += cv2.norm(above[1:], above[:-1], cv2.NORM_L1)
        # Tiles start on a block row, so the boundary pairs are every
        # block_size-th from the first (row 0 has nothing above it).
        first = (a if a else block_size) - lo
        if first < len(above):
            edge_v += cv2.norm(above[first::block_size], above[first - 1:-1:block_size], cv2.NORM_L1)

    def mean(total, count):
        return total / count if count else 0.0

    overall_h = mean(sum_h, h * (w - 1))
    overall_v = mean(sum_v, (h - 1) * w)
    boundary_energy_h = mean(edge_h, h * n_cols)
    boundary_energy_v = mean(edge_v, n_rows * w)
    score = ((boundary_energy_h - overall_h) + (boundary_energy_v - overall_v)) / 2
    return float(max(score, 0))


# Latched after the first failure of each optional metric. A missing package
# is cheap to retry, but a package that imports and then *fails* is not:
# brisque 0.2.0 computes its full feature set before dying on modern numpy
# ("only 0-dimensional arrays can be converted to Python scalars"), which
# cost 418 ms per image -- analyze() went from 25 ms to 443 ms -- to produce
# None every time. analyze() is the per-image scan bottleneck, so that is the
# whole scan, silently, for a column that reads "n/a" either way.
#
# Plain bools, no lock: analyze() runs on a thread pool, so the worst race
# loses is a couple of extra attempts before every worker sees the flag.
_brisque_unavailable = False
_niqe_unavailable = False


def brisque_score(img_bgr):
    """
    BRISQUE via the `brisque` package (pip install brisque[opencv-python-headless]).
    Correct API is class-based (BRISQUE().score()), not a module-level function.
    Requires RGB input, not BGR, since the package's reference implementation
    builds its ndarray from PIL (RGB) images.
    Lower score = better perceived quality.

    None if the package is absent or broken -- and after the first failure
    it isn't tried again this process; see _brisque_unavailable.
    """
    global _brisque_unavailable
    if _brisque_unavailable:
        return None
    try:
        from brisque import BRISQUE
        img_rgb = cv2.cvtColor(img_bgr, cv2.COLOR_BGR2RGB)
        obj = BRISQUE(url=False)
        return float(obj.score(img=img_rgb))
    except Exception:
        _brisque_unavailable = True
        return None


def niqe_score(path):
    """Optional secondary check via pyiqa (pip install pyiqa torch). Lower = better.

    None if the package is absent or broken, and not retried afterwards --
    same reasoning as brisque_score, more so: create_metric builds a torch
    model per call."""
    global _niqe_unavailable
    if _niqe_unavailable:
        return None
    try:
        import pyiqa
        import torch
        device = "cuda" if torch.cuda.is_available() else "cpu"
        niqe = pyiqa.create_metric("niqe", device=device)
        return float(niqe(path))
    except Exception:
        _niqe_unavailable = True
        return None


def analyze(path):
    # Peak memory is the gray plus its 8-bit source, mid-decode: none of the
    # metrics makes a second full-size array (noise and blockiness work a
    # tile at a time, the two downscales a row at a time).
    gray, brisque = _gray_and_brisque(path)
    sharpness = laplacian_sharpness(gray)
    cutoff_fraction, eq_px = effective_resolution(gray)
    noise = noise_estimate(gray)
    blockiness = blockiness_score(gray)
    niqe = niqe_score(path)

    return {
        "path": path,
        "dimensions": (gray.shape[1], gray.shape[0]),
        "sharpness_normalized": sharpness,
        "effective_resolution_fraction": cutoff_fraction,
        "effective_resolution_px_equiv": eq_px,
        "noise_sigma": noise,
        "blockiness": blockiness,
        "brisque": brisque,
        "niqe": niqe,
    }


def report(a, b):
    print(f"\n{'Metric':30s} {'Image A':>18s} {'Image B':>18s}")
    print("-" * 68)
    print(f"{'Dimensions':30s} {str(a['dimensions']):>18s} {str(b['dimensions']):>18s}")
    print(f"{'Sharpness (normalized)':30s} {a['sharpness_normalized']:18.2f} {b['sharpness_normalized']:18.2f}")
    print(f"{'Effective res. fraction':30s} {a['effective_resolution_fraction']:18.3f} {b['effective_resolution_fraction']:18.3f}")
    print(f"{'Effective res. (px equiv)':30s} {a['effective_resolution_px_equiv']:18.1f} {b['effective_resolution_px_equiv']:18.1f}")
    print(f"{'Noise sigma (lower=cleaner)':30s} {a['noise_sigma']:18.3f} {b['noise_sigma']:18.3f}")
    print(f"{'Blockiness (lower=better)':30s} {a['blockiness']:18.3f} {b['blockiness']:18.3f}")
    if a["brisque"] is not None and b["brisque"] is not None:
        print(f"{'BRISQUE (lower=better)':30s} {a['brisque']:18.2f} {b['brisque']:18.2f}")
    else:
        print("\n(Install brisque[opencv-python-headless] for BRISQUE)")

    if a["niqe"] is not None and b["niqe"] is not None:
        print(f"{'NIQE (lower=better)':30s} {a['niqe']:18.2f} {b['niqe']:18.2f}")
    else:
        print("(Install pyiqa + torch for NIQE)")

    print("\nInterpretation:")
    print("- Higher 'effective resolution fraction' = less upscaled / more real detail per pixel.")
    print("- Higher sharpness (at matched scale) = more true detail, not just size.")
    print("- Lower noise, lower blockiness, lower BRISQUE/NIQE = better perceived quality.")


if __name__ == "__main__":
    if len(sys.argv) != 3:
        print("Usage: python compare_image_quality.py imageA imageB")
        sys.exit(1)

    result_a = analyze(sys.argv[1])
    result_b = analyze(sys.argv[2])
    report(result_a, result_b)
