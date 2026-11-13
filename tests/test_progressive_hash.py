"""Hashing reads a progressive JPEG's DC scans only, and must get the same
pixels as decoding the whole file.

The hash is taken from a 1/8-scale decode, which keeps one value per 8x8
block: its DC coefficient. libjpeg still entropy-decodes every scan of a
progressive file to produce it, so a folder of 48 MP progressive JPEGs spent
185 ms a file on data the result never uses. _progressive_dc_stream cuts the
AC scans out and puts an all-zero stand-in in their place (38 ms).

How this goes wrong, silently: drop the stand-in scans and libjpeg treats
the file as a partial download, smoothing block edges to hide the missing
detail. The image still looks right and its pixels are off by tens of levels
-- enough to move hash bits, so a progressive copy stops grouping with its
baseline twin. A hash that is merely close is the failure; hence exact
equality throughout.

The stand-in's block count is checked on its own (the last test), because
the decode cannot check it: libjpeg shrugs off a scan that ends early or
late, so a wrong count for a subsampled component still decodes identically
here and would only surface on a stricter decoder.

And a stream this code doesn't fully understand has to be refused, not
guessed at, since the ordinary decode is always there to fall back on.

Run: python3 tests/test_progressive_hash.py
"""

import sys
import tempfile
from pathlib import Path

import cv2
import numpy as np
from PIL import Image

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

import duplicates_core as dc


def textured(h: int, w: int, seed: int) -> np.ndarray:
    rng = np.random.default_rng(seed)
    base = rng.integers(0, 256, size=(h // 16 + 1, w // 16 + 1, 3), dtype=np.uint8)
    img = cv2.resize(base, (w, h), interpolation=cv2.INTER_CUBIC)
    return np.clip(img.astype(np.int16) + rng.integers(-10, 11, img.shape, dtype=np.int16), 0, 255).astype(np.uint8)


def plain_reduced(p: Path) -> np.ndarray:
    return cv2.imread(str(p), cv2.IMREAD_REDUCED_GRAYSCALE_8)


def test_dc_only_decode_is_bit_identical(tmp: Path) -> None:
    """Every chroma layout, odd sizes that leave partial blocks and partial
    MCUs, grayscale, an EXIF rotation (cv2 turns the image on decode, and
    must turn this one the same), and both encoders' scan scripts."""
    cases = []
    for name, (h, w), kwargs in [
        ("444", (1200, 1600), dict(subsampling=0)),
        ("422", (1200, 1600), dict(subsampling=1)),
        ("420", (1200, 1600), dict(subsampling=2)),
        ("420_odd", (1237, 1611), dict(subsampling=2)),
        ("422_odd", (1001, 999), dict(subsampling=1)),
        ("444_odd", (967, 1289), dict(subsampling=0, quality=95)),
        ("lowq", (1200, 1600), dict(subsampling=2, quality=30)),
        ("optimized", (1200, 1600), dict(subsampling=2, optimize=True)),
        ("big", (4000, 6000), dict(subsampling=2)),  # more blocks than one 32767 run holds
    ]:
        p = tmp / f"{name}.jpg"
        Image.fromarray(cv2.cvtColor(textured(h, w, seed=h + w), cv2.COLOR_BGR2RGB)).save(
            p, progressive=True, **{"quality": 88, **kwargs})
        cases.append(p)
    p = tmp / "gray.jpg"
    Image.fromarray(textured(1100, 1500, seed=3)[..., 0]).save(p, progressive=True, quality=88)
    cases.append(p)
    for orientation in (3, 6, 8):
        p = tmp / f"turned{orientation}.jpg"
        exif = Image.Exif()
        exif[0x0112] = orientation
        Image.fromarray(textured(1100, 1700, seed=orientation)).save(p, progressive=True, quality=88, exif=exif)
        cases.append(p)
    p = tmp / "cv2.jpg"
    cv2.imwrite(str(p), textured(1300, 1900, seed=9), [cv2.IMWRITE_JPEG_PROGRESSIVE, 1])
    cases.append(p)

    for p in cases:
        want = plain_reduced(p)
        got = dc._progressive_dc_gray(p)
        assert got is not None, f"{p.name}: fast path refused a plain progressive JPEG"
        assert got.shape == want.shape and np.array_equal(got, want), (
            f"{p.name}: DC-only decode differs from the full one "
            f"(shape {got.shape} vs {want.shape})")
        assert dc.phash_pair(dc.load_hash_gray(p)) == dc.phash_pair(want), p.name
    print(f"  ok  {len(cases)} progressive JPEGs decode bit-identically from their DC scans")


def test_stream_is_a_fraction_of_the_file(tmp: Path) -> None:
    """The point of the exercise: what reaches the decoder is the DC scans,
    not the file. If the AC scans stopped being dropped this would still
    decode correctly, just at the old speed."""
    p = tmp / "p.jpg"
    Image.fromarray(textured(3000, 4000, seed=1)).save(p, progressive=True, quality=92)
    data = p.read_bytes()
    stream = dc._progressive_dc_stream(data)
    assert stream is not None and len(stream) < len(data) / 3, (len(stream or b""), len(data))
    print(f"  ok  decoder is handed {len(stream) / len(data):.0%} of a progressive file")


def test_everything_else_is_refused(tmp: Path) -> None:
    """Refused means None, and load_hash_gray then decodes the ordinary way:
    baseline files (nothing to skip), restart intervals (an end-of-band run
    cannot cross one), truncated and corrupt streams, other formats."""
    img = textured(900, 1300, seed=4)
    baseline = tmp / "baseline.jpg"
    cv2.imwrite(str(baseline), img)
    restarts = tmp / "restarts.jpg"
    cv2.imwrite(str(restarts), img, [cv2.IMWRITE_JPEG_PROGRESSIVE, 1, cv2.IMWRITE_JPEG_RST_INTERVAL, 16])
    png = tmp / "a.png"
    cv2.imwrite(str(png), img)
    good = tmp / "good.jpg"
    cv2.imwrite(str(good), img, [cv2.IMWRITE_JPEG_PROGRESSIVE, 1])
    data = good.read_bytes()
    truncated = tmp / "truncated.jpg"
    truncated.write_bytes(data[: len(data) // 2])
    no_end = tmp / "no_end.jpg"
    no_end.write_bytes(data[:-2])
    empty = tmp / "empty.jpg"
    empty.write_bytes(b"")
    header_only = tmp / "header.jpg"
    header_only.write_bytes(data[:200])

    assert b"\xff\xdd" in restarts.read_bytes()[:2000], "test setup: no restart interval was written"
    for p in (baseline, restarts, png, truncated, no_end, empty, header_only, tmp / "missing.jpg"):
        assert dc._progressive_dc_gray(p) is None, f"{p.name} should be left to the ordinary decode"
    for p in (baseline, restarts, png):
        assert np.array_equal(dc.load_hash_gray(p), plain_reduced(p)), p.name
    # A truncated file still hashes as it always did: cv2 decodes what is there.
    want = plain_reduced(truncated)
    got = dc.load_hash_gray(truncated)
    assert (got is None and want is None) or np.array_equal(got, want)
    assert dc._progressive_dc_stream(b"") is None and dc._progressive_dc_stream(b"\xff\xd8\xff") is None
    print("  ok  baseline, restart-interval, truncated, corrupt and non-JPEG files fall back")


def test_small_progressive_still_gets_the_full_decode(tmp: Path) -> None:
    """MIN_REDUCED_DECODE_SIDE applies to this path like the other: a
    reduced image under 64 px a side is replaced by the full decode."""
    p = tmp / "small.jpg"
    Image.fromarray(textured(300, 400, seed=6)).save(p, progressive=True, quality=88)
    reduced = dc._progressive_dc_gray(p)
    assert reduced is not None and min(reduced.shape) < dc.MIN_REDUCED_DECODE_SIDE
    assert np.array_equal(dc.load_hash_gray(p), cv2.imread(str(p), cv2.IMREAD_GRAYSCALE))
    print("  ok  a small progressive JPEG is hashed from its full decode")


def test_empty_ac_scan_counts_blocks() -> None:
    """The stand-in scan must cover exactly *blocks* blocks: decode its
    end-of-band runs back and add them up, across the run-size boundaries."""
    for blocks in (1, 2, 3, 255, 32767, 32768, 65534, 65535, 750_000, 1_234_567):
        scan = dc._empty_ac_scan(1, blocks)
        assert scan[:10] == b"\xff\xda\x00\x08\x01\x01\x00\x01\x3f\x00", scan[:10]
        body = scan[10:].replace(b"\xff\x00", b"\xff")
        bits = "".join(f"{b:08b}" for b in body)
        total, i = 0, 0
        while total < blocks:
            category = int(bits[i:i + 4], 2)
            assert category <= 14
            extra = int(bits[i + 4:i + 4 + category], 2) if category else 0
            total += (1 << category) + extra
            i += 4 + category
        assert total == blocks and set(bits[i:]) <= {"1"} and len(bits) - i < 8, (blocks, total)
    print("  ok  the stand-in AC scan covers exactly the block count it is given")


def main() -> None:
    tests = [
        test_dc_only_decode_is_bit_identical,
        test_stream_is_a_fraction_of_the_file,
        test_everything_else_is_refused,
        test_small_progressive_still_gets_the_full_decode,
        test_empty_ac_scan_counts_blocks,
    ]
    for test in tests:
        print(f"{test.__name__}:")
        if test.__code__.co_argcount:
            with tempfile.TemporaryDirectory() as tmp:
                test(Path(tmp))
        else:
            test()
    print("all progressive-hash tests passed")


if __name__ == "__main__":
    try:
        main()
    except AssertionError as e:
        print(f"FAIL: {e}", file=sys.stderr)
        sys.exit(1)
