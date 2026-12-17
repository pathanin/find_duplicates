# AGENTS.md

Guidance for coding agents (Claude Code and others) working in this repository. `CLAUDE.md` only includes this file.

## What this is

A single-purpose tool: scan a directory for near-duplicate images (the same photo at different sizes/quality), then pick which one to keep from a browser page — LAN-capable, so a library on a NAS or headless box can be reviewed from another machine. One front end (the web UI), plus a plain-pip installer. No package, no `requirements.txt`, no test framework.

## Running

```bash
python3 find_duplicates.py [directory] [--threshold N] [--dest DIR] [--recursive] [--auto] [--dry-run] [--host H] [--port N] [--no-browser]
python3 compare_image_quality.py imageA.jpg imageB.jpg   # standalone 2-image comparison
```

Without `--auto` this prints a tokened URL and runs until Ctrl-C — it does *not* exit when a review finishes. Rescans happen from the page's own control panel (`POST /api/scan`), not by restarting the process. `--auto` keeps each group's top-scored file and never starts the web server.

Runtime deps: `numpy opencv-python-headless pillow pillow-heif fastapi uvicorn`. Install via `./install.sh`; **add any new dependency to the `pip install` block in `setup_venv.sh`**, since there is no other manifest. A new *module* goes in `install.sh`'s `REQUIRED_FILES` — one list both validates the repo root and drives the copy into `libexec/`, and `tests/test_install_file_list.py` walks the import graph to check it. Running from a clone hides an omission completely; the installed CLI is where it surfaces, as a ModuleNotFoundError on every run.

## Tests

Each test file is a standalone script with its own `main()` that asserts, prints `ok` lines, and exits non-zero on failure. Run them individually:

```bash
python3 tests/test_agents_md_test_list_sync.py
python3 tests/test_analyze_in_place.py
python3 tests/test_area_downscale.py
python3 tests/test_auto_mode.py
python3 tests/test_confirm_hash.py
python3 tests/test_copies_analyzed_once.py
python3 tests/test_effective_resolution_downsampling.py
python3 tests/test_fast_scan.py
python3 tests/test_group_ordering.py
python3 tests/test_heic_support.py
python3 tests/test_help_and_labels.py
python3 tests/test_install_file_list.py
python3 tests/test_install_stable_python.py
python3 tests/test_keep_multiple.py
python3 tests/test_large_image.py
python3 tests/test_optional_metrics.py
python3 tests/test_progressive_hash.py
python3 tests/test_quit.py
python3 tests/test_recursive_scan.py
python3 tests/test_scan_progress.py
python3 tests/test_score_group.py
python3 tests/test_shutdown.py
python3 tests/test_streaming_scan.py
python3 tests/test_unapply_crash_safety.py
python3 tests/test_vectorized_sweep.py
python3 tests/test_web_api.py
python3 tests/test_web_progress.py
python3 tests/test_wrapper_self_repair.py
```

`test_agents_md_test_list_sync.py` machine-checks that list against `tests/*.py` in both directions. It finds the list by regex — literal `## Tests` heading, **first** ```` ```bash ```` fence after it, `tests/`-prefixed paths. Adding a test file without a line here fails that check; so does putting another bash fence between the heading and the list.

Tests reach the modules via `sys.path.insert(0, ...parent.parent)` — there is no install step. `test_web_api.py` additionally needs `httpx < 0.28` (test-only; `install.sh` does not install it): FastAPI's `TestClient` constructs its client with the `app=` shortcut httpx 0.28 removed, and the resulting `TypeError: unexpected keyword argument 'app'` is a version mismatch, not a bug.

Many tests exist to lock in one specific past bug. **Read a test's docstring before changing the code it covers** — it usually names a failure mode the assertion alone doesn't reveal.

## Architecture

Four modules, layered so the bottom two never know about the web:

- **`compare_image_quality.py`** — per-image quality metrics (`analyze`): laplacian sharpness, FFT-based `effective_resolution` (resists fake upscaling), noise, blockiness. Also runs standalone on two files. `brisque`/`niqe` are optional imports that stay unresolved by design, and each **latches after its first failure** (`_brisque_unavailable`/`_niqe_unavailable`) — a missing package is cheap to retry, but `brisque` 0.2.0 computes its whole feature set before dying on modern numpy, which measured 418 ms per image (analyze 25 ms → 443 ms) to return `None` every time. Don't remove the latch, and don't add either package to `setup_venv.sh`: `brisque` costs ~40 MB across 7 packages for a metric that currently never returns a number, and `pyiqa` pulls 61 packages including `transformers`, `tensorboard` and an `opencv-python` that conflicts with the project's `opencv-python-headless`. `tests/test_optional_metrics.py` covers the latch.
- **`duplicates_core.py`** — the whole scan/score/move pipeline. `find_images` → `group_duplicates` (perceptual hash + `UnionFind`) → `analyze_paths` → `score_group` → `build_groups`, returning `list[Group]`. Applying decisions: `apply_group`, `apply_pick`, `unapply`, `auto_apply_groups`.
- **`duplicates_web.py`** — FastAPI app (`create_app`) plus the `Session` dataclass holding all server-side state. Routes: `/api/state`, `/api/group/{i}` and its `pick`/`keep`/`confirm`/`skip`/`undo` posts, `/api/confirm-identical`, `/api/thumb|stage|full/{i}/{j}`, `/api/scan`, `/api/progress` (SSE), `/api/metrics-info`, `/api/quit`, and a token-gated `/static/{path}`.
- **`find_duplicates.py`** — CLI entry point, `--auto` path, signal handling, uvicorn startup.

Front end is vanilla JS in `static/app.js` (no build step, no framework), organized in commented sections: state/API, queue sidebar, stage, switcher strip, ledger, decision bar.

### Scan lifecycle

`_launch_scan` runs `build_groups` on `_scan_executor` (a dedicated 1-worker pool). Progress, group and completion callbacks fire on that worker thread and marshal back into `Session` under its locks. `session.status` moves `idle → scanning → ready|error`, and the `scanning` status is what stops a second concurrent scan — `/api/scan`'s own check, which is separate from `_require_not_scanning` and must stay that way.

The **startup scan streams** (`_launch_scan(..., stream=True)`, `Session.streaming`): `build_groups`' `group_callback` appends each finished group into the live session, so review begins on group 1 while the rest of the library is still being analyzed. `params` and `generation` are set up front and `on_done` swaps nothing, so an index handed out mid-scan keeps addressing the same group and a mid-scan confirm's manifest entry survives. `_require_not_scanning` is exempt while `streaming` (the pick/confirm/skip routes only). A **rescan never streams** — its `on_done` replaces groups and manifest wholesale, which is exactly what the guard exists to protect. `/api/state`'s `streaming` flag is how the frontend knows a "scanning" status still means the groups below are reviewable.

Publication order is `raw_groups` order, not completion order, and a group is scored, permuted best-first and filtered (`< 2` valid members) *before* it is ever handed out. Both matter: `tests/test_streaming_scan.py` locks them.

### Grouping is two-stage

`phash_pair` returns a 64-bit DCT hash and a 256-bit confirmation hash. The 64-bit hash (`DEFAULT_HASH_THRESHOLD`, default 10/64) *proposes* a pair; the 256-bit half (`CONFIRM_HASH_THRESHOLD`) *confirms* it. The 64-bit hash alone cannot tell a re-export from a different frame of the same scene.

`CONFIRM_HASH_THRESHOLD` is tuned for **recall**: a false positive costs one keypress in the review UI, a false negative is never surfaced at all. Some near-identical frames group on purpose. Tightening it drops real duplicates before it stops those. `tests/Test-image/` will not tell you if you went too far — every known pair there sits at distance 0, nowhere near the tail the constant is set against. The tail cases are aspect recrops (one artwork exported for two screen sizes) and heavy downscales; `tests/test_confirm_hash.py` is what actually covers them.

### Identical copies and the close call

`_build_group` hashes (SHA-256) only files that already match on size and score, and records `identical_to`: for each file, the first earlier file with the same bytes. The close call compares the top file with the best file that actually *differs* from it, because an identical copy ties it exactly and used to flag groups whose real choice wasn't close. `all_identical` groups are the only ones `/api/confirm-identical` touches; keeping any one of the same bytes loses nothing. Identical means bytes, not pixels: the same pixels saved twice as PNG are a tie, so a close call (`tests/test_group_ordering.py` locks both sides).

The same bytes are also only *decoded* once per phase. `group_duplicates` and `analyze_paths` look only at files that share a size with another (a library without copies reads nothing extra), and candidates larger than 192 KiB get a glance at three 64 KiB windows (`_sample_digest`) before anyone reads a file whole -- one camera's uncompressed TIFFs are all one size. Each phase then hashes or analyzes one file per content, and gives each copy a result dict of its own -- `score_group` writes into each, so a shared dict would carry one file's score onto another -- plus its own cache entry, `done_callback` and progress tick. The callback is load-bearing: `build_groups` counts each group down to zero before publishing it, in order, so a copy that never resolved would hold back every group after its own. `build_groups` hands one `digests` dict to both phases and `_identical_to`, so no file is read twice for its digest. Successful full digests survive rescans in `hash_cache`. Both caches check size, mtime, ctime, device and inode before reuse, including a fresh check of grouped files between hashing and analysis. Analysis digests in a pool of its own: threads left idle in the analysis pool take up work in no particular order, and scan order is publication order (`tests/test_copies_analyzed_once.py`).

### Group ordering

`build_groups` reorders each group best-first so the suggested file is always index 0 — the reviewer's eye shouldn't hunt for a ★ in a different position each group. Both `paths` and `results` are permuted together, so every downstream index (`current_pick`, the manifest, `/api/thumb`'s `j`, digit-key shortcuts) stays consistent; there is no "original index" to translate back to. The sort key is `(-quality_score, len(name), name)`. The tie-break matters more than it looks: byte-identical copies score *exactly* equal, so on the commonest duplicate of all it is the whole decision. Filename order used to lose it — `" 2.jpg"` and `" copy.jpg"` both sort ahead of `".jpg"` (space is 0x20, period is 0x2e), so the tool suggested keeping the copy and `--auto` moved the original into `_duplicates/`. Shorter name wins now, because every convention for naming a derived copy *appends* to the original (`" copy"`, `" 2"`, `" (1)"`, `"-edited"`, `"_v2"`). The full name comes last so the order stays total and identical copies don't shuffle between scans. The length key only ever runs on an exact tie; when the metrics differ at all they still decide alone. `tests/test_group_ordering.py` locks both halves.

## Traps

- `duplicates_core.py` must stay importable without the web stack — never import FastAPI/uvicorn into it.
- `find_images`' recursive walk prunes folders other programs own (`SKIP_DIR_NAMES`, `SKIP_DIR_SUFFIXES`, dot-folders) and AppleDouble `._` files. Each of those holds a smaller copy of every photo, so dropping the pruning floods a NAS or `~/Pictures` scan with false groups — and moving a file out of a `.photoslibrary` damages the library. The scan root itself is never pruned (`tests/test_recursive_scan.py`).
- `/api/scan` reads both paths through `_typed_path`: it strips whitespace and quotes, expands `~`, and refuses a relative path with a 400. The path is typed on the reviewer's machine but resolved on the server, whose working directory they can't see.
- `build_groups(stats=...)` fills in `images` and `unreadable`, and `/api/state` returns them as `scan`. Both the empty-result page and `--auto` branch on them: "no images" (usually a library in subfolders scanned top level only) needs `--recursive` advice, not "raise the threshold".
- The scan panel leaves the destination field blank when `/api/state` says `dest_is_default`, so it follows a changed directory. Prefilling the old absolute path sent a new library's duplicates into the previous directory's `_duplicates/`.
- **`tests/Test-image/` cannot validate a *scoring* change.** All 42 files are 21 byte-identical pairs, so every group's top two entries score exactly equal; `suggested_idx` is pinned to 0 by the name tie-break over that tie. Every copy comes back in `identical_to`, two groups are `all_identical`, and since the close call skips identical copies no group there is a close call. "No suggested pick changed on Test-image" is therefore true of *any* edit to `analyze`/`load_gray`/`METRIC_WEIGHTS` and proves nothing. To test a scoring change you have to build groups of genuinely *different* files (re-encode at another quality, downscale, fake-upscale) and check `suggested_idx` across them. `score_group` min-max normalizes within a group, so a sub-1% metric drift that flips the sign of a near-tie becomes a full 0→1 swing — and `--auto` moves files on `suggested_idx`. Same blindness the `CONFIRM_HASH_THRESHOLD` note above describes, for a different reason.
- The hash/scoring constants are empirically tuned, not arbitrary: `DEFAULT_HASH_THRESHOLD`, `CONFIRM_HASH_THRESHOLD`, `CLOSE_CALL_MARGIN`, `MIN_REDUCED_DECODE_SIDE`, `METRIC_WEIGHTS`. Re-verify changes against the real photos in `tests/Test-image/`, not just unit tests.
- **A progressive JPEG is hashed from its DC scans alone** (`_progressive_dc_stream`): the 1/8 decode only uses DC, but libjpeg entropy-decodes every scan regardless — 185 ms per 48 MP file, 38 ms without the AC scans, and a folder of progressive files was most of step 1. The all-zero stand-in AC scans it appends are load-bearing: given DC only, libjpeg assumes a partial download and smooths block edges, moving pixels by tens of levels, so a progressive copy would stop grouping with its baseline twin. With them the result is bit-identical to decoding the whole file, and `tests/test_progressive_hash.py` holds it to exact equality. Anything it doesn't fully parse (restart intervals, arithmetic coding, truncation) returns None and decodes the ordinary way; widen that list only with a bit-identity test. Analysis (step 2) needs every coefficient, so nothing like this applies there.
- `load_hash_gray`'s reduced-decode and full-decode paths must agree on the **64-bit** hash bits — check `MIN_REDUCED_DECODE_SIDE` before touching either. They do *not* agree on the 256-bit half, which reaches into mid frequencies where the decode paths genuinely differ. That drift is content-dependent (single digits on real photos, tens of bits on synthetic noise), expected, and absorbed by `CONFIRM_HASH_THRESHOLD`. Don't chase it as a bug.
- `METRIC_WEIGHTS`, `METRIC_DESCRIPTIONS`, and `METRIC_ROWS` get entries added and removed together. The help sheet renders off `/api/metrics-info`, which joins all three: ledger labels, and each metric's share of the score among those that produced a value this session. `OPTIONAL_METRICS` (BRISQUE, NIQE) are listed as not counting until a scan actually yields one, and the descriptions never suggest installing their packages.
- Moving files is the only genuinely destructive path (`apply_group`, `_compute_dest`, `apply_pick`, `unapply`, `auto_apply_groups`). Non-kept files are **moved to `_duplicates/`, never deleted** — preserve that invariant. The manifest is in-memory only; what survives an exit is `<dest>/moves.log`, which `apply_group` and `unapply` append to on every real move and restore (never under dry run). The log is a record, not part of the move: a failed write warns on stderr and must never fail the move it describes (`tests/test_auto_mode.py`).
- A group's kept set is `{current_pick} ∪ also_keep`. The pins (`also_keep`, the UI's "keep too") exist for a false positive grouped with real duplicates, and stay independent of the pick so flipping the stage never drops one. `apply_group` skips every kept index, and its symlink guard covers each of them. The manifest records the pins as `also_kept`. `pick_needs_reapply` compares the whole set, so making a pinned file the primary is not a reapply. `/pick` drops its own index from `also_keep`, or a pin left on the old pick would stay kept after the next pick. In the frontend, `/keep` rides `pickChain` like `/pick`, so a confirm can't overtake a pin. While more than one file is kept (`multiKeep`), tabs, digits and arrows only move `view.shown` and never pick: flipping to compare must not swap a kept file out. `tests/test_keep_multiple.py` covers all of this.
- `apply_group` never sets `group.status` — the caller owns that, including the "stays pending on failure" invariant.
- `auto_apply_groups` must read `file_size` *before* the move; the source path is gone once `apply_group` returns.
- Any numpy-derived value reaching the JSON API needs an explicit `bool()`/`float()`/`int()` cast **where it's computed**. `numpy.bool_` doesn't subclass `bool` and isn't JSON-serializable (this bit `build_groups`'s `is_close_call`).
- `compare_image_quality.load_gray` builds one shared **float32** buffer, and the metrics fuse multi-pass numpy into single cv2 calls (`cv2.norm(a, b, NORM_L1)` is subtract, abs and sum at once). Analyze is the per-image bottleneck — "simplifying" these back to plain numpy halves throughput. Three things there look odd and are measured: `area_downscale` instead of `cv2.resize(..., INTER_AREA)` (cv2's general area shrink was half of an analysis on a 24 MP photo, more than the decode), `rfft2`'s half spectrum instead of a full `fft2`, and noise/blockiness walking the image a tile of rows at a time. Together: 348 ms → 137 ms per 24 MP file, 28 × 102 MP in 3.2 s instead of 7.5 s.
- **A pool of analyses is limited by memory traffic and the GIL, not arithmetic.** Decode scales ~6.5× on a 4P+6E M4; the metrics scaled ~3×. Each full pass over a 96 MB gray, each big numpy temporary, and each short GIL-releasing call (a thread making thousands of microsecond cv2/BLAS calls spends its time handing the GIL around) costs more at ten threads than a profile of one shows. Time a change with `analyze_paths` over many files, not `analyze()` on one.
- **A faster metric has to be the same metric.** The speedups above are within float32 rounding of what they replaced (sharpness ~2e-7; the spectrum cutoff and noise unchanged; blockiness now equals float64 arithmetic, which the old float32 means missed by ~1e-5), and were checked on ~3,900 groups of genuinely different files with no suggested pick moving. A shortcut that is merely close — an integer pre-shrink, a different filter, a grayscale decode — lands in the sub-1% range the scoring trap above is about. `tests/test_area_downscale.py`, `tests/test_effective_resolution_downsampling.py` and `tests/test_analyze_in_place.py` hold the bounds.
- `analyze()` peaks at the float32 gray plus the 8-bit image it is converted from (~6 B/px on a JPEG, down from ~21): `_gray_and_brisque` decodes into the gray buffer's own memory through `cv2.imread`'s dst overload (`_imread_into`), the color image dies as soon as `brisque` has seen it, and no metric makes a second full-size array. On 100 MP photos memory, not cores, caps how many analyze at once. The dst overload is **silent on failure** -- it hands back the untouched buffer -- and the last-row marker is what catches it; keep both, and keep the path JPEG-only (an interlaced PNG writes its last row before its last pass). `ANALYZE_BYTES_PER_PIXEL` prices each `decode_plan` route from measured peak RSS and must stay an upper bound, or the budget stops protecting a 16 GB machine. `tests/test_analyze_in_place.py` holds the bit-identity of the decode (all 8 EXIF orientations, the failure fallback), the tiled metrics and the prices. Admission against the budget is first come, first served by ticket, taken before the header read that prices the file: groups publish in scan order, and a first file that lost the race for the budget used to hold the first group back a whole wave (`tests/test_large_image.py`).
- `duplicates_web.py` imports core functions **by name**, so a test patching one for a route handler must patch `duplicates_web.X`, not `duplicates_core.X` — the latter silently does nothing. Names called bare inside `duplicates_core.py` (`load_hash_gray`, `ThreadPoolExecutor`) are patched there instead.
- `Session` is guarded by a plain `threading.Lock`, not `asyncio.Lock`: scan callbacks run on an executor thread, not the event loop. `progress` has its own separate lock so a slow file move can't stall progress updates. Keep the `scanning` guards (`_require_not_scanning`) on the mutating endpoints — its `streaming` exemption is for the append-only startup scan only, and `/api/scan` must keep its own separate check or a rescan fired mid-stream would run a second `build_groups` over the same caches.
- `analyze_paths` attaches `file_size` to each result as that result lands, not in one pass at the end — a group published mid-scan has to be complete. The cache-hit branch needs it too, or `/api/group`'s `sizes` KeyErrors on the second scan of any file (`tests/test_streaming_scan.py` covers this).
- `image_cache` is keyed `(generation, group, file, max_side)`. `max_side` is in the key because the 800px switcher preview and 1600px stage render of the same file would otherwise collide; `generation` is in it because a render runs outside the lock and a rescan finishing mid-render must not drop stale bytes into the fresh cache.
- `hash_cache`/`analyze_cache` deliberately **survive** a rescan and are never reset — that's what makes the control panel's rescan fast on a large library. Don't "fix" the missing reset.
- The frontend appends `?g=<generation>` to image URLs because `(i, j)` indices get reused across rescans and the browser's HTTP cache doesn't know that.
- **`/` and `/static/{path}` must keep their `Cache-Control: no-cache` (`NO_CACHE`).** Those paths carry no version, so an upgraded install serves new bytes at the same URL. With only `Last-Modified` a browser applies heuristic freshness — Chrome served a week-old `app.js` from cache on a normal navigation (`transferSize: 0`) for hours, which surfaces as new markup driven by a stale script: the button is there and clicking it does nothing. The `ETag` keeps the forced revalidation a 304. `/api/full` needs the same: `?g=` used to restart at 1 every run, so its URL named a different file per session, and a cached one swapped the stage to the previous run's photo on zoom. `Session.generation` now starts at the launch time in ms so no two runs share a URL (or a `?g=` a stale tab could confirm with); keep both halves, since entries cached before either fix stay heuristically fresh. `tests/test_web_api.py` locks the headers and the per-run generation.
- `main()` binds the listening socket itself (`_bind`) and passes it to `server.serve(sockets=[sock])`, *before* printing the URL or opening a browser. Uvicorn's own bind happens inside `serve()`, after the URL is out: a busy port used to print a dead tokened URL and open the browser onto whichever server did own the port (`tests/test_shutdown.py`).
- `GET /` without a valid token answers with `STALE_LINK_PAGE` (HTML, 401), because every run's new token strands old tabs and bookmarks and raw JSON reads as a broken server. The API routes keep their JSON 401.
- Every request needs the token, supplied as `?token=` or the `fd_token` cookie that `GET /` sets (an `<img src>` can't carry a header). `/static` is a token-gated route rather than a `StaticFiles` mount for that reason — and not a `BaseHTTPMiddleware` guard, which would wrap `StreamingResponse` and disturb `/api/progress`'s disconnect handling.
- Read the design-direction comment at the top of `static/index.html` before changing layout. The stage swap is deliberately transition-free: a cross-fade hides the very difference being judged.
- Bind keyboard shortcuts on `KeyboardEvent.code`, not `.key` — an alternate layout remaps `.key` before the browser sees it.
- `install.sh` and `setup_venv.sh` are POSIX sh, not bash (the curl-piped invocation ignores the shebang): no arrays, no `[[ ]]`, no `pipefail`.
- **The venv is disposable; the wrapper rebuilds it.** A venv works only with the Python minor version it was built from (its wheels are compiled for it), so a removed Homebrew `python@X.Y` kills it. `setup_venv.sh` builds from Homebrew's `opt/python@X.Y` link, which survives patch upgrades. It also writes `.complete` last, and the `~/.local/bin/find-duplicates` wrapper reruns it from `libexec/` whenever the interpreter or that marker is missing. Keep the wrapper's checks to file tests: it runs on every invocation. `tests/test_wrapper_self_repair.py` and `tests/test_install_stable_python.py` cover both halves.
- **`POST /api/quit` deliberately reuses the Ctrl-C teardown**: `request_exit` sends this process SIGINT rather than growing a second shutdown path, so everything the next bullet describes covers it too. `os.kill`, not `signal.raise_signal` — the route's exit rides a `BackgroundTask`, which runs on a worker thread, and `raise_signal` would fire the handler there instead of the main thread. The background task is also what gets the 200 to the browser before the process dies; without it the page draws a lost-connection error instead of its goodbye (`tests/test_quit.py` asserts on the received body, which is the only part a patched-`request_exit` test can't prove).
- Ctrl-C shutdown has two moving parts, both regression-tested in `tests/test_shutdown.py`. Scans run in `duplicates_web._scan_executor`, not the loop's default executor (asyncio's teardown joins the default one, so Ctrl-C mid-scan would hang until the scan finished). And `main()` drives `server.serve()` on a bare loop then calls `os._exit(0)` (`asyncio.run`'s SIGINT handler turns a quick second Ctrl-C into a lifespan-cancel traceback). `main()` also sets `duplicates_web.shutting_down` from the signal handler so an open `/api/progress` stream ends itself, and flushes stdout/stderr, which `os._exit` skips (block-buffered under a redirect, so the tokened URL would otherwise be lost).
- Don't `pkill -f find_duplicates.py` while manually testing in a browser — it kills the server under test and the connection failure reads as a product bug.

## LSP

Code intelligence (the `LSP` tool: hover, goToDefinition, findReferences) comes from two user-scope plugins, not from anything in this repo: `pyright-lsp@claude-plugins-official` for `.py`, and `web-lsp` (`~/.claude/skills/web-lsp`) for `.html`/`.css`/`.json`. Both need their servers on PATH — `pyright-langserver`, and the `vscode-*-language-server` binaries from `vscode-langservers-extracted`.

`pyrightconfig.json` is gitignored and machine-local: it points pyright at a dev venv holding cv2/numpy/fastapi. `brisque` and `pyiqa` stay unresolved on purpose — they are optional imports. Diagnostics in `tests/` are mostly stub noise (`cv2.imread` typed Optional, `PIL.Image.LANCZOS` missing from stubs, duck-typed fakes); `duplicates_core.py` and `duplicates_web.py` sit at zero, so a new error there is real.
