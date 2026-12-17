"""
duplicates_web.py

FastAPI application for the browser-based front end: the scan/group/score/
apply pipeline lives in duplicates_core.py, exposed here as a token-gated
HTTP API instead of a CLI-driven loop.

Importable module (unlike find_duplicates.py, whose CLI-focused top level
isn't meant to be imported) so tests can drive it directly via FastAPI's
TestClient. find_duplicates.py is the thin CLI entry point that calls
create_app() and hands the result to uvicorn.

Session model: one in-memory Session per process, seeded by the CLI args
and replaceable via POST /api/scan. A rescan builds a brand new set of
groups in a background thread and only swaps them into the live Session
once the scan completes successfully -- concurrent requests keep seeing the
previous (still consistent) state while a scan is in flight, and a failed
rescan leaves the previous state in place rather than half-updating it.
"""

import asyncio
import io
import json
import math
import os
import secrets
import signal
import time
from concurrent.futures import ThreadPoolExecutor
from contextlib import asynccontextmanager
from dataclasses import dataclass, field
from pathlib import Path
from threading import BoundedSemaphore, Event, Lock

from fastapi import Depends, FastAPI, HTTPException, Query, Request
from fastapi.responses import FileResponse, HTMLResponse, JSONResponse, Response, StreamingResponse
from starlette.background import BackgroundTask
from pydantic import BaseModel, Field
from PIL import Image as PILImage
from PIL import ImageOps

from duplicates_core import (
    DEFAULT_HASH_THRESHOLD,
    Group,
    METRIC_DESCRIPTIONS,
    METRIC_ROWS,
    METRIC_WEIGHTS,
    OPTIONAL_METRICS,
    PREVIEW_MAX_SIDE,
    THUMBNAIL_FAILURE_COLOR,
    apply_pick,
    Contest,
    build_groups,
    contest,
    humansize,
    pick_needs_reapply,
    plan_fingerprint,
    trust_offers,
    trust_plan,
    unapply,
    undecided,
)

STATIC_DIR = Path(__file__).resolve().parent / "static"
COOKIE_NAME = "fd_token"

# The page and its assets carry no version in their URLs, so an upgraded
# install serves new files at the same paths. Without this header they have
# only Last-Modified, and a browser is free to apply heuristic freshness --
# Chrome serves a week-old app.js from cache for hours without asking, which
# reads as "the new button does nothing" rather than as a stale cache.
# "no-cache" means revalidate, not "don't store": the ETag still makes the
# check a 304 on a page that hasn't changed.
NO_CACHE = {"Cache-Control": "no-cache"}

# What a browser gets for the page itself without a valid token. Every run
# prints a new token, so an old tab, a bookmark or a history entry lands
# here -- and shown raw JSON it looks like a broken server. Self-contained:
# /static needs the very token this visitor doesn't have.
STALE_LINK_PAGE = """<!doctype html>
<html lang="en"><head><meta charset="utf-8">
<meta name="viewport" content="width=device-width, initial-scale=1">
<title>Link expired — duplicate review</title>
<style>
  body { margin: 0; min-height: 100vh; display: grid; place-items: center;
         background: #1a1a1a; color: #ffffff; font: 16px/1.38 system-ui, sans-serif; }
  main { max-width: 52ch; padding: 40px; }
  h1 { font-size: 24px; font-weight: 500; line-height: 1.17; margin: 0 0 12px; }
  p { color: #c2c2c2; margin: 0 0 12px; }
  code { color: #ffffff; }
</style></head>
<body><main>
<h1>This link doesn't open the review</h1>
<p>Each run of find-duplicates prints a new address with its own token, so a tab,
bookmark or history entry from an earlier run stops working.</p>
<p>Copy the current <code>Open:</code> address from the terminal (or log) where
find-duplicates is running. If it has stopped, start it again there.</p>
</main></body></html>
"""

# The formats a browser can't render natively -- everything else in
# duplicates_core.IMAGE_EXTS (jpg/png/webp/bmp) is served as-is via
# /api/full; these need transcoding to JPEG on the fly. TIFF counts: only
# Safari decodes it, and a failed zoom swap leaves the file judged on its
# upscaled stage render.
TRANSCODE_EXTS = {".heic", ".heif", ".tif", ".tiff"}


def _needs_transcode(path: Path) -> bool:
    """Also any non-JPEG carrying an EXIF rotation: every browser rotates a
    JPEG by its tag, but Chrome leaves a WebP sideways, and the stage it
    replaces on zoom is upright. A JPEG keeps its original bytes, since
    re-encoding would muddy the 1:1 comparison zoom exists for."""
    suffix = path.suffix.lower()
    if suffix in TRANSCODE_EXTS:
        return True
    if suffix in {".jpg", ".jpeg"}:
        return False
    try:
        with PILImage.open(path) as img:
            return img.getexif().get(0x0112, 1) != 1  # header only, no decode
    except Exception:  # noqa: BLE001 -- unreadable: serve as-is, as before
        return False

# The browser UI shows one candidate at a time at display scale (see the
# direction contract in static/index.html), so it needs a render well above
# PREVIEW_MAX_SIDE's 800px -- upscaling a 800px preview to fill a 1400px
# stage blurs away the exact sharpness difference the stage exists to show.
# PREVIEW_MAX_SIDE is used elsewhere (thumbnail size) and deliberately
# tuned, so this is a separate size rather than a bump of it.
STAGE_MAX_SIDE = 1600


@dataclass
class ScanParams:
    directory: Path
    threshold: int
    recursive: bool
    dest_dir: Path
    dry_run: bool

    def dest_is_default(self) -> bool:
        """True when dest is the directory's own _duplicates/ -- the scan
        panel then leaves its field blank so the destination follows a
        changed directory instead of pointing every later scan's moves at
        the first directory's folder."""
        return self.dest_dir == self.directory / "_duplicates"


@dataclass
class Session:
    """All server-side state for one scan session. Guarded by `lock` for
    every read/write of groups/manifest/status/thumb_cache -- route handlers
    run on the asyncio event loop thread, but a scan's progress_callback and
    completion callback run from a background executor thread (see
    _launch_scan), so this can't rely on the single-threaded-event-loop
    assumption a plain asyncio app would get for free."""

    params: ScanParams
    groups: list[Group] = field(default_factory=list)
    manifest: list[dict] = field(default_factory=list)
    status: str = "idle"  # idle | scanning | ready | error
    # True while a scan is publishing groups into `groups` live rather than
    # swapping a finished list in at the end (see _launch_scan's `stream`).
    # Only the startup scan streams: it appends to an empty list and resets
    # nothing at the end, so an index handed out mid-scan keeps addressing the
    # same group and the manifest survives. A rescan can't offer that -- its
    # on_done replaces groups and manifest wholesale -- so it stays blocking.
    streaming: bool = False
    error: str | None = None
    # Keyed (generation, group, file, max_side): the switcher strip's 800px
    # previews and the stage's 1600px renders of the same file are both cached
    # here, and a (group, file) key alone would serve whichever was rendered
    # first for both sizes. The generation is part of the key because a render
    # runs outside the lock -- a rescan finishing mid-render must not let stale
    # bytes land in the fresh cache under a key the new groups also use.
    image_cache: dict[tuple[int, int, int, int], bytes] = field(default_factory=dict)
    # The scan caches use path and file version (see duplicates_core's
    # _file_version). Unlike image_cache above, these deliberately
    # SURVIVE a rescan and are never reset in on_done -- reusing them is the
    # entire reason the control panel's rescan button is fast on a large
    # library, since a rescan after confirming a few groups re-encounters
    # thousands of unchanged files. Don't "fix" the missing reset. They hold
    # no file handles and nothing on disk: process exit is the only eviction,
    # which is also what keeps them from ever going stale across a code
    # change. Growth is bounded by distinct paths seen this process (a few
    # tens of bytes each for hashes; the analyze cache only ever sees files
    # that landed in a group, not the whole library).
    hash_cache: dict[str, dict] = field(default_factory=dict)
    analyze_cache: dict[str, dict] = field(default_factory=dict)
    # Bumped on every successful scan swap. (i, j) indices get reused across
    # rescans for different images, and the browser's own HTTP cache doesn't
    # know that -- the frontend appends ?g=<generation> to thumb/full URLs
    # so a rescan's new photo at group 3 slot 0 doesn't render as the old
    # one still sitting in the browser's image cache under the same URL.
    # Starts at the launch time in ms, not 0, for the same reason across
    # runs: restarting at 1 made /api/full/0/0?g=1 a different photo every
    # session, and a tab left open across a restart could confirm with a g
    # the new process still accepted.
    generation: int = field(default_factory=lambda: time.time_ns() // 1_000_000)
    lock: Lock = field(default_factory=Lock)
    # Separate lock for progress: updated frequently from the scan's worker
    # thread and polled frequently by the SSE endpoint -- keeping it apart
    # from the main lock means a long-running /api/group/confirm move can't
    # stall progress-bar updates for an unrelated in-flight scan, and vice
    # versa.
    progress_lock: Lock = field(default_factory=Lock)
    progress: dict = field(default_factory=lambda: {"label": "", "done": 0, "total": 0})
    progress_seq: int = 0
    # What the scan behind `groups` found: {"images", "unreadable"} (see
    # build_groups' *stats*). Swapped in with the groups it describes -- live
    # for a streaming scan, at on_done for a rescan.
    scan_stats: dict = field(default_factory=dict)
    # Groups confirmed by trusting a folder rather than one at a time. They
    # are left out of the folder tally (trust_offers' *exclude*) -- a folder
    # trusted with 300 groups must not count them as 300 more wins -- until
    # the reviewer confirms, skips or undoes one by hand, which makes it
    # their own decision again. Indices, so a rescan's swap resets it.
    bulk_confirmed: set[int] = field(default_factory=set)
    # (group, its duplicates_core.contest()) per index of `groups`. A
    # group's paths never change, and building these was most of what
    # /api/state's trust offer cost on a big library. The group is held to
    # check identity: an entry whose group is no longer at that index (a
    # rescan swapped the list) is rebuilt, never trusted.
    contest_cache: list[tuple[Group, Contest]] = field(default_factory=list)
    # Groups the reviewer confirmed, skipped or undid by hand. An undo puts a
    # group back to pending looking untouched, and the trust must not take
    # it straight back: that was the reviewer saying no.
    hand_decided: set[int] = field(default_factory=set)
    # Bumped by every hand decision that can move the trust tally (confirm,
    # skip, undo). A trust batch releases the lock between groups, so it
    # checks this and, if it moved, whether its folder still qualifies.
    evidence_rev: int = 0
    # One bulk action at a time: two would interleave group by group, and
    # Keep one of each could move the files in a folder being trusted.
    bulk_running: bool = False


def _trust_offers(session: Session) -> list[dict]:
    """Folders the review page may offer to trust (duplicates_core's
    trust_offers). Only a recursive scan has more than one folder to
    choose between. Caller must hold session.lock."""
    if not session.params.recursive:
        return []
    groups, root, cache = session.groups, session.params.directory, session.contest_cache
    del cache[len(groups):]
    for i, g in enumerate(groups):
        if i == len(cache):
            cache.append((g, contest(g, root)))
        elif cache[i][0] is not g:
            cache[i] = (g, contest(g, root))
    return trust_offers(
        groups, root, session.bulk_confirmed, contests=[c for _, c in cache],
        applied=_applied(session), hand_decided=session.hand_decided,
    )


def _applied(session: Session) -> dict[int, set[str]]:
    """Per group, the paths its manifest entry kept -- what's on disk."""
    return {m["group"]: {m["kept"], *m.get("also_kept", [])} for m in session.manifest}


# A bulk confirm moves files for hundreds of groups. It runs on a worker
# thread and takes the session lock one group at a time, so the page's other
# requests -- every one of which takes the lock on the event loop -- wait for
# one group's move, not the whole batch. The pause after each group is what
# lets them in: threading.Lock isn't fair, and a thread that releases and
# re-takes it at once starves every waiter until it's done.
BULK_YIELD_SECONDS = 0.001


def _apply_bulk(
    session: Session, plan: list[tuple[int, list[int] | None]], generation: int,
    still_wanted, mark_bulk: bool, replan=None, evidence_rev: int | None = None,
) -> dict:
    """Confirm each (group, files to keep) in *plan* -- None keeps the
    group's own pick and pins. Each group is checked again under the lock
    (*still_wanted(i, g)*): between two groups the reviewer may have
    decided or started on one by hand, and that one is theirs now. A rescan
    starting, or one swapping the groups, stops the batch where it is.

    As /confirm does for a pending group, each is unapplied first: a
    confirm that failed partway left an entry for the files it did move,
    and apply_pick drops stale entries unread. A group that fails gets its
    pick and pins put back, or they would read as the reviewer's start on
    it and a retry would pass it over; the files it did move stay on
    record for that retry's unapply. One group's failure doesn't stop the
    rest.

    *replan()*, if given, is asked whenever session.evidence_rev has moved
    from *evidence_rev* (read by the caller under the same lock hold as its
    plan -- read here, on the worker thread, it would miss a decision
    landing in between) or from when it last asked. A hand decision between
    two groups can take away the record the batch runs on (replan() returns
    None: stop), or just some groups of it -- a folder outside that has now
    won too, a subfolder that has now lost -- and replan() returns the plan
    as it stands, {group: files to keep}: a group no longer in it, or no
    longer keeping the same files, is left alone. "stopped" says why:
    "rescan", "evidence", "shutdown", or None for a batch that ran to the
    end."""
    totals = {"confirmed": 0, "files_moved": 0, "bytes_moved": 0}
    failures: list[dict] = []
    seen_rev = session.evidence_rev if evidence_rev is None else evidence_rev
    stopped = None
    current: dict[int, list[int]] | None = None  # replan()'s latest, once asked

    def one(i: int, keep: list[int] | None) -> str | None:
        nonlocal seen_rev, current
        if shutting_down.is_set():
            # Ctrl-C or Quit: uvicorn waits for this request, and the rest
            # of a long batch would hold the exit back.
            return "shutdown"
        if session.generation != generation or (session.status == "scanning" and not session.streaming):
            return "rescan"
        if replan is not None and session.evidence_rev != seen_rev:
            seen_rev = session.evidence_rev
            current = replan()
            if current is None:
                return "evidence"
        if current is not None and current.get(i) != keep:
            return None
        g = session.groups[i]
        if not still_wanted(i, g):
            return None
        p = session.params
        before = (g.current_pick, list(g.also_keep))
        if keep is not None:
            # Pinned before the move, so apply_group skips them.
            g.also_keep = keep[1:]
        pick = g.current_pick if keep is None else keep[0]
        sizes = {str(path): int(r["file_size"]) for path, r in zip(g.paths, g.results)}
        try:
            unapply_fully(session.manifest, i)
            apply_pick(
                g, i, pick, p.dest_dir, p.dry_run, session.manifest,
                recursive=p.recursive, scan_root=p.directory,
            )
        except Exception as exc:  # noqa: BLE001 -- one group's failure must not stop the rest
            g.current_pick, g.also_keep = before
            failures.append({"group": i, "error": str(exc)})
            return None
        if mark_bulk:
            session.bulk_confirmed.add(i)
        totals["confirmed"] += 1
        entry = next(m for m in session.manifest if m["group"] == i)
        totals["files_moved"] += len(entry["moved"])
        totals["bytes_moved"] += sum(sizes.get(m["from"], 0) for m in entry["moved"])
        return None

    for i, keep in plan:
        with session.lock:
            stopped = one(i, keep)
        if stopped:
            break
        # After every group, failed or skipped too: a run of failures (a
        # full disk) would otherwise hold the lock back to back.
        time.sleep(BULK_YIELD_SECONDS)
    return {**totals, "failed": len(failures), "failures": failures, "stopped": stopped}


def _claim_bulk(session: Session) -> None:
    """Take the session's one bulk slot, or refuse. Caller holds the lock and
    releases the slot when its batch ends. 400, not 409: the page reads 409
    as "a rescan replaced the groups"."""
    if session.bulk_running:
        raise HTTPException(400, "another bulk action is still running; try again when it finishes")
    session.bulk_running = True


def unapply_fully(manifest: list[dict], group_index: int) -> None:
    """unapply, then refuse to go on if a move it couldn't put back still has
    its file sitting in _duplicates/: its original path is now taken by
    another file, and the apply_pick that follows would drop that record
    unread -- leaving a file nothing can undo. A move whose file is gone
    from _duplicates/ (deleted there, or put back by hand) has nothing left
    to protect, and its record is let go as before."""
    unapply(manifest, group_index)
    stuck = (
        m for entry in manifest if entry["group"] == group_index and not entry["dry_run"]
        for m in entry["moved"]
    )
    if any(Path(m["to"]).exists() for m in stuck):
        raise RuntimeError(
            "files an earlier attempt moved couldn't all be put back (something now sits at their "
            "original path), so this group was left as it is"
        )


def _decided(session: Session, i: int, g: Group, **extra) -> JSONResponse:
    """A group route's response after it changed something: the group, plus
    the trust offer, since every decision can move the tally -- the page
    has no other way to learn the offer changed short of a reload. Caller
    must hold session.lock."""
    return JSONResponse({
        **_group_detail(session, i, g), **extra,
        "trust": next(iter(_trust_offers(session)), None),
    })


# A scan runs here rather than in the loop's default executor: asyncio's
# shutdown joins the default executor's threads, so a Ctrl-C mid-scan would
# hang until the whole scan finished. Sized 1 -- only one scan runs at a time.
_scan_executor = ThreadPoolExecutor(max_workers=1, thread_name_prefix="scan")


# Set from the signal handler in find_duplicates.main(). An open
# /api/progress stream would otherwise keep uvicorn's graceful shutdown
# waiting on it for the rest of an in-flight scan; polling this lets the
# stream end itself instead of being cancelled on a timeout.
shutting_down = Event()


def request_exit() -> None:
    """Stop the whole process, as POST /api/quit asks. Sends this process
    the same SIGINT Ctrl-C would: uvicorn's handler ends the SSE streams,
    lets in-flight requests (a file move) finish, and returns from serve()
    into find_duplicates.main()'s exit -- the path tests/test_shutdown.py
    already covers. os.kill rather than signal.raise_signal because a sync
    background task runs on a worker thread, and raise_signal would fire
    there; a process-directed signal reaches the main thread.

    Patched out in tests -- an unpatched call would stop the test runner."""
    shutting_down.set()
    print("Stopped from the review page.", flush=True)
    os.kill(os.getpid(), signal.SIGINT)


def _launch_scan(
    session: Session, params: ScanParams, loop: asyncio.AbstractEventLoop,
    stream: bool = False,
) -> None:
    """Runs build_groups() in the default executor (a thread pool) so the
    event loop stays responsive to other requests while a scan is in
    flight, then swaps the result into *session* -- but only on success;
    a failed scan leaves the previous groups/manifest/status untouched
    except for the error message, so a bad rescan (e.g. a typo'd directory)
    doesn't wipe out a review already in progress.

    With *stream* (the startup scan only -- see Session.streaming), groups
    are appended to session.groups as build_groups finishes each one, and
    on_done swaps nothing: params and generation are set up front instead,
    and the review can begin on group 1 while the rest of the library is
    still being analyzed. A stream that fails partway keeps whatever it
    already published and sets session.error alongside it -- there is no
    previous state to protect on a startup scan, and half a review beats
    none. The frontend's error notice renders independently of whether
    groups exist, so that failure is still visible."""

    def progress_cb(label: str, done: int, total: int) -> None:
        with session.progress_lock:
            session.progress = {"label": label, "done": done, "total": total}
            session.progress_seq += 1

    def group_cb(group: Group) -> None:
        # Runs on the scan executor thread, like progress_cb -- hence the
        # lock. Append-only by contract (see build_groups' group_callback):
        # never reorder or replace what's already here.
        with session.lock:
            session.groups.append(group)

    stats: dict = {}

    def run_scan() -> list[Group]:
        # Safe to hand these to the executor thread unlocked: /api/scan
        # rejects a second scan while one is running, so this is the only
        # writer, and no route handler reads them.
        return build_groups(
            params.directory, params.threshold, recursive=params.recursive,
            dest_dir=params.dest_dir, progress_callback=progress_cb,
            hash_cache=session.hash_cache, analyze_cache=session.analyze_cache,
            group_callback=group_cb if stream else None, stats=stats,
        )

    def on_done(fut: "asyncio.Future[list[Group]]") -> None:
        with session.lock:
            # `stream`, not session.streaming: reading the flag back happens to
            # agree today only because /api/scan refuses to start while one is
            # running. Taking it from the closure keeps a rescan's on_done from
            # silently skipping its group swap if that guard ever loosens.
            session.streaming = False
            try:
                groups = fut.result()
            except Exception as exc:  # noqa: BLE001 -- surface any scan failure as session.error
                session.status = "error"
                session.error = str(exc)
                return
            if not stream:
                session.params = params
                session.scan_stats = stats
                session.groups = groups
                session.manifest = []
                session.bulk_confirmed = set()
                session.hand_decided = set()
                # The scan root may have changed with the groups.
                session.contest_cache = []
                session.image_cache = {}
                session.generation += 1
            session.status = "ready"
            session.error = None

    if stream:
        # Both have to be live before the first group is published: the
        # client renders against params, and every image URL carries the
        # generation. Bumped once here rather than in on_done so it stays
        # stable for the whole streaming scan -- the indices never change
        # under the client, so nothing needs to be re-fetched at the end.
        with session.lock:
            session.params = params
            session.scan_stats = stats
            session.generation += 1
            session.streaming = True
    with session.progress_lock:
        session.progress = {"label": "", "done": 0, "total": 0}
        session.progress_seq += 1
    future = loop.run_in_executor(_scan_executor, run_scan)
    future.add_done_callback(on_done)


def _display_path(session: Session, path: Path) -> str:
    """Filename alone is ambiguous under --recursive (two subdirectories
    can each hold an IMG_1234.jpg), so show the path relative to the scan
    root instead."""
    if session.params.recursive:
        try:
            return str(path.relative_to(session.params.directory))
        except ValueError:
            return path.name
    return path.name


def _reclaim(g: Group) -> int:
    """Bytes confirming would move out: every file outside the kept set."""
    kept = g.kept_indices()
    return sum(int(r["file_size"]) for j, r in enumerate(g.results) if j not in kept)


def _group_summary(session: Session, i: int, g: Group) -> dict:
    return {
        "index": i,
        "status": g.status,
        "file_count": len(g.paths),
        "current_pick": g.current_pick,
        "also_keep": sorted(g.also_keep),
        "suggested_idx": g.suggested_idx,
        "is_close_call": g.is_close_call,
        # The queue row's label: a row that says only "4 files" can't be
        # told from the next one. The kept file's name, and what confirming
        # would free -- both follow a re-pick.
        "name": _display_path(session, g.paths[g.current_pick]),
        "reclaim": _reclaim(g),
        "identical": g.all_identical,
    }


def _require_not_scanning(session: Session) -> None:
    """A rescan's on_done swaps session.groups/manifest wholesale on
    success. A pick/confirm/skip that lands mid-scan (multi-tab, or a
    control-panel rescan fired while reviewing) would mutate/move files
    against groups that are about to be replaced -- the move itself would
    still be real and non-destructive (files land in dest_dir, never
    deleted), but the manifest entry recording it would be wiped by the
    swap, breaking the "manifest reflects filesystem state for the
    session" invariant unapply relies on. Caller must hold session.lock.

    A streaming scan is exempt: it only ever appends to session.groups and
    resets neither groups nor manifest at the end, so none of that applies
    and reviewing while it runs is the whole point. This guards the
    pick/confirm/skip routes only -- /api/scan has its own "already
    running" check, which must keep rejecting a rescan fired mid-stream."""
    if session.status == "scanning" and not session.streaming:
        raise HTTPException(409, "a scan is in progress; try again once it finishes")


# Renders run on to_thread's pool (~14 threads), and opening one group asks
# for a stage render and a thumb per candidate plus the next group's prefetch:
# a dozen decodes at ~0.8 GB each on 100 MP progressive JPEGs, uncounted by
# the scan's analyze budget. Two at a time keeps memory bounded and still
# overlaps one decode with another's encode.
RENDER_SLOTS = BoundedSemaphore(2)


def _render_scaled_jpeg(path: Path, max_side: int, quality: int) -> bytes:
    """JPEG bytes of *path* fitted inside a *max_side* box, or a neutral gray
    placeholder of that size if the file can't be decoded -- same contract as
    duplicates_core.make_thumbnail, with the size as a parameter so the
    switcher strip (PREVIEW_MAX_SIDE) and the stage (STAGE_MAX_SIDE) share
    one code path instead of drifting apart."""
    with RENDER_SLOTS:
        try:
            img = PILImage.open(path)
            # JPEG only (a no-op elsewhere): libjpeg decodes at 1/2-1/8 scale,
            # still >= 2x the box like thumbnail()'s own reducing_gap. A 100 MP
            # file otherwise decodes all of itself for an 800 px preview.
            img.draft("RGB", (2 * max_side, 2 * max_side))
            # analyze() lays the file out the way cv2.imread reads it, EXIF
            # orientation applied, and the browser rotates /api/full the same
            # way. Unrotated, a phone photo rendered sideways and stretched,
            # then flipped upright the moment zoom swapped in the full file.
            # After draft(): the transpose loads the pixels. In place, or an
            # unrotated full-size HEIC/PNG is copied for nothing.
            ImageOps.exif_transpose(img, in_place=True)
            img = img.convert("RGB")
            img.thumbnail((max_side, max_side))
        except Exception:  # noqa: BLE001 -- an undecodable file must not 500 the review
            img = PILImage.new("RGB", (max_side, max_side), THUMBNAIL_FAILURE_COLOR)
    buf = io.BytesIO()
    img.save(buf, format="JPEG", quality=quality)
    return buf.getvalue()


def _group_detail(session: Session, i: int, g: Group) -> dict:
    return {
        **_group_summary(session, i, g),
        "paths": [_display_path(session, p) for p in g.paths],
        # Numeric siblings of the formatted METRIC_ROWS strings below. The
        # stage needs real numbers -- pixel dimensions to size its 1:1 zoom
        # layer, byte counts and scores for the candidate strip -- and
        # re-parsing the display strings would couple the frontend to their
        # formatting. Explicit int()/float(): these come off numpy-derived
        # analyze() results, and a numpy scalar in a JSON response is the bug
        # is_close_call's bool() cast exists to prevent.
        "dimensions": [[int(r["dimensions"][0]), int(r["dimensions"][1])] for r in g.results],
        "sizes": [int(r["file_size"]) for r in g.results],
        "size_labels": [humansize(r["file_size"]) for r in g.results],
        "scores": [float(r["quality_score"]) for r in g.results],
        # Only meaningful for a confirmed group: True once its current_pick
        # has diverged from what the manifest says is actually on disk, which
        # is what the frontend's "confirm again to apply it" line keys off.
        # (For a pending group there's no manifest entry at all, so this is
        # trivially True and the frontend ignores it -- same condition
        # confirm_group re-checks server-side before moving anything.)
        "needs_reapply": bool(pick_needs_reapply(session.manifest, i, g)),
        # Per file: the first earlier file with the same bytes, or None. The
        # stage tags those copies, so nobody compares a file with itself.
        "identical_to": list(g.identical_to) or [None] * len(g.paths),
        "all_identical": g.all_identical,
        # direction/kind are structured alongside the display label so the
        # frontend never has to re-derive a row's meaning by pattern-matching
        # `label` text -- see MetricRow's docstring in duplicates_core.py.
        "metrics": [
            {"label": row.label, "values": [row.fn(r) for r in g.results], "direction": row.direction, "kind": row.kind}
            for row in METRIC_ROWS
        ],
    }


def _typed_path(raw: str, what: str) -> Path:
    """A path as a person types or pastes it into the scan panel -- on
    whatever machine the browser is on, though it's read on this one.
    Surrounding whitespace and quotes are dropped (a pasted path often
    carries one or the other) and ~ is expanded. A relative path is
    refused: it would resolve against this process's working directory,
    which a reviewer on another machine has no way to see."""
    text = raw.strip()
    if len(text) >= 2 and text[0] == text[-1] and text[0] in "'\"":
        text = text[1:-1]
    path = Path(text).expanduser()
    if not path.is_absolute():
        raise HTTPException(
            400, f"'{text}' isn't a full path. Paths are read on the machine running "
            f"find-duplicates, so start the {what} with / or ~.",
        )
    return path


class ScanRequest(BaseModel):
    directory: str
    # 0-64 matches the CLI's _threshold_arg validation (max Hamming distance
    # over a 64-bit hash) -- Pydantic rejects out-of-range values with a 422
    # before this ever reaches build_groups.
    threshold: int = Field(default=DEFAULT_HASH_THRESHOLD, ge=0, le=64)
    recursive: bool = False
    dest: str | None = None
    dry_run: bool = False


class PickRequest(BaseModel):
    idx: int


class KeepRequest(BaseModel):
    idx: int
    keep: bool


class TrustRequest(BaseModel):
    folder: str
    # The offer's plan fingerprint, as the armed button showed it. When given,
    # the trust only goes ahead if the plan recomputed when the request lands
    # is still exactly that one: a pick or a streamed group in between can
    # change it, even with the counts left the same.
    plan: str | None = None


def create_app(initial_params: ScanParams, token: str) -> FastAPI:
    session = Session(initial_params)

    @asynccontextmanager
    async def lifespan(app: FastAPI):
        # /api/scan sets this before calling _launch_scan; the initial scan
        # needs the same, for two reasons. A client loading the page mid-scan
        # must see "scanning" (not the "idle" default) or it never opens the
        # SSE connection that tells it when the scan finishes. And the guards
        # keyed off this status are what stop /api/scan from launching a
        # second concurrent build_groups over the same caches while the
        # startup scan is still running, with both on_done callbacks racing
        # to swap groups in.
        session.status = "scanning"
        # stream=True: only the startup scan can publish groups live, since
        # it starts from an empty session there's nothing to protect. A
        # control-panel rescan below stays swap-at-the-end.
        _launch_scan(session, session.params, asyncio.get_running_loop(), stream=True)
        yield

    app = FastAPI(lifespan=lifespan)
    app.state.token = token
    app.state.session = session  # exposed for tests; route handlers close over `session` directly

    def require_token(request: Request) -> str:
        """Accepts the token either as a query param (the initial tokened
        URL) or the fd_token cookie (set by GET / on first load) -- an <img
        src> can't carry an Authorization header, so image endpoints need
        the cookie path to work at all. secrets.compare_digest for a
        constant-time check even though the stakes here (LAN, single user)
        are low."""
        supplied = request.query_params.get("token") or request.cookies.get(COOKIE_NAME)
        if supplied is None or not secrets.compare_digest(supplied, app.state.token):
            raise HTTPException(status_code=401, detail="missing or invalid token")
        return supplied

    @app.get("/")
    async def index(request: Request) -> Response:
        try:
            token = require_token(request)
        except HTTPException:
            # A person is reading this one, not a script: see STALE_LINK_PAGE.
            return HTMLResponse(STALE_LINK_PAGE, status_code=401, headers=NO_CACHE)
        resp = FileResponse(STATIC_DIR / "index.html", headers=NO_CACHE)
        # strict, not lax: entry is always via the printed ?token= URL, so no
        # cross-site navigation ever needs to arrive already authenticated.
        resp.set_cookie(COOKIE_NAME, token, httponly=True, samesite="strict")
        return resp

    @app.get("/api/state")
    async def get_state(_: str = Depends(require_token)) -> JSONResponse:
        with session.lock:
            return JSONResponse({
                "status": session.status,
                # "scanning" alone doesn't say whether the groups below are
                # reviewable: a streaming scan's are, a rescan's are about to
                # be replaced. The frontend unlocks decisions off this.
                "streaming": session.streaming,
                "error": session.error,
                "generation": session.generation,
                "params": {
                    "directory": str(session.params.directory),
                    "threshold": session.params.threshold,
                    "recursive": session.params.recursive,
                    "dest": str(session.params.dest_dir),
                    "dest_is_default": session.params.dest_is_default(),
                    "dry_run": session.params.dry_run,
                },
                "groups": [_group_summary(session, i, g) for i, g in enumerate(session.groups)],
                # None until the scan has listed its directory.
                "scan": dict(session.scan_stats) or None,
                # The folder the queue offers to trust, or None. One at a
                # time: once it's trusted, the next one (if any) comes up.
                "trust": next(iter(_trust_offers(session)), None),
            })

    @app.get("/api/metrics-info")
    async def get_metrics_info(_: str = Depends(require_token)) -> JSONResponse:
        """The help sheet's scoring list, in the ledger's own words. A metric
        counts if any file in this session produced a value for it (before
        any result, every non-optional one is assumed to); `share` is its
        part of the score among the counting ones, since score_group rescales
        the weights over whatever is present."""
        with session.lock:
            results = [r for g in session.groups for r in g.results]

        def counts(key: str) -> bool:
            if not results:
                return key not in OPTIONAL_METRICS
            return any(r.get(key) is not None and math.isfinite(r[key]) for r in results)

        labels = {row.key: row.label for row in METRIC_ROWS if row.key}
        active = {k for k in METRIC_WEIGHTS if counts(k)}
        total = sum(abs(METRIC_WEIGHTS[k]) for k in active) or 1.0
        metrics = [
            {
                "key": k, "label": labels[k], "direction": 1 if w > 0 else -1,
                "description": METRIC_DESCRIPTIONS[k], "counts": k in active,
                "share": abs(w) / total if k in active else None,
            }
            for k, w in sorted(METRIC_WEIGHTS.items(), key=lambda kw: -abs(kw[1]))
        ]
        return JSONResponse({"metrics": metrics})

    @app.get("/api/group/{i}")
    async def get_group(i: int, _: str = Depends(require_token)) -> JSONResponse:
        with session.lock:
            if not (0 <= i < len(session.groups)):
                raise HTTPException(404, "no such group")
            return JSONResponse(_group_detail(session, i, session.groups[i]))

    def _cached_render(i: int, j: int, max_side: int, quality: int) -> Response:
        with session.lock:
            if not (0 <= i < len(session.groups)):
                raise HTTPException(404, "no such group")
            g = session.groups[i]
            if not (0 <= j < len(g.paths)):
                raise HTTPException(404, "no such file in group")
            path = g.paths[j]
            generation = session.generation
            cached = session.image_cache.get((generation, i, j, max_side))
        if cached is None:
            # Rendering outside the lock keeps a slow HEIC transcode from
            # stalling every other request; only store the result if a rescan
            # hasn't swapped the groups out from under it in the meantime.
            cached = _render_scaled_jpeg(path, max_side, quality)
            with session.lock:
                if session.generation == generation:
                    session.image_cache[(generation, i, j, max_side)] = cached
        return Response(content=cached, media_type="image/jpeg")

    # Renders run on a worker thread (to_thread, like the name hint): a
    # 100 MP photo takes ~0.5 s, and on the loop that froze every other
    # request, keypress confirms included (tests/test_web_api.py).
    @app.get("/api/thumb/{i}/{j}")
    async def get_thumb(i: int, j: int, _: str = Depends(require_token)) -> Response:
        return await asyncio.to_thread(_cached_render, i, j, PREVIEW_MAX_SIDE, 85)

    @app.get("/api/stage/{i}/{j}")
    async def get_stage(i: int, j: int, _: str = Depends(require_token)) -> Response:
        """The review stage's image: the same file as /api/thumb rendered
        large enough to fill it without upscaling (see STAGE_MAX_SIDE), at a
        higher JPEG quality since this is the render the keeper decision is
        actually made on."""
        return await asyncio.to_thread(_cached_render, i, j, STAGE_MAX_SIDE, 92)

    @app.get("/api/full/{i}/{j}")
    async def get_full(i: int, j: int, _: str = Depends(require_token)) -> Response:
        with session.lock:
            if not (0 <= i < len(session.groups)):
                raise HTTPException(404, "no such group")
            g = session.groups[i]
            if not (0 <= j < len(g.paths)):
                raise HTTPException(404, "no such file in group")
            path = g.paths[j]
        if not path.exists():
            raise HTTPException(404, "file no longer exists on disk")
        if await asyncio.to_thread(_needs_transcode, path):
            def transcode() -> bytes:
                buf = io.BytesIO()
                with RENDER_SLOTS:
                    # Oriented like the stage render it replaces on zoom.
                    img = PILImage.open(path)
                    ImageOps.exif_transpose(img, in_place=True)
                    img.convert("RGB").save(buf, format="JPEG", quality=92)
                return buf.getvalue()
            return Response(content=await asyncio.to_thread(transcode), media_type="image/jpeg")
        # ?g= restarts every run, so this URL names a different file per
        # session; Last-Modified alone let Chrome reuse the old run's bytes.
        return FileResponse(path, headers=NO_CACHE)

    def _require_generation(session: Session, gen: int | None) -> None:
        """Reject a mutating request whose client is looking at a pre-rescan
        group set: its index i would still pass the bounds check but now
        addresses a different group, and confirm would move real files
        against it. An absent `g` is accepted (curl, older clients); the
        frontend sends it and treats 409 as "your view is stale, refresh".
        Checked before the bounds check -- a stale index is often out of
        range, and 404 tells the client the wrong thing. Caller must hold
        session.lock."""
        if gen is not None and gen != session.generation:
            raise HTTPException(409, "stale view; a rescan has replaced the groups, refresh state")

    @app.post("/api/group/{i}/pick")
    async def pick_group(
        i: int, body: PickRequest, gen: int | None = Query(default=None, alias="g"),
        _: str = Depends(require_token),
    ) -> JSONResponse:
        with session.lock:
            _require_not_scanning(session)
            _require_generation(session, gen)
            if not (0 <= i < len(session.groups)):
                raise HTTPException(404, "no such group")
            g = session.groups[i]
            if not (0 <= body.idx < len(g.paths)):
                raise HTTPException(400, "idx out of range")
            g.current_pick = body.idx
            # The pick is kept anyway; left pinned too, it would stay kept
            # after the next pick moves elsewhere (tests/test_keep_multiple.py).
            g.also_keep = [k for k in g.also_keep if k != body.idx]
            return _decided(session, i, g)

    @app.post("/api/group/{i}/keep")
    async def keep_group_file(
        i: int, body: KeepRequest, gen: int | None = Query(default=None, alias="g"),
        _: str = Depends(require_token),
    ) -> JSONResponse:
        """Pin (or unpin) file *idx* as kept alongside current_pick -- for a
        false positive the hash grouped with real duplicates. Stages only,
        like /pick: nothing moves until confirm, and on a confirmed group
        the change shows up as needs_reapply."""
        with session.lock:
            _require_not_scanning(session)
            _require_generation(session, gen)
            if not (0 <= i < len(session.groups)):
                raise HTTPException(404, "no such group")
            g = session.groups[i]
            if not (0 <= body.idx < len(g.paths)):
                raise HTTPException(400, "idx out of range")
            pins = set(g.also_keep)
            if body.keep:
                pins.add(body.idx)
            else:
                pins.discard(body.idx)
            g.also_keep = sorted(pins)
            return _decided(session, i, g)

    @app.post("/api/group/{i}/confirm")
    async def confirm_group(
        i: int, gen: int | None = Query(default=None, alias="g"),
        _: str = Depends(require_token),
    ) -> JSONResponse:
        """Retry-safe confirm sequence built on the duplicates_core
        primitives: only re-move files if the pick actually diverged from
        what's on disk when already confirmed; unapply-then-reapply (a
        no-op unless a prior attempt partially failed) for pending/skipped
        groups. The demotion out of "confirmed" before a re-apply is what
        makes a failed re-apply retryable: apply_group records kept=<the new
        pick> even when it raises partway through, so pick_needs_reapply
        would report False on the retry and the route would report success
        over half-moved files if the group were still "confirmed"."""
        with session.lock:
            _require_not_scanning(session)
            _require_generation(session, gen)
            if not (0 <= i < len(session.groups)):
                raise HTTPException(404, "no such group")
            g = session.groups[i]
            p = session.params
            # Before the attempt: a confirm that fails is still the reviewer
            # choosing this pick, and the trust must not decide it for them.
            session.hand_decided.add(i)
            session.evidence_rev += 1
            try:
                if g.status == "confirmed":
                    if pick_needs_reapply(session.manifest, i, g):
                        g.status = "pending"
                        unapply_fully(session.manifest, i)
                        apply_pick(
                            g, i, g.current_pick, p.dest_dir, p.dry_run, session.manifest,
                            recursive=p.recursive, scan_root=p.directory,
                        )
                elif g.status in ("pending", "skipped"):
                    unapply_fully(session.manifest, i)
                    apply_pick(
                        g, i, g.current_pick, p.dest_dir, p.dry_run, session.manifest,
                        recursive=p.recursive, scan_root=p.directory,
                    )
            except Exception as exc:
                # apply_pick's own apply_group leaves group.status alone on
                # a raise (stays whatever it was) -- surface the error
                # rather than swallowing it so the client can show it.
                raise HTTPException(500, f"failed to apply group {i}: {exc}") from exc
            # Only once it went through: confirmed by hand, it's the
            # reviewer's own decision now, not the trust's.
            session.bulk_confirmed.discard(i)
            return _decided(session, i, g)

    @app.post("/api/group/{i}/skip")
    async def skip_group(
        i: int, gen: int | None = Query(default=None, alias="g"),
        _: str = Depends(require_token),
    ) -> JSONResponse:
        """pending/confirmed -> skipped (unapplying first if confirmed),
        skipped -> pending (toggle back)."""
        with session.lock:
            _require_not_scanning(session)
            _require_generation(session, gen)
            if not (0 <= i < len(session.groups)):
                raise HTTPException(404, "no such group")
            g = session.groups[i]
            # Counted off the manifest, not the kept set: pins changed after
            # a confirm would otherwise misreport what actually came back.
            def on_disk_moved() -> int:
                entry = next((m for m in session.manifest if m["group"] == i), None)
                return len(entry["moved"]) if entry else 0
            before = on_disk_moved()
            if g.status in ("pending", "confirmed"):
                unapply(session.manifest, i)
                g.status = "skipped"
            elif g.status == "skipped":
                g.status = "pending"
            # After the unapply: one that raised leaves the group confirmed,
            # and still the trust's.
            session.bulk_confirmed.discard(i)
            session.hand_decided.add(i)
            session.evidence_rev += 1
            return _decided(session, i, g, restored=before - on_disk_moved())

    @app.post("/api/group/{i}/undo")
    async def undo_group(
        i: int, gen: int | None = Query(default=None, alias="g"),
        _: str = Depends(require_token),
    ) -> JSONResponse:
        """Undo keep: move this group's files back and reopen it as pending,
        so it can be decided again -- unlike /skip, which on a confirmed
        group restores the files but closes the group as skipped. The pick
        and pins stay as they were, so the reviewer picks up where they
        left off. `restored` counts files actually moved back (0 for a
        dry-run confirm), off the manifest like /skip's."""
        with session.lock:
            _require_not_scanning(session)
            _require_generation(session, gen)
            if not (0 <= i < len(session.groups)):
                raise HTTPException(404, "no such group")
            g = session.groups[i]
            entry = next((m for m in session.manifest if m["group"] == i), None)
            before = len(entry["moved"]) if entry and not entry["dry_run"] else 0
            unapply(session.manifest, i)
            entry = next((m for m in session.manifest if m["group"] == i), None)
            after = len(entry["moved"]) if entry and not entry["dry_run"] else 0
            g.status = "pending"
            session.bulk_confirmed.discard(i)
            session.hand_decided.add(i)
            session.evidence_rev += 1
            return _decided(session, i, g, restored=before - after)

    @app.post("/api/confirm-identical")
    async def confirm_identical(
        gen: int | None = Query(default=None, alias="g"),
        _: str = Depends(require_token),
    ) -> JSONResponse:
        """Confirm every pending group whose files are all byte-identical,
        keeping each one's current pick (and pins): keeping any one of the
        same bytes loses nothing, and a big library holds many such groups.
        Nothing else is touched -- a group that isn't all copies still
        needs a look. Applied by _apply_bulk: one group at a time off the
        event loop, and one group's failure (disk full, permission) leaves
        it pending while the rest go on, as in --auto."""
        with session.lock:
            _require_not_scanning(session)
            _require_generation(session, gen)
            _claim_bulk(session)
            plan = [(i, None) for i, g in enumerate(session.groups) if g.status == "pending" and g.all_identical]
            generation = session.generation
        try:
            result = await asyncio.to_thread(
                _apply_bulk, session, plan, generation,
                lambda i, g: g.status == "pending" and g.all_identical, False,
            )
        finally:
            session.bulk_running = False
        return JSONResponse(result)

    @app.post("/api/trust-folder")
    async def trust_folder(
        body: TrustRequest, gen: int | None = Query(default=None, alias="g"),
        _: str = Depends(require_token),
    ) -> JSONResponse:
        """Keep *folder*'s files in every pending group trust_plan picks out
        -- all of them, the best-ranked as the pick and the rest pinned --
        and move the files outside it. The folder must still be one /api/state offers:
        the client's view of the tally can be stale (another tab undid a
        win), and nothing short of the reviewer's own record should decide
        hundreds of groups. Each group goes through apply_pick like a
        single confirm -- dry run, the symlink guard and moves.log come with
        it -- in _apply_bulk, one group at a time off the event loop."""
        with session.lock:
            _require_not_scanning(session)
            _require_generation(session, gen)
            offer = next((o for o in _trust_offers(session) if o["folder"] == body.folder), None)
            # 400, not 409: the frontend reads 409 as "a rescan replaced the
            # groups" and reloads with that message.
            if offer is None:
                raise HTTPException(400, f"{body.folder}/ hasn't won enough of your groups to trust it")
            p = session.params
            folder = tuple(body.folder.split("/"))
            # A plain recompute rather than the cache: this runs once per
            # click, and what it moves must come from the paths as they are.
            plan = trust_plan(
                session.groups, p.directory, folder, exclude=session.bulk_confirmed,
                applied=_applied(session), hand_decided=session.hand_decided,
            )
            # Against the plan about to run, not the offer's copy of it.
            if body.plan is not None and body.plan != plan_fingerprint(plan):
                raise HTTPException(400, "the offer changed since you clicked; check it and click again")
            _claim_bulk(session)
            generation = session.generation
            evidence_rev = session.evidence_rev

        def replan() -> dict[int, list[int]] | None:
            # Under the lock (_apply_bulk asks between groups). None once the
            # folder no longer qualifies; else the plan as it stands -- {}
            # when the reviewer has simply taken the rest of it by hand.
            now = trust_plan(
                session.groups, p.directory, folder, exclude=session.bulk_confirmed,
                applied=_applied(session), hand_decided=session.hand_decided,
            )
            if now and not any(o["folder"] == body.folder for o in _trust_offers(session)):
                return None
            return dict(now)

        try:
            result = await asyncio.to_thread(
                _apply_bulk, session, plan, generation,
                lambda i, g: i not in session.hand_decided and undecided(g), True, replan,
                evidence_rev,
            )
        finally:
            session.bulk_running = False
        return JSONResponse({"folder": body.folder, **result})

    @app.post("/api/scan")
    async def start_scan(req: ScanRequest, _: str = Depends(require_token)) -> JSONResponse:
        directory = _typed_path(req.directory, "folder")
        if not directory.is_dir():
            raise HTTPException(
                400, f"'{directory}' isn't a folder on the machine running find-duplicates",
            )
        directory = directory.resolve()
        dest_dir = (
            _typed_path(req.dest, "destination").resolve() if req.dest and req.dest.strip()
            else directory / "_duplicates"
        )

        with session.lock:
            if session.status == "scanning":
                raise HTTPException(409, "a scan is already running")
            session.status = "scanning"
            session.error = None

        new_params = ScanParams(
            directory=directory, threshold=req.threshold, recursive=req.recursive,
            dest_dir=dest_dir, dry_run=req.dry_run,
        )
        _launch_scan(session, new_params, asyncio.get_running_loop())
        return JSONResponse({"status": "scanning"})

    @app.post("/api/quit")
    async def quit_app(_: str = Depends(require_token)) -> JSONResponse:
        """Stop the server from the page itself -- the review runs on a
        headless box or a NAS as often as on this machine, and there is no
        terminal to Ctrl-C there. No _require_not_scanning guard: Ctrl-C
        doesn't have one either, and quitting mid-scan loses nothing but the
        scan. The exit rides a background task so the response is written
        before the signal lands; the page needs it to draw its goodbye
        rather than a lost-connection error."""
        return JSONResponse({"status": "stopping"}, background=BackgroundTask(request_exit))

    @app.get("/api/progress")
    async def progress_stream(request: Request, _: str = Depends(require_token)) -> StreamingResponse:
        """Polling-based SSE: simpler than wiring cross-thread asyncio
        notification for what's fundamentally a low-frequency progress
        counter (see _launch_scan's comment on why progress updates happen
        on a worker thread, not the event loop). Closes the stream once the
        scan reaches a terminal status so a client doesn't hold a
        connection open forever after a scan finishes."""

        async def event_gen():
            last_seq = -1
            last_groups = -1
            while True:
                if shutting_down.is_set() or await request.is_disconnected():
                    break
                with session.progress_lock:
                    seq = session.progress_seq
                    progress = dict(session.progress)
                # Read outside both locks, like status already is: an int and
                # a list length, and taking session.lock under progress_lock
                # would be the only nested acquisition in the app.
                status = session.status
                n_groups = len(session.groups)
                if seq != last_seq or n_groups != last_groups or status != "scanning":
                    last_seq = seq
                    last_groups = n_groups
                    # groups: a streaming scan publishes as it goes, and this
                    # count growing is the client's cue to re-read /api/state.
                    yield f"data: {json.dumps({'status': status, 'groups': n_groups, **progress})}\n\n"
                    if status != "scanning":
                        break
                await asyncio.sleep(0.2)

        return StreamingResponse(event_gen(), media_type="text/event-stream")

    @app.get("/static/{path:path}")
    async def get_static(path: str, _: str = Depends(require_token)) -> Response:
        """A token-gated route rather than a StaticFiles mount: a mount can't
        carry Depends(require_token), and the README promises the token is
        required for every request. The browser reaches these from
        index.html's <link>/<script>, so the fd_token cookie GET / sets is
        what authenticates them. Not a BaseHTTPMiddleware guard -- that wraps
        StreamingResponse and would disturb /api/progress's disconnect
        handling."""
        target = (STATIC_DIR / path).resolve()
        if not target.is_relative_to(STATIC_DIR) or not target.is_file():
            raise HTTPException(404, "no such file")
        return FileResponse(target, headers=NO_CACHE)

    return app
