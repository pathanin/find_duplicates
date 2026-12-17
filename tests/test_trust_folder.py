"""Trusting a folder: keep its files in the rest of the pending groups.

On a recursive scan one folder often holds the originals and another the
exports or backups. Once the reviewer has kept only what was in one folder
every time it was up against another, the queue offers to keep that
folder's files in every remaining pending group -- hundreds of real file
moves from one click, so the rules for when it's offered and what it
touches are locked here:

  - trusting keeps *every* file a group has inside the folder (pick plus
    pins) and moves only the ones outside: two files of one folder grouped
    together are often a false positive, never the folder's to drop;
  - evidence is the kept set: all of it inside is a win, none of it a
    loss, both neither. Only the reviewer's own decisions count: not an
    all-identical group (its pick is the filename tie-break), and not a
    group the trust itself confirmed, or a folder would vouch for itself;
  - a folder is any directory below the root and holds everything beneath
    it, so Originals/ beats Exports/ across Originals/2019 vs Exports/2019;
  - a single loss disqualifies it, and it needs TRUST_MIN_WINS wins;
  - the plan leaves a group alone that the reviewer has decided or started
    on (a pin, a pick moved off the suggestion), or has no file there;
  - POST /api/trust-folder carries confirm-identical's guards (stale ?g=,
    mid-rescan), refuses a folder that doesn't currently qualify, moves
    nothing under dry run, and one group's failure doesn't stop the rest;
  - a group a failed trust left half-moved is unapplied before the retry
    re-applies it, or the files that first attempt moved drop out of the
    manifest (and the re-move of a file already gone raises).

Run: python3 tests/test_trust_folder.py
"""

import shutil
import sys
import tempfile
import threading
import time
from pathlib import Path
from unittest import mock

import cv2
import numpy as np
from fastapi.testclient import TestClient

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))
import duplicates_core as dc
import duplicates_web as web

TOKEN = "test-token-not-a-secret"
ROOT = Path("/library")


# --- core rules, on hand-built groups ------------------------------------------

def _group(rels: list[str], pick: int = 0, status: str = "pending", **kw) -> dc.Group:
    return dc.Group(
        paths=[ROOT / r for r in rels], results=[{"file_size": 10} for _ in rels], thumbnails=None,
        suggested_idx=kw.pop("suggested", 0), current_pick=pick, is_close_call=False,
        status=status, **kw,
    )


def _won(n: int, inside: str = "Originals", outside: str = "Exports") -> list[dc.Group]:
    return [_group([f"{inside}/a{i}.jpg", f"{outside}/a{i}.jpg"], status="confirmed") for i in range(n)]


def test_record_counts_only_contested_reviewed_groups() -> None:
    groups = _won(3) + [
        # Lost: the file outside Originals was kept.
        _group(["Originals/b.jpg", "Exports/b.jpg"], pick=1, status="confirmed"),
        # Kept in both folders: neither won.
        _group(["Originals/c.jpg", "Exports/c.jpg"], status="confirmed", also_keep=[1]),
        # Each of these says nothing about Originals:
        _group(["Originals/d.jpg", "Exports/d.jpg"], status="confirmed", all_identical=True),
        _group(["Originals/e.jpg", "Exports/e.jpg"], status="pending"),
        _group(["Originals/f.jpg", "Originals/f copy.jpg"], status="confirmed"),
        _group(["Originals/g.jpg", "Originals/x/g.jpg", "Exports/g.jpg"], status="confirmed"),
        # Two in Originals/ but the Exports file kept: both moved, a loss.
        _group(["Originals/h.jpg", "Originals/x/h.jpg", "Exports/h.jpg"], pick=2, status="confirmed"),
        # Both Originals files kept (a false positive), Exports moved: a win.
        _group(["Originals/k.jpg", "Originals/k2.jpg", "Exports/k.jpg"], also_keep=[1], status="confirmed"),
    ]
    record = dc.folder_record(groups, ROOT)
    # Wins: the three, g (kept one of its two, Exports moved) and k.
    assert record[("Originals",)] == [5, 2], record
    assert record[("Exports",)] == [2, 5], record
    # Originals/x lost g (its file moved) and h.
    assert record[("Originals", "x")] == [0, 2], record
    assert dc.folder_record(groups, ROOT, exclude={0, 1})[("Originals",)] == [3, 2]
    print("  ok  the tally scores each confirmed, non-identical group's kept set against every folder")


def test_folder_holds_its_subfolders() -> None:
    groups = [
        _group([f"Originals/{y}/p{y}.jpg", f"Exports/{y}/p{y}.jpg"], status="confirmed")
        for y in range(2015, 2015 + dc.TRUST_MIN_WINS)
    ] + [_group(["Originals/2030/new.jpg", "Exports/2030/new.jpg"])]
    offers = dc.trust_offers(groups, ROOT)
    assert offers and offers[0]["folder"] == "Originals", offers
    assert offers[0]["wins"] == dc.TRUST_MIN_WINS and offers[0]["groups"] == 1, offers
    # No year folder has more than one win, so the parent is the only offer.
    assert [o["folder"] for o in offers] == ["Originals"], offers
    print("  ok  Originals/ wins across year subfolders it shares with Exports/")


def test_offer_needs_enough_wins_and_no_loss() -> None:
    pending = [_group(["Originals/z.jpg", "Exports/z.jpg"])]
    few = _won(dc.TRUST_MIN_WINS - 1) + pending
    assert dc.trust_offers(few, ROOT) == [], "one win short must not offer"
    enough = _won(dc.TRUST_MIN_WINS) + pending
    assert [o["folder"] for o in dc.trust_offers(enough, ROOT)] == ["Originals"]
    lost = enough + [_group(["Originals/l.jpg", "Exports/l.jpg"], pick=1, status="confirmed")]
    assert dc.trust_offers(lost, ROOT) == [], "a single loss must disqualify the folder"
    lost_two = enough + [
        _group(["Originals/m.jpg", "Originals/y/m.jpg", "Exports/m.jpg"], pick=2, status="confirmed"),
    ]
    assert dc.trust_offers(lost_two, ROOT) == [], "keeping the other folder's file over two of its own is a loss"
    nothing_left = _won(dc.TRUST_MIN_WINS + 3)
    assert dc.trust_offers(nothing_left, ROOT) == [], "no pending group to decide: no offer"
    print("  ok  offered at TRUST_MIN_WINS wins, never after a loss or with nothing to decide")


def test_plan_leaves_started_and_ambiguous_groups() -> None:
    groups = _won(dc.TRUST_MIN_WINS) + [
        _group(["Exports/p.jpg", "Originals/p.jpg"]),                       # 5: decided, keeps idx 1
        _group(["Originals/q.jpg", "Exports/q.jpg"], also_keep=[1]),        # 6: pinned
        _group(["Originals/r.jpg", "Exports/r.jpg"], pick=1),               # 7: pick moved
        _group(["Originals/s.jpg", "Originals/s 2.jpg", "Exports/s.jpg"]),  # 8: keeps both inside
        _group(["Exports/t.jpg", "Backup/t.jpg"]),                          # 9: none inside
        _group(["Originals/u.jpg", "Exports/u.jpg"], status="skipped"),     # 10: not pending
        _group(["Originals/v.jpg", "Exports/v.jpg", "Backup/v.jpg"]),       # 11: decided, idx 0
    ]
    assert dc.trust_plan(groups, ROOT, ("Originals",)) == [(5, [1]), (8, [0, 1]), (11, [0])]
    offer = dc.trust_offers(groups, ROOT)[0]
    assert (offer["groups"], offer["files"], offer["bytes"]) == (3, 1 + 1 + 2, 40), offer
    assert offer["overrides"] == 1, "group 5's suggested pick is outside Originals"
    print("  ok  the plan keeps everything inside, and skips pinned, re-picked, none-inside and decided groups")


def test_wins_from_one_subfolder_dont_vouch_for_its_parent() -> None:
    """Every win of Photos/RAW/ is also a win of Photos/. Offering Photos/
    on those alone would let it decide Photos/Thumbnails/ groups that no
    decision of the reviewer's ever touched."""
    raw = _won(dc.TRUST_MIN_WINS, "Photos/RAW", "Exports")
    pending = [_group(["Photos/RAW/p.jpg", "Exports/p.jpg"]), _group(["Photos/Thumbnails/t.jpg", "Master/t.jpg"])]
    offers = dc.trust_offers(raw + pending, ROOT)
    assert [o["folder"] for o in offers] == ["Photos/RAW"], offers
    spread = raw[:3] + _won(2, "Photos/JPG", "Exports") + pending
    assert "Photos" in [o["folder"] for o in dc.trust_offers(spread, ROOT)], "wins over two subfolders qualify"
    print("  ok  a parent folder needs wins from more than one of its subfolders")


def test_wins_must_reach_the_branch_a_file_is_in() -> None:
    """Wins in Photos/2019/RAW/ and Photos/2020/RAW/ spread Photos/ over two
    years -- but at each year they all went to RAW/. A Photos/2019/Thumbs/
    file is somewhere no decision reached, so trusting Photos/ must not
    keep it over the Exports file the score preferred."""
    wins = [
        _group([f"Photos/{y}/RAW/x{k}.jpg", f"Exports/{y}/x{k}.jpg"], status="confirmed")
        for y in (2019, 2020) for k in range(3)
    ]
    thumbs = [_group([f"Exports/2019/t{k}.jpg", f"Photos/2019/Thumbs/t{k}.jpg"]) for k in range(4)]
    assert dc.trust_offers(wins + thumbs, ROOT) == [], "nothing the reviewer decided reaches Thumbs/"
    assert dc.trust_plan(wins + thumbs, ROOT, ("Photos",)) == []
    raw = [_group([f"Photos/2019/RAW/r{k}.jpg", f"Exports/2019/r{k}.jpg"]) for k in range(2)]
    fresh = [_group(["Photos/2031/RAW/n.jpg", "Exports/2031/n.jpg"])]  # a year never reviewed
    plan = dc.trust_plan(wins + thumbs + raw + fresh, ROOT, ("Photos",))
    assert [i for i, _ in plan] == [10, 11, 12], plan
    # A subfolder that has lost is never trusted through.
    lost = [_group(["Photos/2019/RAW/l.jpg", "Exports/2019/l.jpg"], pick=1, status="confirmed")]
    assert dc.trust_plan(wins + lost + raw, ROOT, ("Photos",)) == []
    # New siblings: Thumbs/ next to the years, or under a new year. The
    # years vary, so a new year is in reach; RAW/ never did, and no win
    # ever kept a file one level down.
    siblings = [
        _group(["Exports/t.jpg", "Photos/Thumbs/t.jpg"]),
        _group(["Exports/u.jpg", "Photos/2021/Thumbs/u.jpg"]),
        _group(["Photos/2021/RAW/v.jpg", "Exports/2021/v.jpg"]),
    ]
    assert [i for i, _ in dc.trust_plan(wins + siblings, ROOT, ("Photos",))] == [8], "only the RAW/ file"
    # Wins directly in Photos/ and in Photos/RAW/: two branches, but only one
    # subfolder name -- nothing varies, so Thumbs/ is still out of reach.
    mixed = [_group(["Photos/x.jpg", "Exports/x.jpg"], status="confirmed")] + [
        _group([f"Photos/RAW/y{k}.jpg", f"Exports/y{k}.jpg"], status="confirmed") for k in range(4)
    ]
    assert dc.trust_plan(mixed + [_group(["Exports/t.jpg", "Photos/Thumbs/t.jpg"])], ROOT, ("Photos",)) == []
    print("  ok  the plan only reaches branches the reviewer's wins went down")


def test_two_winners_meeting_are_left_for_review() -> None:
    """Originals/ and Phone/ have each beaten Exports/ every time. Where they
    meet, nothing the reviewer decided says which wins, so neither trust
    may decide it."""
    groups = _won(dc.TRUST_MIN_WINS) + _won(dc.TRUST_MIN_WINS, "Phone", "Exports") + [
        _group(["Originals/m.jpg", "Phone/m.jpg"]),
        _group(["Originals/e.jpg", "Exports/e.jpg"]),
        _group(["Phone/f.jpg", "Exports/f.jpg"]),
    ]
    n = 2 * dc.TRUST_MIN_WINS
    assert dc.trust_plan(groups, ROOT, ("Originals",)) == [(n + 1, [0])]
    assert dc.trust_plan(groups, ROOT, ("Phone",)) == [(n + 2, [0])]
    # A folder that has lost is no rival. Three tiers: Originals/ beats
    # Exports/ every time, and Exports/ once kept a photo over WhatsApp/.
    tiers = _won(dc.TRUST_MIN_WINS) + [
        _group(["Exports/c.jpg", "WhatsApp/c.jpg"], status="confirmed"),
        _group(["Originals/p.jpg", "Exports/p.jpg"]),
    ]
    assert dc.trust_plan(tiers, ROOT, ("Originals",)) == [(dc.TRUST_MIN_WINS + 1, [0])]
    assert [o["folder"] for o in dc.trust_offers(tiers, ROOT)] == ["Originals"]
    print("  ok  a group between two unbeaten folders is left for the reviewer, a beaten one is no rival")


def test_a_copy_of_what_was_kept_is_no_evidence() -> None:
    """Backup/IMG_1.jpg and Originals/IMG_1.jpg are the same bytes, beside a
    smaller export. The suggestion is whichever name sorts first; confirming
    it says the full-size file beats the export, nothing about Backup/
    against Originals/. Counted, Originals/ took a loss that barred it for
    good and Backup/ a win it didn't earn."""
    copies = _group(
        ["Backup/i.jpg", "Originals/i.jpg", "Exports/i_small.jpg"], status="confirmed",
        identical_to=[None, 0, None],
    )
    groups = _won(dc.TRUST_MIN_WINS) + [copies, _group(["Originals/p.jpg", "Exports/p.jpg"])]
    record = dc.folder_record(groups, ROOT)
    assert record[("Originals",)] == [dc.TRUST_MIN_WINS, 0], record
    assert ("Backup",) not in record, record
    assert record[("Exports",)] == [0, dc.TRUST_MIN_WINS + 1], "the export still lost"
    assert [o["folder"] for o in dc.trust_offers(groups, ROOT)] == ["Originals"]
    print("  ok  a folder holding a copy of the kept file neither wins nor loses")


def test_evidence_is_what_was_applied() -> None:
    """A confirmed group's pick follows the stage the moment the reviewer
    flips to look at another file, before any reconfirm. Read off the
    group, a glance at the Originals file in a group decided for Exports
    would erase the loss."""
    groups = _won(dc.TRUST_MIN_WINS) + [
        _group(["Originals/l.jpg", "Exports/l.jpg"], pick=1, status="confirmed"),
        _group(["Originals/p.jpg", "Exports/p.jpg"]),
    ]
    applied = {i: {str(g.paths[g.current_pick])} for i, g in enumerate(groups) if g.status == "confirmed"}
    groups[dc.TRUST_MIN_WINS].current_pick = 0  # flipped to look, not reconfirmed
    assert dc.trust_offers(groups, ROOT) != [], "the staged pick alone would erase the loss"
    assert dc.trust_offers(groups, ROOT, applied=applied) == [], "what's on disk keeps it a loss"
    print("  ok  the tally reads what the manifest applied, not a pick staged since")


def test_contest_cache_follows_the_group_list() -> None:
    """The session caches each group's folders by index. A rescan swaps the
    whole list, and a cache trusted by index alone would describe the old
    groups: an offer counting files that aren't in the new ones."""
    session = web.Session(web.ScanParams(ROOT, 10, True, ROOT / "_duplicates", False))
    session.groups = _won(dc.TRUST_MIN_WINS) + [_group(["Originals/p.jpg", "Exports/p.jpg"])]
    assert web._trust_offers(session)[0]["folder"] == "Originals"
    # Same length, same statuses, different folders.
    session.groups = _won(dc.TRUST_MIN_WINS, "Camera", "Chat") + [_group(["Camera/p.jpg", "Chat/p.jpg"])]
    assert [o["folder"] for o in web._trust_offers(session)] == ["Camera"], "a swapped list must not reuse old entries"
    session.groups = session.groups[:2]
    assert web._trust_offers(session) == [] and len(session.contest_cache) == 2
    print("  ok  the session's folder cache is rebuilt for a group no longer at its index")


# --- HTTP layer, on a real recursive tree ----------------------------------------

def _photo(path: Path, seed: int, size: tuple[int, int]) -> Path:
    rng = np.random.default_rng(seed)
    base = rng.integers(0, 255, size=(150, 200, 3), dtype=np.uint8)
    path.parent.mkdir(parents=True, exist_ok=True)
    cv2.imwrite(str(path), cv2.resize(base, size, interpolation=cv2.INTER_CUBIC), [cv2.IMWRITE_JPEG_QUALITY, 90])
    return path


BIG, SMALL = (1600, 1200), (800, 600)


def _library(root: Path) -> dict[str, list[Path]]:
    """Six groups for the reviewer to win, then the ones trust decides or
    leaves. Seed per group, so no two groups' photos hash alike."""
    lib: dict[str, list[Path]] = {}
    for k in range(dc.TRUST_MIN_WINS + 1):
        lib[f"won{k}"] = [_photo(root / f"Originals/{2010 + k}/w{k}.jpg", 100 + k, BIG),
                          _photo(root / f"Exports/{2010 + k}/w{k}.jpg", 100 + k, SMALL)]
    lib["plain"] = [_photo(root / "Originals/2020/p.jpg", 200, BIG), _photo(root / "Exports/2020/p.jpg", 200, SMALL)]
    # Originals holds the smaller file here: trusting it overrides the score.
    lib["against"] = [_photo(root / "Originals/2021/a.jpg", 201, SMALL), _photo(root / "Exports/2021/a.jpg", 201, BIG)]
    lib["three"] = [_photo(root / "Originals/2022/t.jpg", 202, BIG), _photo(root / "Exports/2022/t.jpg", 202, SMALL),
                    _photo(root / "Backup/t.jpg", 202, (400, 300))]
    lib["two_inside"] = [_photo(root / "Originals/2023/d.jpg", 203, BIG), _photo(root / "Originals/2024/d.jpg", 203, SMALL),
                         _photo(root / "Exports/2023/d.jpg", 203, (400, 300))]
    lib["none_inside"] = [_photo(root / "Exports/2025/n.jpg", 204, BIG), _photo(root / "Backup/n.jpg", 204, SMALL)]
    return lib


def _client(root: Path, recursive: bool = True, dry_run: bool = False):
    params = web.ScanParams(
        directory=root, threshold=dc.DEFAULT_HASH_THRESHOLD, recursive=recursive,
        dest_dir=root / "_duplicates", dry_run=dry_run,
    )
    app = web.create_app(params, TOKEN)
    return TestClient(app), app


def _wait_ready(client: TestClient) -> dict:
    deadline = time.monotonic() + 60
    while time.monotonic() < deadline:
        data = client.get("/api/state", params={"token": TOKEN}).json()
        if data["status"] not in ("scanning", "idle"):
            return data
        time.sleep(0.05)
    raise AssertionError("scan did not finish")


def _index(app, lib: dict[str, list[Path]]) -> dict[str, int]:
    """Group index of each library entry, checking the scan grouped it whole."""
    out = {}
    for i, g in enumerate(app.state.session.groups):
        for name, paths in lib.items():
            if set(g.paths) == set(paths):
                out[name] = i
    assert set(out) == set(lib), f"fixture didn't group as built: {sorted(set(lib) - set(out))}"
    return out


def _confirm_keeping(client, app, i: int, path: Path) -> None:
    j = app.state.session.groups[i].paths.index(path)
    assert client.post(f"/api/group/{i}/pick", params={"token": TOKEN}, json={"idx": j}).status_code == 200
    r = client.post(f"/api/group/{i}/confirm", params={"token": TOKEN})
    assert r.status_code == 200 and r.json()["status"] == "confirmed", r.text


def _trust(client, folder: str, gen=None):
    params = {"token": TOKEN} if gen is None else {"token": TOKEN, "g": gen}
    return client.post("/api/trust-folder", params=params, json={"folder": folder})


def test_trust_route_end_to_end() -> None:
    with tempfile.TemporaryDirectory() as tmp:
        root = Path(tmp).resolve()
        lib = _library(root)
        client, app = _client(root)
        with client:
            gen = _wait_ready(client)["generation"]
            ix = _index(app, lib)
            session = app.state.session
            for k in range(dc.TRUST_MIN_WINS - 1):
                _confirm_keeping(client, app, ix[f"won{k}"], lib[f"won{k}"][0])
            assert _state(client)["trust"] is None, "one win short: nothing offered yet"
            assert _trust(client, "Originals").status_code == 400, "a folder not on offer must be refused"
            _confirm_keeping(client, app, ix[f"won{dc.TRUST_MIN_WINS - 1}"], lib[f"won{dc.TRUST_MIN_WINS - 1}"][0])

            offer = _state(client)["trust"]
            assert offer is not None and offer["folder"] == "Originals", offer
            assert offer["wins"] == dc.TRUST_MIN_WINS, offer
            # Decides: the last won* group, plain, against, three, two_inside. Not none_inside.
            assert offer["groups"] == 5 and offer["files"] == 1 + 1 + 1 + 2 + 1, offer
            assert offer["overrides"] == 1, offer

            # A group the reviewer started on stays theirs.
            last = ix[f"won{dc.TRUST_MIN_WINS}"]
            client.post(f"/api/group/{last}/keep", params={"token": TOKEN}, json={"idx": 1, "keep": True})
            assert _state(client)["trust"]["groups"] == 4

            assert _trust(client, "Originals", gen=gen - 1).status_code == 409, "a stale view must not decide anything"
            session.status = "scanning"
            try:
                assert _trust(client, "Originals").status_code == 409, "nothing may move mid-rescan"
            finally:
                session.status = "ready"
            assert lib["plain"][1].exists(), "a refused request must not have moved anything"

            r = _trust(client, "Originals", gen=gen)
            assert r.status_code == 200, r.text
            body = r.json()
            assert (body["confirmed"], body["files_moved"], body["failed"]) == (4, 5, 0), body
            for name in ("plain", "against", "three"):
                kept, *moved = lib[name]
                assert kept.exists() and not any(p.exists() for p in moved), name
                assert session.groups[ix[name]].status == "confirmed", name
            # Two Originals files grouped together: both stay, only Exports moves.
            o1, o2, ex = lib["two_inside"]
            assert o1.exists() and o2.exists() and not ex.exists()
            g2 = session.groups[ix["two_inside"]]
            assert g2.status == "confirmed" and {g2.paths[k] for k in g2.kept_indices()} == {o1, o2}
            entry = next(m for m in session.manifest if m["group"] == ix["two_inside"])
            assert len(entry["also_kept"]) == 1 and [m["from"] for m in entry["moved"]] == [str(ex)], entry
            assert all(p.exists() for p in lib["none_inside"]) and session.groups[ix["none_inside"]].status == "pending"
            assert all(p.exists() for p in lib[f"won{dc.TRUST_MIN_WINS}"]), "the pinned group must be untouched"
            assert session.bulk_confirmed == {ix["plain"], ix["against"], ix["three"], ix["two_inside"]}

            # The trusted groups don't count as wins: excluded, the tally is
            # what the reviewer decided alone.
            record = dc.folder_record(session.groups, root, session.bulk_confirmed)
            assert record[("Originals",)] == [dc.TRUST_MIN_WINS, 0], record
            # Through the route: take back one real win and free the pinned
            # group to be decided. 4 reviewed wins must not qualify -- counted
            # with the 3 trusted groups they'd be 7.
            client.post(f"/api/group/{ix['won0']}/skip", params={"token": TOKEN})
            client.post(f"/api/group/{last}/keep", params={"token": TOKEN}, json={"idx": 1, "keep": False})
            assert _state(client)["trust"] is None, "trusted groups must not vouch for their own folder"
            client.post(f"/api/group/{ix['won0']}/skip", params={"token": TOKEN})  # back to pending
            _confirm_keeping(client, app, ix["won0"], lib["won0"][0])
            assert _state(client)["trust"]["groups"] == 1

            # Undo works like any confirm, and makes the group the reviewer's again.
            r = client.post(f"/api/group/{ix['three']}/undo", params={"token": TOKEN})
            assert r.status_code == 200 and r.json()["restored"] == 2 and all(p.exists() for p in lib["three"])
            assert ix["three"] not in session.bulk_confirmed
        print("  ok  /api/trust-folder offers at the threshold, decides the plan, leaves the rest, undoes")


def _state(client) -> dict:
    return client.get("/api/state", params={"token": TOKEN}).json()


def _win_all(client, app, lib, ix) -> None:
    for k in range(dc.TRUST_MIN_WINS):
        _confirm_keeping(client, app, ix[f"won{k}"], lib[f"won{k}"][0])


def test_dry_run_moves_nothing() -> None:
    with tempfile.TemporaryDirectory() as tmp:
        root = Path(tmp).resolve()
        lib = _library(root)
        client, app = _client(root, dry_run=True)
        with client:
            _wait_ready(client)
            ix = _index(app, lib)
            _win_all(client, app, lib, ix)
            r = _trust(client, "Originals")
            assert r.status_code == 200 and r.json()["confirmed"] == 5, r.text
            assert all(p.exists() for paths in lib.values() for p in paths), "dry run must move nothing"
            assert not (root / "_duplicates" / dc.MOVE_LOG_NAME).exists()
        print("  ok  under dry run trust confirms the groups and moves no file")


def test_not_offered_without_recursive() -> None:
    with tempfile.TemporaryDirectory() as tmp:
        root = Path(tmp).resolve()
        client, app = _client(root, recursive=False)
        with client:
            data = _wait_ready(client)
            assert data["groups"] == [] and data["trust"] is None
            # A record that would qualify on a recursive scan.
            session = app.state.session
            session.groups = [
                dc.Group(paths=[root / f"Originals/a{i}.jpg", root / f"Exports/a{i}.jpg"],
                         results=[{"file_size": 1}] * 2, thumbnails=None, suggested_idx=0,
                         current_pick=0, is_close_call=False, status="confirmed")
                for i in range(dc.TRUST_MIN_WINS)
            ]
            session.groups.append(dc.Group(
                paths=[root / "Originals/c.jpg", root / "Exports/c.jpg"], results=[{"file_size": 1}] * 2,
                thumbnails=None, suggested_idx=0, current_pick=0, is_close_call=False,
            ))
            assert _state(client)["trust"] is None
            assert _trust(client, "Originals").status_code == 400
        print("  ok  a top-level scan never offers a folder")


def test_one_failure_does_not_stop_the_rest() -> None:
    """A group that fails is left as it was before the trust touched it --
    pick back on the suggestion, no pins -- or it would read as one the
    reviewer started on, and a retry once the disk has room would pass it
    over. Fails in shutil.move, under apply_group, so the pick and pins it
    set on the way in are really there to put back."""
    with tempfile.TemporaryDirectory() as tmp:
        root = Path(tmp).resolve()
        lib = _library(root)
        client, app = _client(root)
        with client:
            _wait_ready(client)
            ix = _index(app, lib)
            _win_all(client, app, lib, ix)
            session = app.state.session
            # against: the trust moves the pick off the suggestion.
            # two_inside: the trust pins a second file.
            bad_paths = {str(lib["against"][1]), str(lib["two_inside"][2])}
            real_move = dc.shutil.move

            def flaky(src, dst):
                if str(src) in bad_paths:
                    raise OSError("disk full")
                return real_move(src, dst)

            with mock.patch.object(dc.shutil, "move", flaky):
                r = _trust(client, "Originals")
            body = r.json()
            assert r.status_code == 200 and body["confirmed"] == 3 and body["failed"] == 2, body
            bad = {ix["against"], ix["two_inside"]}
            assert {f["group"] for f in body["failures"]} == bad
            for i in bad:
                g = session.groups[i]
                assert g.status == "pending" and i not in session.bulk_confirmed
                assert g.current_pick == g.suggested_idx and g.also_keep == [], (g.current_pick, g.also_keep)
            assert all(p.exists() for p in lib["against"] + lib["two_inside"])
            assert not lib["plain"][1].exists(), "the groups after a failure must still apply"

            r = _trust(client, "Originals")
            assert r.status_code == 200 and r.json()["confirmed"] == 2, "the retry must pick both up"
            assert not lib["against"][1].exists() and not lib["two_inside"][2].exists()
            assert lib["two_inside"][0].exists() and lib["two_inside"][1].exists()
        print("  ok  a failed group is put back as it was, the rest apply, and a retry decides it")


def test_decisions_carry_the_offer() -> None:
    """The page learns the offer from each decision's response -- it never
    reloads the state after a confirm, so without this the button didn't
    appear until a reload."""
    with tempfile.TemporaryDirectory() as tmp:
        root = Path(tmp).resolve()
        lib = _library(root)
        client, app = _client(root)
        with client:
            _wait_ready(client)
            ix = _index(app, lib)
            for k in range(dc.TRUST_MIN_WINS - 1):
                _confirm_keeping(client, app, ix[f"won{k}"], lib[f"won{k}"][0])
            last = ix[f"won{dc.TRUST_MIN_WINS - 1}"]
            r = client.post(f"/api/group/{last}/confirm", params={"token": TOKEN})
            assert r.json()["trust"]["folder"] == "Originals", r.json().get("trust")

            # A loss, through the routes: keep the Exports file in won5.
            lost = ix[f"won{dc.TRUST_MIN_WINS}"]
            exports = app.state.session.groups[lost].paths.index(lib[f"won{dc.TRUST_MIN_WINS}"][1])
            client.post(f"/api/group/{lost}/pick", params={"token": TOKEN}, json={"idx": exports})
            r = client.post(f"/api/group/{lost}/confirm", params={"token": TOKEN})
            assert r.json()["trust"] is None, "a loss must withdraw the offer"
            # Flipping the stage back to look at the Originals file stages a
            # pick on the confirmed group; nothing on disk changed.
            r = client.post(f"/api/group/{lost}/pick", params={"token": TOKEN}, json={"idx": 1 - exports})
            assert r.json()["needs_reapply"] is True and r.json()["trust"] is None, r.json()["trust"]
            r = client.post(f"/api/group/{lost}/undo", params={"token": TOKEN})
            assert r.json()["trust"]["folder"] == "Originals", "undoing the loss brings it back"
        print("  ok  pick/confirm/undo responses carry the offer, and a staged pick doesn't erase a loss")


def test_an_undone_group_is_not_trusted_again() -> None:
    """Undo puts a trusted group back to pending looking untouched -- pick on
    the suggestion, no pins. That was the reviewer saying no; the next trust
    must leave it for them."""
    with tempfile.TemporaryDirectory() as tmp:
        root = Path(tmp).resolve()
        lib = _library(root)
        client, app = _client(root)
        with client:
            _wait_ready(client)
            ix = _index(app, lib)
            _win_all(client, app, lib, ix)
            # Held back from the first trust by a pin, so that a second one
            # has something to decide and gets past the offer check.
            held = ix[f"won{dc.TRUST_MIN_WINS}"]
            client.post(f"/api/group/{held}/keep", params={"token": TOKEN}, json={"idx": 1, "keep": True})
            assert _trust(client, "Originals").json()["confirmed"] == 4
            i = ix["plain"]
            r = client.post(f"/api/group/{i}/undo", params={"token": TOKEN})
            g = app.state.session.groups[i]
            assert g.status == "pending" and g.current_pick == g.suggested_idx and g.also_keep == []
            assert r.json()["trust"] is None, r.json()["trust"]
            assert _trust(client, "Originals").status_code == 400
            client.post(f"/api/group/{held}/keep", params={"token": TOKEN}, json={"idx": 1, "keep": False})
            offer = _state(client)["trust"]
            assert offer is not None and offer["groups"] == 1, offer
            r = _trust(client, "Originals")
            assert r.status_code == 200 and r.json()["confirmed"] == 1, r.text
            assert g.status == "pending" and all(p.exists() for p in lib["plain"]), "the undone group must stay"
        print("  ok  a group undone by hand stays out of the next trust")


def test_a_failed_hand_confirm_stays_the_reviewers() -> None:
    """A confirm that fails leaves the group pending, pick on the suggestion
    -- untouched to look at. The reviewer chose it all the same, and the
    trust must not move the file they asked to keep."""
    with tempfile.TemporaryDirectory() as tmp:
        root = Path(tmp).resolve()
        lib = _library(root)
        client, app = _client(root)
        with client:
            _wait_ready(client)
            ix = _index(app, lib)
            _win_all(client, app, lib, ix)
            session = app.state.session
            i = ix["against"]  # suggested pick is the Exports file
            g = session.groups[i]
            assert g.paths[g.suggested_idx] == lib["against"][1]

            def broken(*a, **kw):
                raise OSError("disk full")

            with mock.patch.object(web, "apply_pick", broken):
                assert client.post(f"/api/group/{i}/confirm", params={"token": TOKEN}).status_code == 500
            assert g.status == "pending" and g.current_pick == g.suggested_idx
            r = _trust(client, "Originals")
            assert r.status_code == 200, r.text
            assert g.status == "pending" and all(p.exists() for p in lib["against"]), "the reviewer's pick must stand"
        print("  ok  a hand confirm that failed keeps the group out of the trust")


def test_a_trust_lets_other_requests_in_between_groups() -> None:
    """The batch takes the session lock one group at a time, and every other
    request takes that lock on the event loop. A reviewer who pins a file in
    a group the batch hasn't reached yet gets in, and the batch leaves that
    group to them; a rescan starting mid-batch stops it."""
    with tempfile.TemporaryDirectory() as tmp:
        root = Path(tmp).resolve()
        lib = _library(root)
        client, app = _client(root)
        with client:
            _wait_ready(client)
            ix = _index(app, lib)
            _win_all(client, app, lib, ix)
            session = app.state.session
            plan = [i for i, _ in dc.trust_plan(session.groups, root, ("Originals",))]
            last = plan[-1]
            real = web.apply_pick
            calls = []
            got_in = {}

            def reviewer():
                with session.lock:
                    got_in["after"] = len(calls)
                    session.groups[last].also_keep = [1]  # a pin, by hand

            def slow(group, i, *a, **kw):
                calls.append(i)
                if len(calls) == 1:
                    threading.Thread(target=reviewer).start()
                    time.sleep(0.05)  # the reviewer is now waiting on the lock
                return real(group, i, *a, **kw)

            with mock.patch.object(web, "apply_pick", slow):
                r = _trust(client, "Originals")
            assert r.status_code == 200, r.text
            # Right after the group it arrived during, give or take one.
            # (Real moves happen to let a waiter in now and then even without
            # the pause; test_the_batch_hands_the_lock_over_between_groups is
            # the one that holds the pause in place.)
            assert got_in["after"] <= 2, f"the reviewer waited out the batch: {got_in}"
            assert last not in calls and session.groups[last].status == "pending", "the pinned group is theirs"
            assert r.json()["confirmed"] == len(plan) - 1

        # A rescan starting between groups stops the batch.
        with tempfile.TemporaryDirectory() as tmp2:
            root = Path(tmp2).resolve()
            lib = _library(root)
            client, app = _client(root)
            with client:
                _wait_ready(client)
                ix = _index(app, lib)
                _win_all(client, app, lib, ix)
                session = app.state.session
                real = web.apply_pick
                count = []

                def rescan_starts(group, i, *a, **kw):
                    count.append(i)
                    out = real(group, i, *a, **kw)
                    session.status = "scanning"  # what /api/scan sets; streaming stays False
                    return out

                try:
                    with mock.patch.object(web, "apply_pick", rescan_starts):
                        r = _trust(client, "Originals")
                finally:
                    session.status = "ready"
                assert r.json()["stopped"] == "rescan" and r.json()["confirmed"] == 1 and len(count) == 1, r.json()
        print("  ok  other requests get the lock between groups, and a rescan stops the batch")


def test_the_batch_hands_the_lock_over_between_groups() -> None:
    """threading.Lock isn't fair: a thread that releases it and takes it
    again at once wins against a waiter almost every time. Without the
    pause after each group a reviewer's request waited out nearly the whole
    batch (measured: 50 of 50 groups with CPU-bound work, 40-odd with real
    moves). Fake moves that only burn CPU make that deterministic."""
    groups = [_group([f"A/{k}.jpg", f"B/{k}.jpg"], all_identical=True) for k in range(30)]
    session = web.Session(web.ScanParams(ROOT, 10, True, ROOT / "_duplicates", False))
    session.groups, session.status = groups, "ready"
    done = []

    def fake_apply(group, i, keep_idx, dest, dry, manifest, **kw):
        sum(range(30000))
        manifest.append({"group": i, "kept": "", "also_kept": [], "moved": [], "dry_run": True})
        group.status = "confirmed"
        done.append(i)

    def failing_apply(group, i, *a, **kw):
        sum(range(30000))
        done.append(i)
        raise OSError("disk full")

    for apply, confirmed in ((fake_apply, 30), (failing_apply, 0)):
        done.clear()
        for g in groups:
            g.status = "pending"
        got_in = {}

        def reviewer():
            while not done:
                time.sleep(0.0005)
            with session.lock:
                got_in["after"] = len(done)

        t = threading.Thread(target=reviewer)
        t.start()
        with mock.patch.object(web, "apply_pick", apply), mock.patch.object(web, "unapply", lambda m, i: None):
            r = web._apply_bulk(session, [(i, None) for i in range(30)], session.generation, lambda i, g: True, False)
        t.join()
        assert r["confirmed"] == confirmed
        assert got_in["after"] <= 5, f"{apply.__name__}: the waiter got the lock only after {got_in['after']} of 30"
    print("  ok  a waiting request gets the lock within a few groups of a batch, failing or not")


def test_a_trust_stops_when_its_evidence_goes() -> None:
    """Another tab undoes one of the five wins between two groups of the
    batch. The record the batch runs on is gone, so it stops; and a rescan
    that swaps the groups mid-batch stops it the same way."""
    with tempfile.TemporaryDirectory() as tmp:
        root = Path(tmp).resolve()
        lib = _library(root)
        client, app = _client(root)
        with client:
            _wait_ready(client)
            ix = _index(app, lib)
            _win_all(client, app, lib, ix)
            session = app.state.session
            real = web.apply_pick
            calls = []

            def undo_elsewhere(group, i, *a, **kw):
                calls.append(i)
                out = real(group, i, *a, **kw)
                if len(calls) == 1:
                    # What /undo does, from another tab, while the batch is
                    # between groups (here: inside the same lock hold).
                    w = ix["won0"]
                    web.unapply(session.manifest, w)
                    session.groups[w].status = "pending"
                    session.hand_decided.add(w)
                    session.evidence_rev += 1
                return out

            with mock.patch.object(web, "apply_pick", undo_elsewhere):
                r = _trust(client, "Originals")
            assert r.json()["stopped"] == "evidence" and r.json()["confirmed"] == 1, r.json()
            assert len(calls) == 1

            # The generation moving (a rescan's swap) stops it too.
            client.post(f"/api/group/{ix['won0']}/confirm", params={"token": TOKEN})
            calls.clear()

            def swap(group, i, *a, **kw):
                calls.append(i)
                out = real(group, i, *a, **kw)
                session.generation += 1
                return out

            with mock.patch.object(web, "apply_pick", swap):
                r = _trust(client, "Originals")
            assert r.json()["stopped"] == "rescan" and len(calls) == 1, r.json()
        print("  ok  a trust stops when a decision meanwhile takes its record away, or the groups are swapped")


def test_a_trust_replans_when_a_decision_lands_mid_batch() -> None:
    """The folder can stay offered while a hand decision takes single groups
    out of its plan: here Phone/ wins its first group mid-batch, and the
    planned Originals/-vs-Phone/ group is now one nothing decided between.
    The batch must leave it, not move the Phone/ file."""
    with tempfile.TemporaryDirectory() as tmp:
        root = Path(tmp).resolve()
        lib = _library(root)
        lib["meet"] = [_photo(root / "Originals/2026/q.jpg", 600, BIG), _photo(root / "Phone/q.jpg", 600, SMALL)]
        lib["phone"] = [_photo(root / "Phone/z.jpg", 601, BIG), _photo(root / "Downloads/z.jpg", 601, SMALL)]
        client, app = _client(root)
        with client:
            _wait_ready(client)
            ix = _index(app, lib)
            _win_all(client, app, lib, ix)
            session = app.state.session
            plan = [i for i, _ in dc.trust_plan(session.groups, root, ("Originals",))]
            meet = ix["meet"]
            assert meet in plan and plan[0] != meet, "fixture: the meeting group comes after the first"
            real = web.apply_pick
            calls = []

            def phone_wins_meanwhile(group, i, *a, **kw):
                calls.append(i)
                out = real(group, i, *a, **kw)
                if len(calls) == 1:
                    # A hand confirm from another tab: Phone/ beats Downloads/.
                    z = ix["phone"]
                    gz = session.groups[z]
                    web.apply_pick(gz, z, gz.paths.index(lib["phone"][0]), session.params.dest_dir,
                                   False, session.manifest, recursive=True, scan_root=root)
                    session.hand_decided.add(z)
                    session.evidence_rev += 1
                return out

            with mock.patch.object(web, "apply_pick", phone_wins_meanwhile):
                r = _trust(client, "Originals")
            assert r.status_code == 200 and r.json()["stopped"] is None, r.json()
            assert session.groups[meet].status == "pending" and all(p.exists() for p in lib["meet"])
            assert meet not in calls[1:], calls
        print("  ok  a batch replans when a decision lands mid-way")


def test_a_batch_whose_rest_was_taken_by_hand_just_ends() -> None:
    """The reviewer confirms every group left in the plan by hand while the
    batch runs. The folder's record is as good as ever; there's just nothing
    left -- the batch ends quietly, it doesn't report that the folder no
    longer qualifies."""
    with tempfile.TemporaryDirectory() as tmp:
        root = Path(tmp).resolve()
        lib = _library(root)
        client, app = _client(root)
        with client:
            _wait_ready(client)
            ix = _index(app, lib)
            _win_all(client, app, lib, ix)
            session = app.state.session
            plan = dc.trust_plan(session.groups, root, ("Originals",))
            real = web.apply_pick
            calls = []

            def rest_by_hand(group, i, *a, **kw):
                calls.append(i)
                out = real(group, i, *a, **kw)
                if len(calls) == 1:
                    for k, keep in plan[1:]:
                        gk = session.groups[k]
                        real(gk, k, keep[0], session.params.dest_dir, False, session.manifest,
                             recursive=True, scan_root=root)
                        session.hand_decided.add(k)
                        session.evidence_rev += 1
                return out

            with mock.patch.object(web, "apply_pick", rest_by_hand):
                r = _trust(client, "Originals")
            assert r.json()["stopped"] is None and r.json()["confirmed"] == 1, r.json()
        print("  ok  a batch whose rest was taken by hand ends without a false stop")


def test_a_batch_stops_on_shutdown() -> None:
    groups = [_group([f"A/{k}.jpg", f"B/{k}.jpg"]) for k in range(3)]
    session = web.Session(web.ScanParams(ROOT, 10, True, ROOT / "_duplicates", False))
    session.groups, session.status = groups, "ready"
    done = []

    def fake_apply(group, i, keep_idx, dest, dry, manifest, **kw):
        manifest.append({"group": i, "kept": "", "also_kept": [], "moved": [], "dry_run": True})
        done.append(i)
        web.shutting_down.set()  # Ctrl-C, while this group moved

    try:
        with mock.patch.object(web, "apply_pick", fake_apply), mock.patch.object(web, "unapply_fully", lambda m, i: None):
            r = web._apply_bulk(session, [(k, [0]) for k in range(3)], session.generation, lambda i, g: True, True)
    finally:
        web.shutting_down.clear()
    assert r["stopped"] == "shutdown" and done == [0], (r, done)
    print("  ok  a batch stops when the server is shutting down")


def test_one_bulk_action_at_a_time() -> None:
    with tempfile.TemporaryDirectory() as tmp:
        root = Path(tmp).resolve()
        lib = _library(root)
        client, app = _client(root)
        with client:
            _wait_ready(client)
            ix = _index(app, lib)
            _win_all(client, app, lib, ix)
            session = app.state.session
            session.bulk_running = True  # a batch from another tab is mid-way
            try:
                assert _trust(client, "Originals").status_code == 400
                assert client.post("/api/confirm-identical", params={"token": TOKEN}).status_code == 400
            finally:
                session.bulk_running = False
            assert all(p.exists() for p in lib["plain"])
            r = _trust(client, "Originals")
            assert r.status_code == 200 and not session.bulk_running, "the slot is released after a batch"
        print("  ok  a second bulk action is refused while one runs")


def test_an_unrestorable_move_keeps_its_record() -> None:
    """A failed trust moved a file into _duplicates/; before the retry,
    something new appeared at its original path. unapply can't put it back
    and keeps the record -- and the retry must then leave the group alone,
    not apply over it and drop the record unread."""
    with tempfile.TemporaryDirectory() as tmp:
        root = Path(tmp).resolve()
        lib = _library(root)
        client, app = _client(root)
        with client:
            _wait_ready(client)
            ix = _index(app, lib)
            _win_all(client, app, lib, ix)
            session = app.state.session
            i = ix["three"]
            outside = [str(p) for p in lib["three"][1:]]
            real_move = dc.shutil.move
            calls = []

            def fail_second(src, dst):
                if str(src) in outside:
                    calls.append(src)
                    if len(calls) == 2:
                        raise OSError("disk full")
                return real_move(src, dst)

            with mock.patch.object(dc.shutil, "move", fail_second):
                _trust(client, "Originals")
            entry = next(m for m in session.manifest if m["group"] == i)
            (gone,) = entry["moved"]
            Path(gone["from"]).write_bytes(b"something new")  # the original path, taken
            r = _trust(client, "Originals")
            assert r.json()["failed"] == 1 and r.json()["failures"][0]["group"] == i, r.json()
            assert next(m for m in session.manifest if m["group"] == i)["moved"] == [gone], "the record stays"
            assert Path(gone["to"]).exists() and Path(gone["from"]).read_bytes() == b"something new"
        print("  ok  a move that can't be put back keeps its record, and the group is left alone")


def test_a_move_with_nothing_left_to_restore_doesnt_block() -> None:
    """The guard is for a file still in _duplicates/ that can't go home.
    One deleted from _duplicates/ (emptied in Finder mid-review) or already
    put back by hand has nothing left to protect: the group must still be
    confirmable, not fail on every retry."""
    with tempfile.TemporaryDirectory() as tmp:
        root = Path(tmp).resolve()
        lib = _library(root)
        client, app = _client(root)
        with client:
            _wait_ready(client)
            ix = _index(app, lib)
            session = app.state.session
            for name, gone in (("plain", "deleted"), ("against", "put back")):
                i = ix[name]
                assert client.post(f"/api/group/{i}/confirm", params={"token": TOKEN}).status_code == 200
                (m,) = next(e for e in session.manifest if e["group"] == i)["moved"]
                if gone == "deleted":
                    Path(m["to"]).unlink()
                else:
                    shutil.move(m["to"], m["from"])
                g = session.groups[i]
                client.post(f"/api/group/{i}/pick", params={"token": TOKEN}, json={"idx": 1 - g.current_pick})
                r = client.post(f"/api/group/{i}/confirm", params={"token": TOKEN})
                assert r.status_code == 200 and r.json()["status"] == "confirmed", (gone, r.text)
        print("  ok  a move whose file left _duplicates/ doesn't block the group")


def test_the_batch_baseline_is_read_with_the_plan() -> None:
    """A decision landing after the route checked the plan but before the
    worker thread starts must still be seen as a change."""
    groups = [_group([f"A/{k}.jpg", f"B/{k}.jpg"]) for k in range(3)]
    session = web.Session(web.ScanParams(ROOT, 10, True, ROOT / "_duplicates", False))
    session.groups, session.status = groups, "ready"
    rev_at_plan = session.evidence_rev
    session.evidence_rev += 1  # the undo from another tab, in the gap
    asked = []

    def fake_apply(group, i, keep_idx, dest, dry, manifest, **kw):
        manifest.append({"group": i, "kept": "", "also_kept": [], "moved": [], "dry_run": True})

    with mock.patch.object(web, "apply_pick", fake_apply), mock.patch.object(web, "unapply_fully", lambda m, i: None):
        r = web._apply_bulk(
            session, [(k, [0]) for k in range(3)], session.generation, lambda i, g: True, True,
            lambda: asked.append(1) or None, rev_at_plan,
        )
    assert asked and r["stopped"] == "evidence" and r["confirmed"] == 0, r
    print("  ok  the batch's evidence baseline is the one read with its plan")


def test_keep_one_of_each_unapplies_a_half_moved_group() -> None:
    """The same guard, through the shared batch: a hand confirm that failed
    partway on a group of identical copies left a record of what it moved,
    and Keep one of each used to apply over it unread."""
    with tempfile.TemporaryDirectory() as tmp:
        root = Path(tmp).resolve()
        first = _photo(root / "A/c.jpg", 500, BIG)
        copies = [first]
        for name in ("B/c.jpg", "C/c.jpg"):
            (root / name).parent.mkdir(parents=True, exist_ok=True)
            shutil.copyfile(first, root / name)
            copies.append(root / name)
        client, app = _client(root)
        with client:
            _wait_ready(client)
            session = app.state.session
            assert len(session.groups) == 1 and session.groups[0].all_identical
            real_move = dc.shutil.move
            calls = []

            def fail_second(src, dst):
                calls.append(src)
                if len(calls) == 2:
                    raise OSError("disk full")
                return real_move(src, dst)

            with mock.patch.object(dc.shutil, "move", fail_second):
                assert client.post("/api/group/0/confirm", params={"token": TOKEN}).status_code == 500
            r = client.post("/api/confirm-identical", params={"token": TOKEN})
            assert r.status_code == 200 and r.json()["confirmed"] == 1 and r.json()["failed"] == 0, r.text
            assert len(session.manifest[0]["moved"]) == 2, session.manifest
            client.post("/api/group/0/undo", params={"token": TOKEN})
            assert all(p.exists() for p in copies), "every copy must still be on record to come back"
        print("  ok  Keep one of each unapplies a half-moved group before applying it")


def test_trust_only_runs_on_the_offer_it_showed() -> None:
    """The button shows a count; the server recomputes the plan when the
    request lands. If they no longer match, nothing moves."""
    with tempfile.TemporaryDirectory() as tmp:
        root = Path(tmp).resolve()
        lib = _library(root)
        client, app = _client(root)
        with client:
            _wait_ready(client)
            ix = _index(app, lib)
            _win_all(client, app, lib, ix)
            offer = _state(client)["trust"]
            stale = {"folder": "Originals", "plan": "0" * 16}
            r = client.post("/api/trust-folder", params={"token": TOKEN}, json=stale)
            assert r.status_code == 400 and all(p.exists() for p in lib["plain"]), r.text
            shown = {"folder": "Originals", "plan": offer["plan"]}
            r = client.post("/api/trust-folder", params={"token": TOKEN}, json=shown)
            assert r.status_code == 200 and r.json()["confirmed"] == offer["groups"], r.text
        print("  ok  a trust whose shown plan no longer matches moves nothing")


def test_the_fingerprint_is_the_plan_not_its_counts() -> None:
    """One eligible group drops out (a pin) as another comes in (a streamed
    group): same counts, different groups -- and the replacement can move
    more bytes or override the suggestion. The fingerprint must differ."""
    base = _won(dc.TRUST_MIN_WINS)
    a = _group(["Originals/a.jpg", "Exports/a.jpg"])
    b = _group(["Exports/b.jpg", "Originals/b.jpg"])
    before = dc.trust_offers(base + [a], ROOT)[0]
    a.also_keep = [1]
    after = dc.trust_offers(base + [a, b], ROOT)[0]
    assert (before["groups"], before["files"]) == (after["groups"], after["files"])
    assert before["plan"] != after["plan"], (before, after)
    print("  ok  the same counts over different groups give a different plan fingerprint")


def test_failed_skip_keeps_the_group_the_trusts() -> None:
    with tempfile.TemporaryDirectory() as tmp:
        root = Path(tmp).resolve()
        lib = _library(root)
        client, app = _client(root)
        with client:
            _wait_ready(client)
            ix = _index(app, lib)
            _win_all(client, app, lib, ix)
            assert _trust(client, "Originals").status_code == 200
            session = app.state.session
            i = ix["plain"]
            assert i in session.bulk_confirmed

            def broken(*a, **kw):
                raise OSError("destination unreachable")

            with mock.patch.object(web, "unapply", broken):
                try:
                    client.post(f"/api/group/{i}/skip", params={"token": TOKEN})
                except OSError:
                    pass
            assert session.groups[i].status == "confirmed"
            assert i in session.bulk_confirmed, "a skip that failed must not turn the trust's group into a win"
        print("  ok  a skip that fails leaves the group counted as the trust's")


def test_half_moved_group_is_unapplied_first() -> None:
    """A trust that failed partway on a group leaves it pending with a
    manifest entry for the files it did move. apply_pick drops that entry
    unread, so without an unapply first the retry would lose the record of
    them -- and in fact raise, re-moving a file that's already gone. (A
    hand /confirm that failed the same way is the reviewer's, and the trust
    leaves it alone: test_a_failed_hand_confirm_stays_the_reviewers.)"""
    with tempfile.TemporaryDirectory() as tmp:
        root = Path(tmp).resolve()
        lib = _library(root)
        client, app = _client(root)
        with client:
            _wait_ready(client)
            ix = _index(app, lib)
            _win_all(client, app, lib, ix)
            i = ix["three"]
            outside = {str(p) for p in lib["three"][1:]}
            real_move = dc.shutil.move
            calls = []

            def fail_second(src, dst):
                if str(src) in outside:
                    calls.append(src)
                    if len(calls) == 2:
                        raise OSError("disk full")
                return real_move(src, dst)

            with mock.patch.object(dc.shutil, "move", fail_second):
                r = _trust(client, "Originals")
            assert r.json()["failed"] == 1 and r.json()["failures"][0]["group"] == i, r.text
            session = app.state.session
            assert session.groups[i].status == "pending"
            assert len(next(m for m in session.manifest if m["group"] == i)["moved"]) == 1

            r = _trust(client, "Originals")
            assert r.status_code == 200 and r.json()["failed"] == 0 and r.json()["confirmed"] == 1, r.text
            kept, *moved = lib["three"]
            assert kept.exists() and not any(p.exists() for p in moved)
            entries = [m for m in session.manifest if m["group"] == i]
            assert len(entries) == 1 and len(entries[0]["moved"]) == 2, entries
            r = client.post(f"/api/group/{i}/undo", params={"token": TOKEN})
            assert all(p.exists() for p in lib["three"]), "every file must still be on record to come back"
        print("  ok  a half-moved group is unapplied before trust re-applies it, so undo restores all of it")


def main() -> None:
    tests = [
        test_record_counts_only_contested_reviewed_groups,
        test_folder_holds_its_subfolders,
        test_offer_needs_enough_wins_and_no_loss,
        test_plan_leaves_started_and_ambiguous_groups,
        test_wins_from_one_subfolder_dont_vouch_for_its_parent,
        test_evidence_is_what_was_applied,
        test_a_copy_of_what_was_kept_is_no_evidence,
        test_wins_must_reach_the_branch_a_file_is_in,
        test_two_winners_meeting_are_left_for_review,
        test_contest_cache_follows_the_group_list,
        test_trust_route_end_to_end,
        test_dry_run_moves_nothing,
        test_not_offered_without_recursive,
        test_one_failure_does_not_stop_the_rest,
        test_decisions_carry_the_offer,
        test_failed_skip_keeps_the_group_the_trusts,
        test_trust_only_runs_on_the_offer_it_showed,
        test_the_fingerprint_is_the_plan_not_its_counts,
        test_a_trust_stops_when_its_evidence_goes,
        test_one_bulk_action_at_a_time,
        test_a_trust_replans_when_a_decision_lands_mid_batch,
        test_a_batch_stops_on_shutdown,
        test_a_batch_whose_rest_was_taken_by_hand_just_ends,
        test_an_unrestorable_move_keeps_its_record,
        test_a_trust_lets_other_requests_in_between_groups,
        test_the_batch_hands_the_lock_over_between_groups,
        test_keep_one_of_each_unapplies_a_half_moved_group,
        test_a_move_with_nothing_left_to_restore_doesnt_block,
        test_the_batch_baseline_is_read_with_the_plan,
        test_a_failed_hand_confirm_stays_the_reviewers,
        test_an_undone_group_is_not_trusted_again,
        test_half_moved_group_is_unapplied_first,
    ]
    for test in tests:
        print(f"{test.__name__}:")
        test()
    print("all trust-folder tests passed")


if __name__ == "__main__":
    try:
        main()
    except AssertionError as e:
        print(f"FAIL: {e}", file=sys.stderr)
        sys.exit(1)
