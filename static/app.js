// Vanilla JS, no build step. Same status vocabulary and confirm/skip
// semantics as the server-side duplicates_core primitives, and keyboard
// bindings on KeyboardEvent.code (physical position) rather than .key -- an
// alternate layout remaps .key to a different character before the browser
// sees it, which would otherwise leave a user on such a layout unable to
// use these shortcuts at all.
//
// The organising idea of this UI is the stage: one candidate visible at a
// time, every candidate laid out at the identical scene rectangle, flipped
// with no transition. A group of two to four is the exception when there is
// room (see isSplit): those sit side by side in identical panes sharing one
// zoom and pan. See the direction contract at the top of index.html.

const state = {
  status: "idle",
  // The startup scan publishes groups as it finds them, so "scanning" and
  // "reviewable" are no longer opposites. streaming says which kind of scan
  // is running: one appending to the list below (decisions stay live), or a
  // rescan about to replace it wholesale (decisions locked).
  streaming: false,
  progress: null,   // last SSE frame, so the queue rail can show scan progress
  error: null,
  generation: 0,
  params: null,
  scan: null,       // {images, unreadable} for the scan behind `groups`
  trust: null,      // the folder the queue offers to trust, or null (see renderTrustFolder)
  groups: [],       // summaries: {index, status, file_count, current_pick, also_keep, suggested_idx, is_close_call, name, reclaim, identical}
  activeIndex: -1,
  detail: null,     // {index, status, current_pick, also_keep, suggested_idx, is_close_call, paths, dimensions, sizes, size_labels, scores, metrics}
  eventSource: null,
  ledgerOpen: true,
};

// Stage view: which scene point is centred and whether we're inspecting at
// 1:1. Kept in normalized image coordinates so it survives a flip between
// candidates of different pixel dimensions -- inspecting the same corner of
// the photo in every file is the whole point of the stage. `level` is the
// inspect scale as a fraction of the largest file's true pixels (1 = 1:1),
// set by the zoom slider; it outlives a group change so a library of huge
// files can be reviewed at one comfortable level throughout.
const view = { zoom: false, level: 1, u: 0.5, v: 0.5, shown: null };

const $ = (id) => document.getElementById(id);

// Every file confirm will leave in place: the pick plus any marked "keep too"
// (also_keep) -- a group can hold a false positive next to its real
// duplicates, and both the keeper and that different photo have to survive
// the confirm. File order, not click order: once two files are kept neither
// is "the main one" to the user, so nothing on screen ranks them.
function keptIndices(g) {
  return [...new Set([g.current_pick, ...(g.also_keep || [])])].sort((a, b) => a - b);
}
function isKept(g, j) { return j === g.current_pick || (g.also_keep || []).includes(j); }
function keptLabel(g) { return keptIndices(g).map((j) => j + 1).join(", "); }
// With one file kept, the stage *is* the pick: flipping to a file keeps it.
// Once several are kept that can't hold -- flipping to compare would swap
// one of them out (or, with the pick always kept, quietly add whatever is on
// show). So then the stage only shows, and the Keep bars alone decide.
function multiKeep(g) { return keptIndices(g).length > 1; }
// The file on the stage: view.shown while several are kept, else the pick.
function shownIdx() {
  const d = state.detail;
  const j = view.shown;
  return j != null && j >= 0 && j < d.paths.length && multiKeep(d) ? j : d.current_pick;
}

async function api(path, opts = {}) {
  const res = await fetch(path, {
    ...opts,
    headers: { "Content-Type": "application/json", ...(opts.headers || {}) },
  });
  if (!res.ok) {
    let message;
    try {
      const detail = (await res.json()).detail;
      // FastAPI/Pydantic validation failures (422) return `detail` as an
      // array of {msg, loc, ...} objects, not a string -- new Error(array)
      // stringifies to "[object Object]", which tells the user nothing.
      message = Array.isArray(detail)
        ? detail.map((d) => (d && d.msg) || JSON.stringify(d)).join("; ")
        : detail;
    } catch { message = res.statusText; }
    // A tab left open across a restart: the new run has a new token, so
    // every request here is refused. Say that, not "missing or invalid token".
    if (res.status === 401) {
      message = "this page is from an earlier run of find-duplicates — open the current Open: address from its terminal";
    }
    // Callers need the code, not just the prose: 409 means this tab's
    // generation is stale and the view has to be reloaded, not toasted.
    const err = new Error(message || `HTTP ${res.status}`);
    err.status = res.status;
    throw err;
  }
  return res.status === 204 ? null : res.json();
}

function showToast(message, isError = false) {
  const el = $("toast");
  el.textContent = message;
  el.className = isError ? "toast is-error" : "toast";
  el.hidden = false;
  clearTimeout(showToast._t);
  showToast._t = setTimeout(() => { el.hidden = true; }, 5000);
}

// The last confirm or undo, kept on a line in the decision bar until the next
// one -- see .receipt in style.css for why it isn't a toast. Reopen goes back
// to the group, where Skip undoes a confirm or a new pick can be confirmed.
let receiptGroup = -1;

function showReceipt(message, i) {
  $("receipt-text").textContent = message;
  const btn = $("receipt-reopen");
  btn.textContent = i >= 0 ? `Reopen group ${i + 1}` : "";
  btn.onclick = () => loadGroup(i);
  receiptGroup = i;
  renderReceiptReopen();
  $("receipt").hidden = false;
}

// "Reopen group 3" while group 3 is already open is a link to here.
function renderReceiptReopen() {
  $("receipt-reopen").hidden = receiptGroup < 0 || state.activeIndex === receiptGroup;
}

function clearReceipt() {
  $("receipt").hidden = true;
}

function fmtInt(n) {
  return String(n).replace(/\B(?=(\d{3})+(?!\d))/g, " ");
}

// Same units and rounding as duplicates_core.humansize, which labels the
// files on the stage: the queue's sizes are summed here, so they can't come
// preformatted.
function humanSize(n) {
  if (n < 1024) return `${Math.round(n)}B`;
  for (const unit of ["KB", "MB", "GB"]) {
    n /= 1024;
    if (n < 1024 || unit === "GB") return `${n.toFixed(1)}${unit}`;
  }
}

// A queue row's name and size follow the pick at once, like the stage does,
// rather than waiting for the server's copy of the summary.
function localSummary(d) {
  const kept = keptIndices(d);
  return {
    name: d.paths[d.current_pick],
    reclaim: d.sizes.reduce((sum, size, j) => (kept.includes(j) ? sum : sum + size), 0),
  };
}

// ---------------------------------------------------------------------------
// State loading
// ---------------------------------------------------------------------------

async function refreshState() {
  const data = await api("/api/state");
  state.status = data.status;
  state.streaming = !!data.streaming;
  state.error = data.error;
  // A rescan reuses group indices, so the last receipt's Reopen would point
  // at a different group.
  if (data.generation !== state.generation) clearReceipt();
  state.generation = data.generation;
  state.params = data.params;
  state.scan = data.scan;
  state.trust = data.trust || null;
  state.groups = data.groups;
  renderQueue();
  renderScope();
  renderNotices();
  renderAppState();
  return data;
}

// Which row the rail was last scrolled to, so a rebuild that doesn't change
// the active group leaves the reviewer's own scroll position alone.
let lastScrolledIndex = -1;

// Monotonic per-call token: if group B is clicked before group A's fetch
// resolves, A's response must not clobber B's once B has already landed.
let loadGroupToken = 0;

async function loadGroup(i) {
  if (i < 0 || i >= state.groups.length) return;
  const token = ++loadGroupToken;
  try {
    const data = await api(`/api/group/${i}`);
    if (token !== loadGroupToken) return; // superseded by a newer loadGroup
    state.activeIndex = i;
    state.detail = data;
    renderReceiptReopen();
    view.shown = null;
    view.zoom = false;
    view.u = 0.5;
    view.v = 0.5;
    renderQueue();
    renderGroup();
    prefetchNextGroup();
  } catch (e) {
    if (token === loadGroupToken) showToast(`Couldn't load group ${i + 1}: ${e.message}`, true);
  }
}

// The hot path is confirm -> advance -> next group, so the next pending
// group's stage renders are warmed while this one is being decided. All of
// them, not just the pick: the stage shows every candidate at once, and a
// HEIC can't use JPEG's reduced decode -- a 48 MP one takes ~2.4 s to
// render, which a cold second candidate cost on every advance.
function prefetchNextGroup() {
  const n = state.groups.length;
  for (let off = 1; off <= n; off++) {
    const j = (state.activeIndex + off) % n;
    if (j === state.activeIndex) break;
    const g = state.groups[j];
    if (g.status === "pending") {
      for (let k = 0; k < g.file_count; k++) new Image().src = `/api/stage/${j}/${k}?g=${state.generation}`;
      return;
    }
  }
}

function reviewCounts() {
  const confirmed = state.groups.filter((g) => g.status === "confirmed").length;
  const skipped = state.groups.filter((g) => g.status === "skipped").length;
  return { confirmed, skipped, pending: state.groups.length - confirmed - skipped, total: state.groups.length };
}

// True when a scan is running but its groups are already reviewable: the
// startup scan appends as it goes, so once the first group has landed the
// full-screen progress panel would be hiding work the user can already do.
function reviewableDuringScan() {
  return state.streaming && state.groups.length > 0;
}

// Decisions are locked while a scan could pull the groups out from under them.
// A rescan swaps groups AND manifest wholesale in on_done, so acting on an
// index mid-rescan moves real files and then loses the record of it (the
// server refuses with 409 -- this keeps the UI from offering the action at
// all). A streaming scan only ever appends, so it stays unlocked: that is the
// entire point of it. Every decision path tests this one predicate -- pick,
// confirm and skip each used to carry their own copy, and confirm/skip were
// missing it.
function decisionsLocked() {
  return state.status === "scanning" && !state.streaming;
}

// A streaming scan is still publishing, so "no groups left" means "none so
// far". Saying the review is finished -- and inviting the user to close the
// tab, which drops the in-memory manifest -- would be wrong.
function scanStillPublishing() {
  return state.status === "scanning" && state.streaming;
}

function appState() {
  if (state.status === "scanning" && !reviewableDuringScan()) return "scanning";
  if (state.status === "error" && !state.groups.length) return "error";
  if (!state.groups.length) return "empty";
  return state.detail ? "group" : "empty";
}

function renderAppState() {
  const mode = appState();
  $("app").dataset.state = mode;
  $("scanning").hidden = mode !== "scanning";

  // Nothing from the last group may survive into a scan, an error or an
  // empty result: a photo still sitting on the stage under a progress
  // readout reads as "this is what I'm working on", which is false.
  if (mode !== "group") {
    $("stage-frame").innerHTML = "";
    stageImgs.length = 0;
    view.zoom = false;
    $("stage").dataset.zoom = "off";
    $("hud-group").textContent = "";
    $("hud-zoom").textContent = "";
    $("stage-zoom").hidden = true;
    renderDecision();
  }

  const msg = $("stage-message");
  if (mode === "group" || mode === "scanning") {
    msg.hidden = true;
  } else {
    msg.hidden = false;
    msg.innerHTML = "";
    const h = document.createElement("h2");
    const p = document.createElement("p");
    if (mode === "error") {
      h.textContent = "That scan didn't run";
      p.textContent = `${state.error} — open the directory field above and try another path.`;
    } else if (state.status === "ready" && !state.groups.length) {
      // Which kind of nothing decides the advice. No images at all is
      // usually a library kept in year/month folders, scanned top level
      // only: that wants Include subdirectories, and a looser threshold
      // would only add false matches.
      const dir = state.params ? state.params.directory : "this directory";
      const recursive = !!(state.params && state.params.recursive);
      const sc = state.scan || {};
      const unread = sc.unreadable
        ? ` ${fmtInt(sc.unreadable)} file${sc.unreadable === 1 ? "" : "s"} couldn't be read and ${sc.unreadable === 1 ? "was" : "were"} left out.`
        : "";
      if (!sc.images) {
        h.textContent = "No images here";
        p.textContent = recursive
          ? `No JPEG, PNG, WebP, BMP, TIFF or HEIC files in ${dir} or its subfolders.`
          : `No JPEG, PNG, WebP, BMP, TIFF or HEIC files at the top level of ${dir}. If the photos are in subfolders, open the directory field above and tick Include subdirectories.`;
      } else {
        const n = sc.images - (sc.unreadable || 0);
        h.textContent = "No duplicates here";
        p.textContent = `${fmtInt(n)} image${n === 1 ? "" : "s"} in ${dir}, and none looks like another.`
          + (recursive ? "" : " Only the top level was scanned — tick Include subdirectories to compare across folders.")
          + unread
          + " A higher threshold finds looser matches, and more false ones.";
      }
    } else {
      h.textContent = "Nothing selected";
      p.textContent = "Pick a group from the list to review it.";
    }
    msg.appendChild(h);
    msg.appendChild(p);
  }
  updateActionButtons();
  renderScanButton();
  updateDocumentTitle();
}

function updateDocumentTitle() {
  if (!state.groups.length) {
    document.title = "Duplicate review";
    return;
  }
  const { pending, total } = reviewCounts();
  document.title = pending === 0 && !scanStillPublishing()
    ? "Done — duplicate review"
    : `${pending}/${total} left — duplicate review`;
}

// ---------------------------------------------------------------------------
// Command bar + notices
// ---------------------------------------------------------------------------

function renderScope() {
  const p = state.params;
  if (!p) return;
  $("scope-dir").textContent = p.directory;
  $("scope-dir").title = p.directory;
  const bits = [];
  const sc = state.scan;
  if (sc && sc.images != null) {
    bits.push(`${fmtInt(sc.images)} image${sc.images === 1 ? "" : "s"}`);
    if (sc.unreadable) bits.push(`${fmtInt(sc.unreadable)} unreadable`);
  }
  bits.push(`threshold ${p.threshold}/64`);
  bits.push(p.recursive ? "recursive" : "top level only");
  if (p.dry_run) bits.push("dry run");
  $("scope-meta").textContent = bits.join(" · ");
}

function notice(kind, tag, text) {
  const el = document.createElement("div");
  el.className = `notice notice-${kind}`;
  const strong = document.createElement("strong");
  strong.textContent = tag;
  const span = document.createElement("span");
  span.textContent = text;
  el.appendChild(strong);
  el.appendChild(span);
  return el;
}

// Persistent, not toasts: scan failure, dry-run mode and "everything is
// reviewed" all have to stay on screen rather than time out.
function renderNotices() {
  const host = $("notices");
  const { confirmed, skipped, pending, total } = reviewCounts();
  const wanted = {
    error: state.status === "error" && state.error && ["Scan failed", state.error],
    dry: state.params && state.params.dry_run
      && ["Dry run", "Confirm and skip update this review only. No file will be moved."],
    done: total && pending === 0 && !scanStillPublishing() && [
      "All reviewed",
      `${total} group${total === 1 ? "" : "s"} — ${confirmed} kept, ${skipped} skipped. Nothing is half-done: close this tab, or use Quit above to stop the server too.`,
    ],
  };
  // Update notices in place and never detach one that stays: "All reviewed"
  // fades in on insertion (@starting-style), and any remove-and-reinsert --
  // innerHTML, replaceChildren, even moving the node -- replays that fade on
  // every state refresh.
  let prev = null;
  for (const [kind, want] of Object.entries(wanted)) {
    let el = host.querySelector(`.notice-${kind}`);
    if (!want) { if (el) el.remove(); continue; }
    if (el) el.lastChild.textContent = want[1];
    else host.insertBefore(el = notice(kind, ...want), prev ? prev.nextSibling : host.firstChild);
    prev = el;
  }
}

// ---------------------------------------------------------------------------
// Queue rail
// ---------------------------------------------------------------------------

const STATUS_WORD = { pending: "Pending", confirmed: "Kept", skipped: "Skipped" };

function renderQueue() {
  const { confirmed, skipped, pending, total } = reviewCounts();
  $("queue-left").textContent = total ? pending : "";
  $("queue-total").textContent = total ? `left of ${total} group${total === 1 ? "" : "s"}` : "No groups yet";
  $("meter-kept").style.width = total ? `${(100 * confirmed) / total}%` : "0";
  $("meter-skipped").style.width = total ? `${(100 * skipped) / total}%` : "0";
  $("queue-meter").setAttribute("aria-label", `${confirmed} kept, ${skipped} skipped, ${pending} left`);
  renderScanTally();

  const list = $("queue-list");
  list.innerHTML = "";
  if (!total) {
    const li = document.createElement("li");
    li.className = "queue-empty";
    li.textContent = state.status === "scanning" ? "Scanning…" : "Nothing to review.";
    list.appendChild(li);
    return;
  }

  const dry = !!(state.params && state.params.dry_run);
  state.groups.forEach((g, i) => {
    const li = document.createElement("li");
    const btn = document.createElement("button");
    btn.type = "button";
    btn.className = "q-item"
      + (i === state.activeIndex ? " is-active" : "")
      + (g.status !== "pending" ? " is-done" : "");
    if (i === state.activeIndex) btn.setAttribute("aria-current", "true");

    const idx = document.createElement("span");
    idx.className = "q-idx";
    idx.textContent = String(i + 1).padStart(2, "0");

    // Shape carries the status as well as colour: an open square, a filled
    // square and a bar are three different silhouettes at 10px.
    const dot = document.createElement("span");
    dot.className = `q-dot q-dot-${g.status}`;

    // The kept file's name, middle-truncated like the strip's tabs (copies
    // differ at the tail), over what the group holds and frees. "4 files"
    // alone made every row look like the next.
    const text = document.createElement("span");
    text.className = "q-text";
    const label = document.createElement("span");
    label.className = "q-label";
    label.textContent = shortName(g.name || `Group ${i + 1}`, 30);
    const meta = document.createElement("span");
    meta.className = "q-meta";
    const files = g.identical ? `${g.file_count} identical files` : `${g.file_count} files`;
    const size = humanSize(g.reclaim || 0);
    meta.textContent = g.status === "confirmed"
      ? `${files} · kept [${keptLabel(g)}] · ${size} ${dry ? "would be freed" : "freed"}`
      : g.status === "skipped" ? `${files} · skipped` : `${files} · ${size} to free`;
    text.append(label, meta);

    btn.append(idx, dot, text);

    // No close-call flag in the queue on purpose: most groups in a real scan
    // are close calls, so flagging them here marks nearly every row and the
    // mark stops meaning anything. It stays where it can be acted on -- the
    // ledger note on the group being looked at -- and in the row's tooltip.
    btn.title = `Group ${i + 1} · ${g.name || ""} · ${STATUS_WORD[g.status]} · ${g.file_count} files`
      + (g.is_close_call ? " · close call: the top two scored nearly the same" : "");
    btn.addEventListener("click", () => loadGroup(i));
    li.appendChild(btn);
    list.appendChild(li);
  });

  // Only when the active row actually moved. renderQueue now runs while a
  // streaming scan publishes, and scrolling on every rebuild would drag the
  // rail back under a reviewer trying to scroll it themselves.
  const active = list.querySelector(".is-active");
  if (active && state.activeIndex !== lastScrolledIndex) {
    lastScrolledIndex = state.activeIndex;
    active.scrollIntoView({ block: "nearest", inline: "nearest" });
  }
}

// The queue rail's one live line during a scan. Split out of renderQueue
// because the progress stream ticks ~5x/second: rebuilding the whole list at
// that rate destroys keyboard focus, swallows clicks landing between mousedown
// and mouseup, and re-runs the scroll above. Only this text has to change.
function renderScanTally() {
  const { confirmed, skipped, total } = reviewCounts();
  const p = state.progress;
  const toFree = state.groups.reduce((sum, g) => (g.status === "pending" ? sum + (g.reclaim || 0) : sum), 0);
  $("queue-tally").textContent = scanStillPublishing()
    ? `Still scanning — ${p && p.total > 0 ? `${fmtInt(p.done)} / ${fmtInt(p.total)}` : "…"}`
    : (total ? `${confirmed} kept · ${skipped} skipped · ${humanSize(toFree)} left to free` : "");
  renderBulkIdentical();
  renderTrustFolder();
}

// Groups of nothing but byte-identical copies: keeping any one loses
// nothing, so they don't need a look each. One button keeps the current
// pick of every such pending group -- after a second click, since it moves
// files across the whole queue at once. Groups that aren't all copies are
// never touched.
let bulkArmed = false;
let bulkArmTimer = null;
let bulkBusy = false;

function identicalPending() {
  return state.groups.filter((g) => g.status === "pending" && g.identical);
}

function renderBulkIdentical() {
  const btn = $("btn-identical");
  const groups = identicalPending();
  if (!groups.length || decisionsLocked()) {
    btn.hidden = true;
    bulkArmed = false;
    return;
  }
  const files = groups.reduce((sum, g) => sum + g.file_count - keptIndices(g).length, 0);
  const size = humanSize(groups.reduce((sum, g) => sum + (g.reclaim || 0), 0));
  const dry = !!(state.params && state.params.dry_run);
  btn.hidden = false;
  // One bulk action at a time (the server refuses a second too).
  btn.disabled = bulkBusy || trustBusy;
  btn.classList.toggle("is-armed", bulkArmed);
  btn.textContent = bulkArmed
    ? `Click again to ${dry ? "mark" : "move"} ${files} cop${files === 1 ? "y" : "ies"} (${size})${dry ? " — dry run" : ""}`
    : `Keep one of each: ${groupWord(groups.length)} of identical files`;
  btn.title = `Every file in ${groups.length === 1 ? "this group" : "these groups"} is the same bytes, so keeping any one loses nothing. Groups with any file that differs are left for you to review.`;
}

async function keepOneOfEachIdentical() {
  if (bulkBusy || trustBusy || decisionsLocked()) return;
  if (!bulkArmed) {
    bulkArmed = true;
    clearTimeout(bulkArmTimer);
    bulkArmTimer = setTimeout(() => { bulkArmed = false; renderBulkIdentical(); }, 5000);
    renderBulkIdentical();
    return;
  }
  clearTimeout(bulkArmTimer);
  bulkArmed = false;
  bulkBusy = true;
  renderBulkIdentical();
  renderTrustFolder();
  try {
    await pickChain;  // a pick still in flight changes what a group keeps
    const r = await api(`/api/confirm-identical?g=${state.generation}`, { method: "POST" });
    const dry = !!(state.params && state.params.dry_run);
    showReceipt(dry
      ? `Dry run: ${groupWord(r.confirmed)} of identical files would keep one each and move ${r.files_moved} cop${r.files_moved === 1 ? "y" : "ies"}. Nothing was moved.`
      : `${groupWord(r.confirmed)} of identical files: kept one each, ${r.files_moved} cop${r.files_moved === 1 ? "y" : "ies"} (${humanSize(r.bytes_moved)}) moved.`, -1);
    if (r.failed) showToast(`${groupWord(r.failed)} couldn't be applied and stayed pending: ${r.failures[0].error}`, true);
    if (r.stopped) showToast(BULK_STOPPED[r.stopped], true);
    await reloadAfterBulk();
  } catch (e) {
    if (e.status === 409) await handleStale();
    else showToast(`Couldn't keep the identical groups: ${e.message}`, true);
  } finally {
    bulkBusy = false;
    renderBulkIdentical();
    renderTrustFolder();
  }
}

// Why a bulk confirm stopped before the end (_apply_bulk's "stopped").
const BULK_STOPPED = {
  rescan: "A rescan started, so the rest were left as they were.",
  evidence: "A decision made meanwhile means this folder no longer qualifies, so the rest were left for you.",
  shutdown: "find-duplicates is stopping, so the rest were left as they were.",
};

// After a bulk confirm went through: what's on screen is stale, but the files
// have moved, so a failure to fetch the new state is its own message -- never
// the "Couldn't keep / Couldn't trust" one, which would say nothing happened.
async function reloadAfterBulk() {
  try {
    await refreshState();
    const open = state.activeIndex >= 0 && state.groups[state.activeIndex];
    if (!open || open.status !== "pending") await loadFirstPending();
    else await loadGroup(state.activeIndex);
  } catch (e) {
    showToast(`Done, but the page couldn't load the new state: ${e.message}. Reload to see it.`, true);
  }
}

// Trusting a folder: once the reviewer has kept only what was in one folder
// every time it was up against another (TRUST_MIN_WINS reviewed groups, none
// lost -- the server keeps the tally), one button keeps all of that
// folder's files in the rest of the pending groups. Same two-click arming as Keep one of
// each. The server decides which groups and refuses a folder that no longer
// qualifies, so all this side shows is its offer, state.trust. Every group
// route returns the current offer with its group, and applyGroupPatch takes
// it, so the button follows each decision without a reload.
//
// Armed means armed for one offer, not for whatever the button shows next:
// a streaming scan can swap in another folder or a bigger count between the
// two clicks, and the second click would then move files nobody saw named.
let trustArmed = null;  // trustKey() of the armed offer
let trustArmTimer = null;
let trustBusy = false;

function trustKey(t) {
  return t ? [t.folder, t.plan, t.groups, t.files, t.bytes, t.overrides].join("\0") : null;
}

function renderTrustFolder() {
  const btn = $("btn-trust");
  const t = state.trust;
  if (trustArmed && trustArmed !== trustKey(t)) {
    trustArmed = null;
    clearTimeout(trustArmTimer);
  }
  if (!t || decisionsLocked()) {
    btn.hidden = true;
    trustArmed = null;
    return;
  }
  const dry = !!(state.params && state.params.dry_run);
  const where = `${t.folder}/`;
  btn.hidden = false;
  btn.disabled = trustBusy || bulkBusy;
  btn.classList.toggle("is-armed", !!trustArmed);
  const against = t.overrides ? ` — overrides the suggested pick in ${groupWord(t.overrides)}` : "";
  btn.textContent = trustArmed
    ? `Click again to trust ${where} and ${dry ? "mark" : "move"} ${t.files} file${t.files === 1 ? "" : "s"} (${humanSize(t.bytes)})${against}${dry ? " — dry run" : ""}`
    : `Trust ${where}: keep its files in ${groupWord(t.groups)}`;
  btn.title = `In all ${t.wins} groups where you chose between ${where} and another folder, you kept only what was in ${where}. `
    + `This keeps everything in ${where} in the ${groupWord(t.groups)} still pending with a file there, and moves the files outside it. `
    + "Groups you've already decided or started on stay as you left them.";
}

async function trustFolder() {
  if (trustBusy || bulkBusy || decisionsLocked() || !state.trust) return;
  if (trustArmed !== trustKey(state.trust)) {
    trustArmed = trustKey(state.trust);
    clearTimeout(trustArmTimer);
    trustArmTimer = setTimeout(() => { trustArmed = null; renderTrustFolder(); }, 5000);
    renderTrustFolder();
    return;
  }
  clearTimeout(trustArmTimer);
  trustArmed = null;
  trustBusy = true;
  renderBulkIdentical();
  const { folder, plan } = state.trust;
  // Read before the wait: a pick that 409s on a rescan reloads the state,
  // and this folder was offered under the generation it was armed in.
  const gen = state.generation;
  renderTrustFolder();
  try {
    await pickChain;  // a pick still in flight changes which groups are untouched
    const r = await api(`/api/trust-folder?g=${gen}`, {
      method: "POST",
      body: JSON.stringify({ folder, plan }),
    });
    const dry = !!(state.params && state.params.dry_run);
    const moved = `${r.files_moved} file${r.files_moved === 1 ? "" : "s"}`;
    showReceipt(dry
      ? `Dry run: trusting ${folder}/ would keep its files in ${groupWord(r.confirmed)} and move ${moved}. Nothing was moved.`
      : `Trusted ${folder}/: kept its files in ${groupWord(r.confirmed)}, ${moved} (${humanSize(r.bytes_moved)}) moved.`, -1);
    if (r.failed) showToast(`${groupWord(r.failed)} couldn't be applied and stayed pending: ${r.failures[0].error}`, true);
    if (r.stopped) showToast(BULK_STOPPED[r.stopped], true);
    await reloadAfterBulk();
  } catch (e) {
    if (e.status === 409) await handleStale();
    else {
      showToast(`Couldn't trust ${folder}/: ${e.message}`, true);
      // A 400 means the offer moved under this tab (another tab undid a
      // win, or a pick or a new group changed the count): fetch the current
      // one rather than keep showing the old.
      if (e.status === 400) await refreshState().catch(() => {});
    }
  } finally {
    trustBusy = false;
    renderTrustFolder();
    renderBulkIdentical();
  }
}

// ---------------------------------------------------------------------------
// Stage
// ---------------------------------------------------------------------------

const stageImgs = [];   // one <img> per candidate, all laid out identically

// Two to four candidates sit side by side, so there is nothing to flip
// between: every pane shares `view`, so a pan or zoom moves them together and
// they always show the same spot. Three or four stack instead when any photo
// is really huge -- at fit, a 1/n-width pane shrinks such a photo to a sliver
// that can't show the sharpness difference being judged, so flipping one
// full-size frame wins. So do panes narrower than SPLIT_MIN_PANE_WIDTH (a
// phone, a squeezed window): a thumbnail strip hides the difference too. Five
// or more panes are too narrow to compare whatever the photo size.
const SPLIT_MAX_PANES = 4;
const SPLIT_MAX_PIXELS = 50e6;   // above a 48 MP phone sensor
const SPLIT_MIN_PANE_WIDTH = 240;
function isSplit() {
  const d = state.detail;
  if (!d) return false;
  const n = d.paths.length;
  if (n === 2) return true;
  if (n > SPLIT_MAX_PANES) return false;
  if ($("stage-frame").clientWidth / n < SPLIT_MIN_PANE_WIDTH) return false;
  return d.paths.every((_, j) => {
    const { w, h } = dimsOf(j);
    return w * h <= SPLIT_MAX_PIXELS;
  });
}

// Split depends on the frame width, so a resize can flip it: re-lay the panes
// and re-label the images every layout rather than once per build.
function applySplit() {
  const split = isSplit();
  const n = stageImgs.length;
  $("stage-frame").dataset.split = split ? "yes" : "no";
  stageImgs.forEach((img, j) => {
    img.parentElement.style.left = split ? `${(j * 100) / n}%` : "";
    img.parentElement.style.right = split ? `${((n - 1 - j) * 100) / n}%` : "";
    labelStageImg(img, j);
  });
}

function labelStageImg(img, j) {
  const d = state.detail;
  const shown = isSplit() || j === shownIdx();
  img.alt = shown ? (isKept(d, j) ? `${d.paths[j]} — a file you're keeping` : d.paths[j]) : "";
  img.setAttribute("aria-hidden", shown ? "false" : "true");
}

function buildStage() {
  const frame = $("stage-frame");
  frame.innerHTML = "";
  stageImgs.length = 0;
  const d = state.detail;
  frame.dataset.split = isSplit() ? "yes" : "no";
  if (!d) return;
  d.paths.forEach((path, j) => {
    const img = document.createElement("img");
    img.className = "stage-img";
    img.id = `stage-img-${j}`;
    // Without this, a mousedown-drag on the image starts the browser's own
    // native image-drag gesture instead of ours -- it wins the pointer
    // stream, so pan stalls the instant it begins.
    img.draggable = false;
    // Only the visible layer is exposed: the others are the same photo at
    // other sizes, stacked underneath, and announcing all six as images is
    // noise no one can act on.
    labelStageImg(img, j);
    img.decoding = "async";
    img.src = `/api/stage/${d.index}/${j}?g=${state.generation}`;
    img.dataset.full = "0";
    // Each image clips to its own pane; stacked panes all fill the frame.
    const pane = document.createElement("div");
    pane.className = "stage-pane";
    pane.appendChild(img);
    frame.appendChild(pane);
    stageImgs.push(img);
  });
}

// Every pane is the same size, so the first one stands for all of them.
function stageBox() {
  const pane = $("stage-frame").firstElementChild || $("stage-frame");
  return { w: pane.clientWidth, h: pane.clientHeight };
}

function dimsOf(j) {
  const d = state.detail;
  const dim = (d.dimensions && d.dimensions[j]) || [0, 0];
  return { w: dim[0] > 0 ? dim[0] : 1, h: dim[1] > 0 ? dim[1] : 1 };
}

// The inspect scale shows the group's largest file at its true 1:1 pixels;
// every other candidate is scaled to the same scene rectangle, so a smaller
// export renders visibly upscaled. That comparison -- same framing, same
// scene, real pixels against interpolated ones -- is the verdict this whole
// screen exists to deliver.
function inspectMaxWidth() {
  const d = state.detail;
  if (!d) return 0;
  return Math.max(...d.paths.map((_, j) => dimsOf(j).w));
}

function scaleFor(j, box) {
  const { w, h } = dimsOf(j);
  const contain = Math.min(box.w / w, box.h / h);
  if (!view.zoom) return contain;
  return Math.max(contain, view.level * inspectMaxWidth() / w);
}

// The slider's floor: the level at which the shown file just fits the pane.
// Anything at or below it looks identical to not inspecting at all.
function fitLevel(box) {
  const { w, h } = dimsOf(shownIdx());
  return Math.min(box.w / w, box.h / h) * w / inspectMaxWidth();
}

// Turning inspect on at a level that wouldn't magnify anything (left over
// from a group whose files were larger) falls back to 1:1.
function zoomIn() {
  if (view.level <= fitLevel(stageBox()) + 0.01) view.level = 1;
  view.zoom = true;
}

// -/= step the slider by a constant ratio, so each press is the same visual
// jump at 15% as at 90%: about ten presses from fit to 1:1 on a huge photo.
function stepZoom(dir) {
  if (!state.detail || $("stage").dataset.zoomable === "no") return;
  const s = $("zoom-slider");
  setLevel(clamp(Math.round(Number(s.value) * 1.25 ** dir), Number(s.min), 100));
}

function setLevel(pct) {
  // Against the slider's own floor (fitLevel rounded up), not the raw fit:
  // a looser cutoff left zoom on at the floor, looking unzoomed, so the
  // next click only switched it off.
  view.zoom = pct > Math.min(Math.ceil(fitLevel(stageBox()) * 100), 100);
  if (view.zoom) view.level = pct / 100;
  setCenter(view.u, view.v);
  layoutStage();
}

function layoutStage() {
  const d = state.detail;
  if (!d || !stageImgs.length) return;
  applySplit();
  const box = stageBox();
  if (!box.w || !box.h) return;

  stageImgs.forEach((img, j) => {
    const { x, y, dw, dh } = placement(j, box);
    img.style.width = `${dw}px`;
    img.style.height = `${dh}px`;
    img.style.transform = `translate(${Math.round(x)}px, ${Math.round(y)}px)`;
    img.classList.toggle("is-active", j === shownIdx());
    img.parentElement.classList.toggle("is-kept", isKept(d, j));
    // Only fetch the original once the stage render (STAGE_MAX_SIDE) is
    // actually being magnified past its own pixels -- /api/full re-encodes
    // HEIC on every request and can be tens of megabytes.
    if (view.zoom && img.dataset.full === "0" && dw > 1600 * 1.05) upgradeToFullRes(img, d.index, j);
  });

  const zoomable = inspectMaxWidth() > box.w;
  $("stage").dataset.zoomable = zoomable ? "yes" : "no";
  $("stage").dataset.zoom = view.zoom ? "on" : "off";
  const slider = $("zoom-slider");
  const fitPct = Math.ceil(fitLevel(box) * 100);
  $("stage-zoom").hidden = !zoomable;
  slider.min = String(Math.min(fitPct, 100));
  slider.value = String(view.zoom ? Math.round(view.level * 100) : fitPct);
  $("zoom-value").textContent = `${slider.value}%`;
  renderHud();
}

function clamp(v, lo, hi) { return Math.min(Math.max(v, lo), hi); }

// Where candidate j's image sits inside its pane for the current view.
function placement(j, box) {
  const { w, h } = dimsOf(j);
  const s = scaleFor(j, box);
  const dw = w * s;
  const dh = h * s;
  const x = dw <= box.w ? (box.w - dw) / 2 : clamp(box.w / 2 - view.u * dw, box.w - dw, 0);
  const y = dh <= box.h ? (box.h - dh) / 2 : clamp(box.h / 2 - view.v * dh, box.h - dh, 0);
  return { x, y, dw, dh };
}

// Clamp the centre to where the image still covers the pane. Clamping to
// [0, 1] alone leaves a dead zone at each edge: the layout pins the image
// there, but the centre keeps moving, so a drag back does nothing at first.
function setCenter(u, v) {
  const box = stageBox();
  const { dw, dh } = placement(shownIdx(), box);
  const hu = Math.min(0.5, box.w / 2 / dw);
  const hv = Math.min(0.5, box.h / 2 / dh);
  view.u = clamp(u, hu, 1 - hu);
  view.v = clamp(v, hv, 1 - hv);
}

function upgradeToFullRes(img, i, j) {
  img.dataset.full = "1";
  const pre = new Image();
  // Geometry comes from the API's pixel dimensions, not from the loaded
  // bitmap, so swapping in a bigger source can't shift the framing.
  // A failure stays failed until the stage is rebuilt: resetting to "0"
  // re-requested the whole file on every pan event (a confirmed group's
  // moved files 404 for good). The stage render remains on show.
  // decode() first: swapped in raw, a 100 MP bitmap decodes at paint time
  // and the stage freezes for it.
  pre.onload = () => pre.decode().catch(() => {}).then(() => { img.src = pre.src; });
  pre.src = `/api/full/${i}/${j}?g=${state.generation}`;
}

function renderHud() {
  const d = state.detail;
  if (!d) { $("hud-group").textContent = ""; $("hud-zoom").textContent = ""; return; }
  const nKept = keptIndices(d).length;
  $("hud-group").textContent = `Group ${d.index + 1} of ${state.groups.length} · ` + (isSplit() && d.paths.length === 2
    ? (nKept === 2 ? "keeping both files" : `keeping the ${d.current_pick === 0 ? "left" : "right"} file`)
    : `file ${shownIdx() + 1} of ${d.paths.length}` + (nKept > 1 ? ` · keeping ${nKept}` : ""));

  // Unzoomed, name the level a click would open at (zoomIn's 1:1 fallback).
  const level = view.zoom || view.level > fitLevel(stageBox()) + 0.01 ? view.level : 1;
  const at = level >= 0.995 ? "1:1" : `${Math.round(level * 100)}%`;
  if (!view.zoom) {
    $("hud-zoom").textContent = $("stage").dataset.zoomable === "no"
      ? "Fits at full pixels"
      : `Click to inspect ${at} · Z`;
    return;
  }
  const factor = view.level * inspectMaxWidth() / dimsOf(shownIdx()).w;
  const pan = "drag, scroll or shift+arrows to pan";
  $("hud-zoom").textContent = factor > 1.02
    ? `Inspecting ${at} · ${isSplit() ? "selected" : "this"} file upscaled ${factor.toFixed(1)}× · ${pan}`
    : `Inspecting ${at} · ${at === "1:1" ? "true pixels" : "downscaled"} · ${pan}`;
}

// Keyboard pan, one tenth of the visible frame per press. Full keyboard
// operation is a durable product constraint, and "drag to pan" was the one
// affordance in this UI a pointer alone could reach.
function panBy(dirU, dirV) {
  const d = state.detail;
  if (!d || !view.zoom) return;
  const box = stageBox();
  const { w, h } = dimsOf(shownIdx());
  const s = scaleFor(shownIdx(), box);
  setCenter(view.u + dirU * 0.1 * (box.w / (w * s)), view.v + dirV * 0.1 * (box.h / (h * s)));
  layoutStage();
}

function setZoom(on) {
  if (on && $("stage").dataset.zoomable === "no") return;
  if (on) zoomIn(); else view.zoom = false;
  layoutStage();
}

// Zoom keeping the scene point under the cursor fixed, rather than
// recentring on it: the detail you clicked is where your eye already is.
// `apply` changes the zoom (a click turns it on, the wheel steps the level).
function zoomAt(ev, apply = zoomIn) {
  const j = paneAt(ev);
  const rect = stageImgs[j].parentElement.getBoundingClientRect();
  const px = ev.clientX - rect.left;
  const py = ev.clientY - rect.top;
  const before = placement(j, stageBox());
  const u = clamp((px - before.x) / before.dw, 0, 1);
  const v = clamp((py - before.y) / before.dh, 0, 1);
  if ($("stage").dataset.zoomable === "no") return;
  apply();
  const box = stageBox();
  const after = placement(j, box);
  setCenter(u + (box.w / 2 - px) / after.dw, v + (box.h / 2 - py) / after.dh);
  layoutStage();
}

// Which candidate's pane is under the pointer: in the stacked layout it is
// always the one on show.
function paneAt(ev) {
  if (!isSplit()) return shownIdx();
  const n = stageImgs.length;
  const r = $("stage-frame").getBoundingClientRect();
  return clamp(Math.floor(((ev.clientX - r.left) / r.width) * n), 0, n - 1);
}

function attachStageHandlers() {
  const stage = $("stage");
  let drag = null;

  stage.addEventListener("pointerdown", (ev) => {
    if (!state.detail || ev.button !== 0) return;
    if (view.zoom) ev.preventDefault(); // stop the native image-drag from stealing the gesture
    drag = { x: ev.clientX, y: ev.clientY, moved: false, u: view.u, v: view.v };
    // Captured unconditionally, matching `drag` above: if capture were only
    // taken while already zoomed, a press-and-release outside #stage while
    // unzoomed never reaches `endDrag` (it's bound to #stage), stranding
    // `drag` non-null. Zoom later turning on some other way (the Z key, e.g.)
    // then reads that stale `drag` and pans on bare mouse movement, no button
    // held.
    stage.setPointerCapture(ev.pointerId);
    if (view.zoom) stage.classList.add("is-panning");
  });
  stage.addEventListener("dragstart", (ev) => ev.preventDefault());

  stage.addEventListener("pointermove", (ev) => {
    if (!drag || !view.zoom) return;
    // Chrome can drop the pointerup entirely when the button is released
    // outside the browser window while the pointer is captured -- confirmed
    // by reproducing this in Chrome (including a fresh incognito window, so
    // not stale JS) while the same drag is fine in Safari. `buttons` is
    // re-read from the OS on every event rather than tracked from past
    // events, so it still reflects a real release even when the discrete
    // pointerup never fired; trust it over the stale `drag`.
    if ((ev.buttons & 1) === 0) {
      drag = null;
      stage.classList.remove("is-panning");
      if (stage.hasPointerCapture && stage.hasPointerCapture(ev.pointerId)) stage.releasePointerCapture(ev.pointerId);
      return;
    }
    const box = stageBox();
    const { w, h } = dimsOf(shownIdx());
    const s = scaleFor(shownIdx(), box);
    const dx = ev.clientX - drag.x;
    const dy = ev.clientY - drag.y;
    if (Math.abs(dx) > 3 || Math.abs(dy) > 3) drag.moved = true;
    setCenter(drag.u - dx / (w * s), drag.v - dy / (h * s));
    layoutStage();
  });

  const endDrag = (ev) => {
    if (!drag) return;
    stage.classList.remove("is-panning");
    if (stage.hasPointerCapture && stage.hasPointerCapture(ev.pointerId)) stage.releasePointerCapture(ev.pointerId);
    const wasDrag = drag.moved;
    drag = null;
    if (wasDrag || !state.detail) return;
    if (view.zoom) setZoom(false);
    else zoomAt(ev);
  };
  stage.addEventListener("pointerup", endDrag);
  stage.addEventListener("pointercancel", () => { drag = null; stage.classList.remove("is-panning"); });

  // Wheel / trackpad scroll zooms around the pointer; drag, shift+arrows and
  // the slider still pan and set levels. ctrlKey is a trackpad pinch, which
  // zooms the same way instead of the browser's page zoom. Below the fit
  // level zoom switches off, the same floor the slider uses.
  stage.addEventListener("wheel", (ev) => {
    if (!state.detail || $("stage").dataset.zoomable === "no") return;
    ev.preventDefault();
    const unit = ev.deltaMode === 1 ? 16 : ev.deltaMode === 2 ? stageBox().h : 1; // lines (Firefox) / pages → px
    const floor = fitLevel(stageBox());
    const from = view.zoom ? view.level : floor;
    // Pinch deltas are small; scale them up to feel like the wheel.
    const level = clamp(from * Math.exp(-ev.deltaY * unit * (ev.ctrlKey ? 0.01 : 0.002)), floor, 1);
    zoomAt(ev, () => {
      view.zoom = level > floor + 0.005;
      if (view.zoom) view.level = level;
    });
  }, { passive: false });

  // The slider sits on the stage: keep its presses and scrolls from also
  // reading as a click-to-inspect or a pan.
  const zoomCtl = $("stage-zoom");
  ["pointerdown", "pointerup", "wheel"].forEach((t) => zoomCtl.addEventListener(t, (ev) => ev.stopPropagation()));
  $("zoom-slider").addEventListener("input", (ev) => setLevel(Number(ev.target.value)));
  // A mouse drag shouldn't leave the slider holding the arrow keys.
  $("zoom-slider").addEventListener("pointerup", (ev) => ev.target.blur());

  new ResizeObserver(() => layoutStage()).observe($("stage-frame"));
}

// ---------------------------------------------------------------------------
// Candidate switcher
// ---------------------------------------------------------------------------

// Truncates in the middle, never at the tail. Exports of one photo differ at
// the end of the name ("… copy 2.jpg" against "… copy.jpg"), so an ellipsis
// that eats the tail can render two different files as identical text.
function shortName(name, max) {
  if (name.length <= max) return name;
  const head = Math.ceil((max - 1) * 0.5);
  return `${name.slice(0, head)}…${name.slice(head + 1 - max)}`;
}

// How much name a tab can hold before the two-line clamp starts eating the
// tail anyway: tabs share the strip, so more candidates means less room.
function nameBudget(count) {
  if (count >= 5) return 34;
  if (count >= 3) return 52;
  return 90;
}

function renderSwitcher() {
  const host = $("switcher");
  // Activating a tab by keyboard rebuilds the strip under the focused
  // element; remember where focus was so it lands on the same tab again
  // instead of dropping to <body>.
  const focusedTab = host.contains(document.activeElement) ? document.activeElement.id : null;
  host.innerHTML = "";
  const d = state.detail;
  if (!d) return;
  const best = Math.max(...d.scores);
  const budget = nameBudget(d.paths.length);

  d.paths.forEach((path, j) => {
    const active = j === shownIdx();
    const kept = isKept(d, j);
    const multi = multiKeep(d);
    const btn = document.createElement("button");
    btn.type = "button";
    btn.className = "cand" + (active ? " is-active" : "") + (kept ? " is-kept" : "");
    btn.id = `cand-${j}`;
    btn.setAttribute("role", "tab");
    btn.setAttribute("aria-selected", String(active));
    // The stage is the one panel every tab controls -- it's the same box
    // showing a different file, which is exactly the tab/tabpanel relation.
    btn.setAttribute("aria-controls", "stage");
    btn.tabIndex = active ? 0 : -1;

    const top = document.createElement("span");
    top.className = "cand-top";
    const idx = document.createElement("span");
    idx.className = "cand-idx";
    idx.textContent = String(j + 1);
    const name = document.createElement("span");
    name.className = "cand-name";
    name.textContent = shortName(path, budget);
    top.append(idx, name);

    // Facts and the suggested tag share a line so the filename above them
    // gets the tab's full width -- with six candidates it needs it. Whether
    // the file is kept is the Keep bar's job, under the tab.
    const meta = document.createElement("span");
    meta.className = "cand-meta";
    const facts = document.createElement("span");
    facts.className = "cand-facts";
    const dim = d.dimensions[j];
    facts.textContent = `${dim[0]}×${dim[1]} · ${d.size_labels[j]}`;
    meta.appendChild(facts);
    // A byte-identical copy says so: flipping to it changes nothing, and
    // without the tag a reviewer compares a file with itself.
    const twin = d.identical_to ? d.identical_to[j] : null;
    if (twin != null) {
      const mark = document.createElement("span");
      mark.className = "cand-mark";
      mark.textContent = `Same file as ${twin + 1}`;
      mark.title = `Byte for byte the same as file ${twin + 1} — keeping either loses nothing.`;
      meta.appendChild(mark);
    } else if (!kept && j === d.suggested_idx) {
      const mark = document.createElement("span");
      mark.className = "cand-mark";
      mark.textContent = "Suggested";
      meta.appendChild(mark);
    }

    const score = document.createElement("span");
    score.className = "cand-score";
    const track = document.createElement("span");
    track.className = "cand-score-track";
    const fill = document.createElement("span");
    fill.className = "cand-score-fill";
    fill.style.width = `${clamp(d.scores[j], 0, 1) * 100}%`;
    track.appendChild(fill);
    const num = document.createElement("span");
    num.textContent = d.scores[j].toFixed(2);
    score.append(track, num);

    btn.append(top, meta, score);
    btn.title = `${path} — quality score ${d.scores[j].toFixed(3)}`
      + (d.scores[j] === best ? " (top scored)" : "")
      + (multi
        ? `. Press ${j + 1} to look at it, Shift+${j + 1} to change whether it's kept.`
        : `. Press ${j + 1} to keep this one instead, Shift+${j + 1} to keep it as well.`);
    // The flip is the comparison itself, so a mouse press lands it on the
    // way down rather than on release. pick() rebuilds this strip, so the
    // press's own focus would hit a detached button: take it over and focus
    // the rebuilt tab. Touch keeps click -- the strip scrolls sideways, and a
    // drag across it must not flip. Keyboard activation is a click with no
    // pointerType.
    btn.addEventListener("pointerdown", (ev) => {
      if (ev.pointerType !== "mouse" || ev.button !== 0) return;
      ev.preventDefault();
      selectFile(j);
      const tab = $(`cand-${j}`);
      if (tab) tab.focus({ preventScroll: true });
    });
    btn.addEventListener("click", (ev) => { if (ev.pointerType !== "mouse") selectFile(j); });

    // The Keep bar: a sibling of the tab, not a child, since a button can't
    // nest in a button. The slot is presentational so the tablist still reads
    // as its tabs. A labelled full-width bar rather than a corner glyph: a
    // reviewer facing a false positive has to *see* that a second file can
    // be kept, before clicking it and swapping the first one out.
    const pin = document.createElement("button");
    pin.type = "button";
    pin.className = "cand-pin";
    pin.id = `cand-pin-${j}`;
    pin.setAttribute("aria-pressed", String(kept));
    pin.setAttribute("aria-label", `Keep ${path}`);
    pin.textContent = kept ? "✓ Keeping" : "+ Keep too";
    pin.title = !kept
      ? `Keep this file as well — for a different photo that got grouped with real duplicates. Shift+${j + 1}${active ? " or K" : ""}.`
      : (multi
        ? `Stop keeping it, so it moves with the duplicates. Shift+${j + 1}${active ? " or K" : ""}.`
        : "The file this group keeps. Keep another as well with its + Keep too, or pick a different one with its tab.");
    // A mouse press must not leave focus on the pin: Enter defers to a
    // focused button, so "click +, press Enter to confirm" would toggle the
    // pin back off instead -- reversing a keep. Focus goes to the stage, as
    // after advance(). Keyboard activation keeps its place on the rebuilt pin.
    pin.addEventListener("pointerdown", (ev) => {
      if (ev.pointerType !== "mouse" || ev.button !== 0) return;
      ev.preventDefault();
      togglePin(j);
      $("stage").focus({ preventScroll: true });
    });
    pin.addEventListener("click", (ev) => {
      if (ev.pointerType === "mouse") return;
      togglePin(j);
      if (ev.pointerType) { $("stage").focus({ preventScroll: true }); return; }
      const again = $(`cand-pin-${j}`);
      if (again) again.focus({ preventScroll: true });
    });

    const slot = document.createElement("div");
    slot.className = "cand-slot";
    slot.setAttribute("role", "presentation");
    slot.append(btn, pin);
    host.appendChild(slot);
  });

  if (focusedTab && $(focusedTab)) $(focusedTab).focus({ preventScroll: true });
}

// ---------------------------------------------------------------------------
// Measurement ledger
// ---------------------------------------------------------------------------

// Winning index/indices for one row. Values are the exact strings the server
// formatted (METRIC_ROWS' lambdas) -- always a plain decimal or "n/a", so
// parseFloat is enough and "n/a" drops out as NaN. Needs at least 2 real
// values: BRISQUE/NIQE can be "n/a" for one file and a number for another,
// and a lone value has nothing to have won against.
function bestIndices(direction, values) {
  if (!direction) return [];
  const nums = values.map((v) => parseFloat(v));
  const finite = nums.filter((n) => !Number.isNaN(n));
  if (finite.length < 2) return [];
  const best = direction > 0 ? Math.max(...finite) : Math.min(...finite);
  return nums.flatMap((n, i) => (n === best ? [i] : []));
}

function renderLedger() {
  const d = state.detail;
  const thead = document.querySelector("#metrics-table thead");
  const tbody = document.querySelector("#metrics-table tbody");
  thead.innerHTML = "";
  tbody.innerHTML = "";
  if (!d) return;

  const headRow = document.createElement("tr");
  const corner = document.createElement("th");
  corner.scope = "col";
  // Not "Metric": dimensions and file size are reference only, and quality
  // score is the composite they don't feed.
  corner.textContent = "Measurement";
  headRow.appendChild(corner);
  d.paths.forEach((path, j) => {
    const th = document.createElement("th");
    th.scope = "col";
    if (isKept(d, j)) th.classList.add("col-pick");
    const btn = document.createElement("button");
    btn.type = "button";
    btn.className = "col-head-btn";
    btn.textContent = isKept(d, j) ? `${j + 1} · keeping` : String(j + 1);
    btn.title = multiKeep(d) ? `${path} — click to look at it` : `${path} — click to keep this one instead`;
    btn.addEventListener("click", () => selectFile(j));
    th.appendChild(btn);
    headRow.appendChild(th);
  });
  thead.appendChild(headRow);

  let prevWasReference = null;
  d.metrics.forEach(({ label, values, direction, kind }) => {
    // A row that's "n/a" for every file (BRISQUE/NIQE without their optional
    // packages) says nothing about this group; the Help sheet explains why.
    if (values.every((v) => v === "n/a")) return;
    const isScore = kind === "score";
    const isReference = kind === "reference";
    const winners = isScore ? [] : bestIndices(direction, values);

    const tr = document.createElement("tr");
    if (isReference) tr.classList.add("row-reference");
    else if (prevWasReference) tr.classList.add("row-first-scored");
    if (isScore) tr.classList.add("row-score");
    prevWasReference = isReference;

    const th = document.createElement("th");
    th.scope = "row";
    th.textContent = label;
    tr.appendChild(th);

    values.forEach((v, j) => {
      const td = document.createElement("td");
      if (isKept(d, j)) td.classList.add("col-pick");
      if (isScore) {
        const cell = document.createElement("span");
        cell.className = "score-cell";
        const track = document.createElement("span");
        track.className = "score-track";
        track.setAttribute("aria-hidden", "true");
        const fill = document.createElement("span");
        fill.className = "score-fill";
        fill.style.width = `${clamp(parseFloat(v) || 0, 0, 1) * 100}%`;
        track.appendChild(fill);
        const num = document.createElement("span");
        num.className = "score-num";
        num.textContent = v;
        cell.append(track, num);
        td.appendChild(cell);
      } else {
        td.textContent = v;
        if (winners.includes(j)) {
          td.classList.add("is-best");
          td.title = "Best value in this row";
        } else if (v === "n/a") {
          td.classList.add("is-na");
          // Names the state, not a cause: "n/a" means either the optional
          // package isn't installed or the measurement failed on this one
          // file, and the UI can't tell which.
          td.title = "Not measured for this file — either an optional measurement that isn't available here, or it failed on this image. See Help.";
        }
      }
      tr.appendChild(td);
    });
    tbody.appendChild(tr);
  });

  const notes = [];
  if (d.all_identical) notes.push("Identical files — keeping any one loses nothing");
  else if (d.is_close_call) notes.push("Close call — the top two different files scored nearly the same");
  $("ledger-note").textContent = notes.join(" · ");
  $("ledger-note").className = d.is_close_call ? "ledger-note is-close" : "ledger-note";
}

function setLedgerOpen(open) {
  state.ledgerOpen = open;
  $("ledger-scroll").hidden = !open;
  $("ledger-toggle").setAttribute("aria-expanded", String(open));
  layoutStage();
}

// Dragging the ledger header trades height between the stage and the table.
// Growth is capped at the stage's 160px floor (.review's first row).
function attachLedgerResize() {
  const head = document.querySelector(".ledger-head");
  const scroll = $("ledger-scroll");
  head.addEventListener("pointerdown", (e) => {
    if (e.button !== 0 || e.target.closest("button")) return;
    if (!state.ledgerOpen) setLedgerOpen(true);
    const startY = e.clientY, startH = scroll.getBoundingClientRect().height;
    const maxH = startH + $("stage").getBoundingClientRect().height - 160;
    head.setPointerCapture(e.pointerId);
    const move = (ev) => {
      const h = Math.min(maxH, Math.max(0, startH + startY - ev.clientY));
      scroll.style.height = scroll.style.maxHeight = h + "px";
    };
    const up = () => {
      head.removeEventListener("pointermove", move);
      head.removeEventListener("pointerup", up);
      head.removeEventListener("pointercancel", up);
    };
    head.addEventListener("pointermove", move);
    head.addEventListener("pointerup", up);
    head.addEventListener("pointercancel", up);
    e.preventDefault();
  });
}

// ---------------------------------------------------------------------------
// Decision bar
// ---------------------------------------------------------------------------

function renderDecision() {
  const el = $("consequence");
  el.innerHTML = "";
  const d = state.detail;
  if (!d) {
    if (state.status === "scanning" && !state.streaming) el.textContent = "Scanning — confirm and skip resume when it finishes.";
    else if (state.status === "scanning") el.textContent = "Still scanning — groups appear as they're found, and you can decide them now.";
    else el.textContent = state.groups.length ? "No group selected." : "";
    return;
  }
  const kept = keptIndices(d);
  const nMoved = d.paths.length - kept.length;
  const dest = state.params ? state.params.dest : "the destination folder";

  const add = (text, cls) => {
    const s = document.createElement(cls ? "span" : "span");
    if (cls) s.className = cls;
    s.textContent = text;
    el.appendChild(s);
  };
  const strong = (text) => {
    const s = document.createElement("strong");
    s.textContent = text;
    el.appendChild(s);
  };
  // Names every kept file, not just the pick: with several kept, this is the
  // one place the whole decision reads as a sentence before anything moves.
  const keptNames = () => kept.forEach((j, n) => {
    if (n) add(n === kept.length - 1 ? " and " : ", ");
    strong(`[${j + 1}] ${d.paths[j]}`);
  });

  // Under --dry-run nothing is ever moved, so the sentence the user reads
  // before acting has to be conditional too -- stating "moves 5 files" under
  // a banner that says no file will be moved is the wrong voice in the one
  // place that describes a destructive action.
  const dry = !!(state.params && state.params.dry_run);
  const files = `${nMoved} file${nMoved === 1 ? "" : "s"}`;

  if (d.status === "confirmed") {
    add(dry ? "Marked kept (dry run) " : "Kept ");
    keptNames();
    add(dry ? `. ${files} would have moved to ${dest}.` : `. ${files} moved to ${dest} — Undo keep moves them back.`);
    if (d.needs_reapply) add("  Kept files changed since confirming — confirm again to apply it.", "warn");
  } else if (d.status === "skipped") {
    add("Skipped — every file left where it is. Confirming would keep ");
    keptNames();
    add(` and move ${nMoved} other${nMoved === 1 ? "" : "s"}.`);
  } else {
    add(dry ? "Confirm would keep " : "Confirm keeps ");
    keptNames();
    if (!nMoved) add(dry ? " and move nothing else." : " and moves nothing else.");
    else add(dry ? ` and would move ${files} to ${dest} — dry run, so nothing actually moves.` : ` and moves ${files} to ${dest}.`);
    if (!isKept(d, d.suggested_idx)) {
      add(`  Suggested was [${d.suggested_idx + 1}] ${d.paths[d.suggested_idx]}.`);
    }
  }
}

// A dimmed control that doesn't say why reads as broken rather than as "not
// yet". Help is never disabled: the one control that explains the app has to
// work when there's nothing to review.
const NO_GROUP_REASON = "Nothing to act on yet — pick a group in the list first.";
const SCAN_LOCKED_MSG = "A scan is running — decisions are locked until it finishes.";

function updateActionButtons() {
  const hasGroup = !!state.detail && !decisionsLocked();
  for (const id of ["btn-confirm", "btn-skip", "btn-open"]) {
    const btn = $(id);
    if (!btn.dataset.enabledTitle) btn.dataset.enabledTitle = btn.title;
    btn.disabled = !hasGroup;
    btn.title = hasGroup
      ? btn.dataset.enabledTitle
      : (state.status === "scanning" ? "Locked while a scan is running." : NO_GROUP_REASON);
  }
  // Skip does three different things depending on where the group stands,
  // and one of them moves files back out of the destination folder. The
  // label has to say which -- "Skip group" on a confirmed group described
  // the opposite of what pressing it does.
  const skip = $("btn-skip");
  const status = state.detail ? state.detail.status : "pending";
  if (hasGroup && status === "confirmed") {
    skip.textContent = "Undo keep";
    skip.dataset.enabledTitle = "Move this group's files back where they came from, and decide it again. Shortcut: Delete, Backspace or S";
  } else if (hasGroup && status === "skipped") {
    skip.textContent = "Un-skip group";
    skip.dataset.enabledTitle = "Put this group back in the queue as pending. Shortcut: Delete, Backspace or S";
  } else {
    skip.textContent = "Skip group";
    skip.dataset.enabledTitle = "Leave every file in this group where it is and move on. Shortcut: Delete, Backspace or S";
  }
  if (hasGroup) skip.title = skip.dataset.enabledTitle;
  // Confirming a group that's already applied exactly as shown moves
  // nothing, so the button says so instead of inviting a no-op.
  if (hasGroup && alreadyApplied(state.detail)) {
    const confirm = $("btn-confirm");
    confirm.disabled = true;
    confirm.title = "Already applied as shown. Pick a different file, or Keep too, to change it — then confirm again.";
  }
}

function alreadyApplied(d) {
  return d.status === "confirmed" && !d.needs_reapply;
}

// ---------------------------------------------------------------------------
// Rendering entry points
// ---------------------------------------------------------------------------

function renderGroup() {
  buildStage();
  renderSwitcher();
  renderLedger();
  renderDecision();
  renderAppState();
  layoutStage();
}

// Re-render everything that depends on the active group without rebuilding
// the stage's <img> layers -- rebuilding them on every pick would re-decode
// the images and destroy the instant flip.
function renderPickChange() {
  const d = state.detail;
  if (d) {
    stageImgs.forEach((img, j) => {
      img.classList.toggle("is-active", j === shownIdx());
      labelStageImg(img, j);
    });
    $("stage").setAttribute("aria-labelledby", `cand-${shownIdx()}`);
  }
  renderSwitcher();
  renderLedger();
  renderDecision();
  layoutStage();
}

// ---------------------------------------------------------------------------
// Actions -- pick/confirm/skip, via the server-side pick/confirm/skip
// endpoints (duplicates_web.py), themselves built on the same
// duplicates_core apply_pick/unapply/pick_needs_reapply primitives.
// ---------------------------------------------------------------------------

function applyGroupPatch(i, data, keepLocalPick = false) {
  // Pins ride the same queue as picks, so a stale response is stale for both.
  const local = state.detail && i === state.activeIndex ? state.detail : data;
  const pick = keepLocalPick ? local.current_pick : data.current_pick;
  const alsoKeep = keepLocalPick ? (local.also_keep || []) : (data.also_keep || []);
  state.groups[i] = {
    index: i,
    status: data.status,
    file_count: data.paths.length,
    current_pick: pick,
    also_keep: alsoKeep,
    suggested_idx: data.suggested_idx,
    is_close_call: data.is_close_call,
    identical: data.all_identical,
    ...localSummary({ ...data, current_pick: pick, also_keep: alsoKeep }),
  };
  if (i === state.activeIndex) state.detail = { ...data, current_pick: pick, also_keep: alsoKeep };
  // A decision can move the trust tally; GET /api/group carries no offer.
  if ("trust" in data) state.trust = data.trust || null;
  renderQueue();
  renderNotices();
  if (i === state.activeIndex) renderPickChange();
  renderAppState();
}

// Every /pick runs through one promise chain, so the last key pressed is
// always the last write the server sees. Two picks in flight at once could
// otherwise land out of order and leave the server holding an earlier
// choice -- and /confirm moves files against the server's pick, not this
// tab's. confirmGroup() awaits this chain before acting for the same reason.
let pickChain = Promise.resolve();
let pendingPicks = 0;
let confirming = false;

// The mutating POSTs carry ?g=<generation>; the server answers 409 once a
// rescan has replaced the groups this tab is looking at. Reload rather than
// toasting a raw error -- index i now means a different group entirely.
let staleReload = null;

async function handleStale() {
  if (staleReload) return staleReload;   // queued POSTs all 409 together
  staleReload = staleReloadNow();
  try { await staleReload; } finally { staleReload = null; }
}

async function staleReloadNow() {
  showToast("A rescan replaced these groups — reloading this view.", true);
  try {
    await refreshState();
    await loadFirstPending();
  } catch (e) {
    showToast(`Couldn't reload after the rescan: ${e.message}`, true);
  }
}

// Reset to the first group still awaiting a decision.
async function loadFirstPending() {
  state.detail = null;
  state.activeIndex = -1;
  if (!state.groups.length) { renderGroup(); return; }
  const first = state.groups.findIndex((g) => g.status === "pending");
  await loadGroup(first >= 0 ? first : 0);
}

function pick(j) {
  const i = state.activeIndex;
  const d = state.detail;
  if (i < 0 || !d || j < 0 || j >= d.paths.length) return pickChain;
  if (decisionsLocked()) { showToast(SCAN_LOCKED_MSG); return pickChain; }
  // A pick queued behind an in-flight confirm would race it on the wire and
  // could move files for a candidate the user never saw confirmed.
  if (confirming) { showToast("Confirming — the pick is locked until it lands."); return pickChain; }

  // Optimistic: the flip must be instant, that's the point of the stage.
  d.current_pick = j;
  state.groups[i].current_pick = j;
  // Mirrors the server: a pick drops its own index from also_keep.
  d.also_keep = (d.also_keep || []).filter((k) => k !== j);
  state.groups[i].also_keep = d.also_keep;
  Object.assign(state.groups[i], localSummary(d));
  renderPickChange();
  renderQueue();

  return queueStaging(i, "pick", { idx: j }, "change the pick");
}

// A tab, digit, arrow or ledger header: with one file kept that's a pick (the
// stage is the keeper); with several it only changes what's on show, so
// comparing can never swap a kept file out or add one in.
function selectFile(j) {
  const d = state.detail;
  if (!d || j < 0 || j >= d.paths.length) return pickChain;
  if (!multiKeep(d)) return pick(j);
  view.shown = j;
  renderPickChange();
  return pickChain;
}

// The Keep bar: keep file j as well, or stop keeping it. Same queue as
// pick() -- confirm awaits pickChain, so a K followed at once by Enter still
// lands before anything moves. The server always keeps current_pick, so
// un-keeping the pick while others stay kept hands the pick to one of them
// first; un-keeping the only kept file isn't possible (Skip keeps them all).
function togglePin(j) {
  const i = state.activeIndex;
  const d = state.detail;
  if (i < 0 || !d || j < 0 || j >= d.paths.length) return pickChain;
  if (decisionsLocked()) { showToast(SCAN_LOCKED_MSG); return pickChain; }
  if (confirming) { showToast("Confirming — kept files are locked until it lands."); return pickChain; }

  const kept = keptIndices(d);
  if (kept.length === 1 && kept[0] === j) {
    showToast("Each group keeps at least one file — pick another to swap, or Skip group to keep them all.");
    return pickChain;
  }
  // Entering multi-keep pins the stage where it is, so the stage doesn't
  // jump when the tabs stop picking.
  if (!multiKeep(d)) view.shown = shownIdx();
  const pins = new Set(d.also_keep || []);
  let chain;
  if (!kept.includes(j)) {
    pins.add(j);
    chain = () => queueStaging(i, "keep", { idx: j, keep: true }, "keep that file");
  } else if (j !== d.current_pick) {
    pins.delete(j);
    chain = () => queueStaging(i, "keep", { idx: j, keep: false }, "stop keeping that file");
  } else {
    const next = kept.find((k) => k !== j);
    pins.delete(j);
    pins.delete(next);  // the server's pick route drops it too
    d.current_pick = next;
    state.groups[i].current_pick = next;
    chain = () => {
      queueStaging(i, "pick", { idx: next }, "stop keeping that file");
      return queueStaging(i, "keep", { idx: j, keep: false }, "stop keeping that file");
    };
  }
  d.also_keep = [...pins].sort((a, b) => a - b);
  state.groups[i].also_keep = d.also_keep;
  // Back to one kept file: the stage is the keeper again.
  if (!multiKeep(d)) view.shown = null;
  Object.assign(state.groups[i], localSummary(d));
  renderPickChange();
  renderQueue();
  return chain();
}

function queueStaging(i, route, body, what) {
  pendingPicks += 1;
  pickChain = pickChain
    .then(() => api(`/api/group/${i}/${route}?g=${state.generation}`, { method: "POST", body: JSON.stringify(body) }))
    .then((data) => {
      pendingPicks -= 1;
      // While more picks are queued, this response is already stale for the
      // pick field -- keep the local one and take the rest.
      applyGroupPatch(i, data, pendingPicks > 0);
    })
    .catch(async (e) => {
      pendingPicks -= 1;
      if (e.status === 409) return handleStale();
      showToast(`Couldn't ${what}: ${e.message}`, true);
      // The optimistic change never reached the server, so confirm would
      // keep different files than the page is showing: re-read what it holds.
      // A later queued pick will land the truth itself, so only the last
      // failure has to repair.
      if (pendingPicks > 0) return;
      try {
        applyGroupPatch(i, await api(`/api/group/${i}`));
      } catch (err) {
        showToast(`Lost track of which file the server is keeping (${err.message}) — reload before confirming.`, true);
      }
    });
  return pickChain;
}

function pickRelative(delta) {
  const d = state.detail;
  if (!d) return;
  const n = d.paths.length;
  selectFile(((shownIdx() + delta) % n + n) % n);
}

async function confirmGroup() {
  const i = state.activeIndex;
  if (i < 0 || !state.detail || confirming) return;
  // Not just the disabled button: C is a keyboard shortcut, and a keypress
  // that silently POSTs into a rescan comes back 409 and gets reported to the
  // user as "a rescan replaced these groups" -- which hasn't happened yet.
  if (decisionsLocked()) { showToast(SCAN_LOCKED_MSG); return; }
  confirming = true;
  try {
    await pickChain;  // the server must be holding the pick that's on screen
    // After the chain, so a pick still in flight has updated needs_reapply.
    // The server would move nothing, and a receipt saying "N files moved"
    // again would be false.
    if (state.activeIndex === i && state.detail && alreadyApplied(state.detail)) {
      showToast(`Group ${i + 1} is already applied as shown — change which files are kept to apply something else.`);
      return;
    }
    const data = await api(`/api/group/${i}/confirm?g=${state.generation}`, { method: "POST" });
    applyGroupPatch(i, data);
    const kept = keptIndices(data);
    const moved = data.paths.length - kept.length;
    const files = `${moved} file${moved === 1 ? "" : "s"}`;
    // Named off the confirm response, never off the pick at key-press: the
    // toast has to say the files the server actually kept.
    const name = kept.map((j) => data.paths[j]).join(", ");
    // A real move gets said out loud, with the way back: the group advances
    // immediately, so the decision bar is already describing the next group
    // by the time the user looks down at it.
    showReceipt(state.params && state.params.dry_run
      ? `Dry run: group ${i + 1} would keep ${name} and move ${files}. Nothing was moved.`
      : `Group ${i + 1}: kept ${name}, ${files} moved.`, i);
    advance();
  } catch (e) {
    if (e.status === 409) await handleStale();
    else showToast(`Confirm failed: ${e.message}`, true);
  } finally {
    confirming = false;
  }
}

// The middle button and S/Delete/Backspace: Skip on a pending group,
// Un-skip on a skipped one, Undo keep on a confirmed one.
async function skipGroup() {
  const i = state.activeIndex;
  if (i < 0 || !state.detail) return;
  if (decisionsLocked()) { showToast(SCAN_LOCKED_MSG); return; }
  if (state.detail.status === "confirmed") return undoKeep(i);
  try {
    await pickChain;
    const data = await api(`/api/group/${i}/skip?g=${state.generation}`, { method: "POST" });
    applyGroupPatch(i, data);
    if (data.status === "skipped") advance();
  } catch (e) {
    if (e.status === 409) await handleStale();
    else showToast(`Skip failed: ${e.message}`, true);
  }
}

// Undo keep reopens the group where it stands, pending, rather than skipping
// it and moving on: someone undoing a keep wants to decide that group again,
// and used to have to find it and un-skip it first. Files coming back out of
// the destination is a second real move, so it's said as plainly as the
// first -- and under dry run the receipt still changes, or the "would keep"
// line from the confirm would be left describing a decision that's gone.
async function undoKeep(i) {
  try {
    await pickChain;
    const data = await api(`/api/group/${i}/undo?g=${state.generation}`, { method: "POST" });
    applyGroupPatch(i, data);
    const moved = data.restored;
    showReceipt(state.params && state.params.dry_run
      ? `Dry run: group ${i + 1} is undecided again. Nothing had moved.`
      : `Group ${i + 1}: ${moved} file${moved === 1 ? "" : "s"} moved back — decide it again.`, i);
    $("stage").focus({ preventScroll: true });
  } catch (e) {
    if (e.status === 409) await handleStale();
    else showToast(`Undo failed: ${e.message}`, true);
  }
}

function advance() {
  const n = state.groups.length;
  if (!n) return;
  for (let off = 1; off <= n; off++) {
    const j = (state.activeIndex + off) % n;
    if (state.groups[j].status === "pending") {
      loadGroup(j);
      // Focus follows the review, not the button that was clicked: leaving it
      // on Confirm means the next Enter or Space fires that button again --
      // against the group that just slid in underneath it.
      $("stage").focus({ preventScroll: true });
      return;
    }
  }
  showToast(scanStillPublishing()
    ? "Caught up — more groups will appear as the scan finds them."
    : "That was the last one — every group is reviewed.");
}

// N: the next group still pending, wherever it is. The arrows walk every
// group, decided or not; this one skips straight to work left to do.
function nextPending() {
  const n = state.groups.length;
  for (let off = 1; off <= n; off++) {
    const j = (Math.max(state.activeIndex, 0) + off) % n;
    if (state.groups[j].status === "pending" && j !== state.activeIndex) { loadGroup(j); return; }
  }
  showToast(scanStillPublishing()
    ? "No other group is waiting yet — more appear as the scan finds them."
    : "No other group is waiting for a decision.");
}

function stepGroup(delta) {
  const n = state.groups.length;
  if (!n) return;
  const next = state.activeIndex < 0 ? 0 : (state.activeIndex + delta + n) % n;
  loadGroup(next);
}

function openFullRes() {
  const d = state.detail;
  if (!d) return;
  window.open(`/api/full/${d.index}/${shownIdx()}?g=${state.generation}`, "_blank", "noopener");
}

// ---------------------------------------------------------------------------
// Scan panel + SSE progress
// ---------------------------------------------------------------------------

function setScanPanelOpen(open) {
  $("scan-panel").hidden = !open;
  $("scope-toggle").setAttribute("aria-expanded", String(open));
  if (open) $("f-directory").focus();
  else disarmRescan();
  layoutStage();
}

function populateForm() {
  const p = state.params;
  if (!p) return;
  $("f-directory").value = p.directory;
  $("f-threshold").value = p.threshold;
  $("f-recursive").checked = p.recursive;
  // Blank when it's the directory's own _duplicates/, so it follows a changed
  // directory. Prefilled with the old absolute path, the next scan moved the
  // new library's duplicates into the first directory's folder.
  $("f-dest").value = p.dest_is_default ? "" : (p.dest || "");
  $("f-dry-run").checked = p.dry_run;
}

// A rescan replaces the groups and the server's record of what moved, so
// anything decided so far is gone once it starts: Undo keep stops working
// for every confirmed group, and skipped groups come back as pending. The
// first Scan says so; the second goes ahead.
let rescanArmed = false;

function rescanCost() {
  const { confirmed, skipped } = reviewCounts();
  if (!confirmed && !skipped) return "";
  const dry = !!(state.params && state.params.dry_run);
  const lost = [];
  if (confirmed) {
    lost.push(dry
      ? `${groupWord(confirmed)} marked kept ${confirmed === 1 ? "goes" : "go"} back to undecided`
      : `${groupWord(confirmed)} you kept can't be undone from this page any more — every move is listed in ${state.params.dest}/moves.log`);
  }
  if (skipped) lost.push(`${groupWord(skipped)} you skipped ${skipped === 1 ? "comes" : "come"} back as pending`);
  return `Scanning again starts a new review: ${lost.join(", and ")}. Press Scan again to go ahead.`;
}

function disarmRescan() {
  rescanArmed = false;
  $("scan-warning").hidden = true;
  renderScanButton();
}

// One scan at a time: the server refuses a second with 409, so the button
// says so up front rather than after a click.
function renderScanButton() {
  const btn = $("scan-btn");
  const busy = state.status === "scanning";
  btn.disabled = busy;
  btn.title = busy ? "A scan is already running — start another once it finishes." : "";
  btn.textContent = rescanArmed ? "Scan anyway" : "Scan";
}

// The bar fills once per phase, so each says which of the two it is -- a
// bar that reaches the end and starts over reads as the scan restarting.
// The core's own labels stay terse for the CLI's progress line.
const PHASE_LABELS = {
  Hashing: "Step 1 of 2 · Finding look-alikes",
  Analyzing: "Step 2 of 2 · Measuring quality",
};

function renderProgress(data) {
  const pct = data.total > 0 ? (100 * data.done) / data.total : 0;
  $("scanning-fill").style.width = `${pct}%`;
  // Just the phase: the directory being scanned is already the biggest
  // thing in the command bar, and uppercased at this size it reads as
  // shouting a path at someone who chose it ten seconds ago.
  $("scanning-phase").textContent = PHASE_LABELS[data.label] || data.label || "Reading the directory";
  $("scanning-count").textContent = data.total > 0
    ? `${fmtInt(data.done)} / ${fmtInt(data.total)}`
    : "…";
}

// How long the stream may stay down before the user is told. EventSource
// reconnects on its own, so a blip must not raise an alarm -- only a
// connection that never comes back.
const PROGRESS_GRACE_MS = 15000;
let progressGraceTimer = null;

// The stream is gone for good: unlock the UI rather than leaving every
// control disabled behind a "scanning" state that will never end.
async function progressLost(es) {
  if (quitting) return;  // we stopped the server ourselves; the curtain explains it
  clearTimeout(progressGraceTimer);
  progressGraceTimer = null;
  es.close();
  if (state.eventSource === es) state.eventSource = null;
  showToast("Lost contact with the scan — the server may have stopped. Reload once it's back.", true);
  try { await refreshState(); } catch { /* the server is unreachable too */ }
  if (state.status === "scanning") {
    state.status = "error";
    // Clear streaming with it: decisionsLocked() and the action buttons key
    // off the pair, and a stale `true` here would keep them enabled against a
    // scan we've lost contact with.
    state.streaming = false;
    state.error = "Lost contact with the running scan.";
    renderNotices();
    renderAppState();
    renderQueue();
  }
}

// Highest group count this stream has reported, so a re-read of /api/state is
// triggered once per new group rather than on every progress frame.
let lastSeenGroups = 0;

function connectProgress() {
  lastSeenGroups = 0;
  if (state.eventSource) state.eventSource.close();
  clearTimeout(progressGraceTimer);
  progressGraceTimer = null;
  const es = new EventSource("/api/progress");
  state.eventSource = es;
  state.status = "scanning";
  renderAppState();
  renderQueue();

  es.onerror = () => {
    if (es !== state.eventSource) return;
    // CLOSED means the browser gave up; otherwise it is retrying, and only a
    // retry that never succeeds is worth surfacing.
    if (es.readyState === EventSource.CLOSED) { progressLost(es); return; }
    if (progressGraceTimer) return;
    progressGraceTimer = setTimeout(() => {
      progressGraceTimer = null;
      if (es === state.eventSource && es.readyState !== EventSource.OPEN) progressLost(es);
    }, PROGRESS_GRACE_MS);
  };

  es.onmessage = (ev) => {
    clearTimeout(progressGraceTimer);
    progressGraceTimer = null;
    let data;
    // A malformed frame is not a dead server -- drop it and keep listening.
    try { data = JSON.parse(ev.data); } catch { return; }
    state.progress = data;
    renderProgress(data);
    if (data.status === "scanning") {
      // state.streaming, not just a growing count: during a RESCAN this count
      // is the *old* group list, which is still on screen and about to be
      // replaced wholesale. Acting on it would load a doomed group into
      // state.detail and arm confirm/skip against groups that are going away.
      // Only a streaming scan publishes into the live list.
      //
      // Not while a pick or confirm is in flight either: refreshState replaces
      // state.groups wholesale and would briefly undo the optimistic flip.
      if (state.streaming && data.groups > lastSeenGroups && !confirming && pendingPicks === 0) {
        refreshState()
          .then(() => {
            // Advanced only on success -- a rejected refresh must leave the
            // cue intact so the next frame retries it 0.2s later, rather than
            // stranding the reviewer on a progress bar with groups waiting.
            lastSeenGroups = data.groups;
            // Open a group when there's nothing to act on where the reviewer
            // is: no group yet, or the open one is already decided (they
            // caught up with the scan and are parked on it).
            return state.detail && state.detail.status === "pending"
              ? null
              : loadFirstPending();
          })
          .catch(() => { /* cue not consumed; the next frame retries */ });
      } else {
        renderScanTally();  // just the readout, never a full queue rebuild
      }
      return;
    }

    // Must close explicitly: a browser EventSource treats a closed stream as
    // an error and reconnects a few seconds later, which would re-open this
    // endpoint forever once the scan is done.
    es.close();
    state.eventSource = null;
    refreshState()
      .then(loadFirstPending)
      .catch((e) => {
        // Don't leave the UI believing a stream is still live: state.status
        // is locally "scanning" and state.streaming stale true, which would
        // keep decisions unlocked against a state we just failed to read.
        state.status = "error";
        state.streaming = false;
        state.error = "The scan finished, but its result didn't load.";
        renderNotices();
        renderAppState();
        renderQueue();
        showToast(`Scan finished, but the result didn't load: ${e.message}`, true);
      });
  };
}

// ---------------------------------------------------------------------------
// Help sheet, rendered from /api/metrics-info so it can't drift from what's
// actually scored -- same principle as find_duplicates.py's _help_body.
// ---------------------------------------------------------------------------

let lastFocused = null;

// Which sheet is on screen, by id -- help and the quit dialog share the
// .sheet markup, so a bare querySelector(".sheet-panel") would return
// whichever comes first in the document rather than the one being shown.
let openSheetId = null;

function openSheet(id) {
  lastFocused = document.activeElement;
  $(id).hidden = false;
  openSheetId = id;
  sheetPanel().focus();
}

function closeSheet() {
  if (!openSheetId) return;
  $(openSheetId).hidden = true;
  openSheetId = null;
  if (lastFocused && lastFocused.focus) lastFocused.focus();
}

function sheetPanel() {
  return openSheetId ? $(openSheetId).querySelector(".sheet-panel") : null;
}

async function showHelp() {
  const body = $("help-body");
  try {
    const info = await api("/api/metrics-info");
    body.innerHTML = "";
    body.appendChild(helpContent(info));
  } catch (e) {
    body.textContent = `Couldn't load the metric list: ${e.message}`;
  }
  openSheet("help-sheet");
}

function helpContent(info) {
  const frag = document.createDocumentFragment();
  const h = (tag, text, cls) => {
    const el = document.createElement(tag);
    if (text) el.textContent = text;
    if (cls) el.className = cls;
    return el;
  };

  frag.appendChild(h("h3", "The quality score"));
  frag.appendChild(h("p", "A weighted composite of the measurements below, normalized 0–1 within this group only — min-max against the other files here, so it never compares across different photos. It's a hand-tuned heuristic, not a lab measurement: treat it as a strong hint, and look harder when the group is flagged as a close call."));
  frag.appendChild(h("p", "Dimensions and file size are shown for reference and do not feed the score."));

  // In the ledger's own words, with each measurement's real share of the
  // score: the weights are rescaled over whatever produced a value, so a
  // metric that never does (BRISQUE/NIQE, whose packages aren't installed on
  // purpose) is named once as not counting rather than listed at a weight it
  // never has.
  frag.appendChild(h("h3", "What the score is made of, by influence"));
  const ul = h("ul", null, "metric-list");
  const notCounting = [];
  info.metrics.forEach((m) => {
    if (!m.counts) { notCounting.push(m.label.replace(/ \(.*\)$/, "")); return; }
    const li = document.createElement("li");
    li.appendChild(h("span", `${Math.round(m.share * 100)}%`, "weight"));
    const right = document.createElement("span");
    right.appendChild(h("span", m.label, "metric-name"));
    right.appendChild(document.createElement("br"));
    right.appendChild(h("span", m.description, "metric-desc"));
    li.appendChild(right);
    ul.appendChild(li);
  });
  frag.appendChild(ul);
  if (notCounting.length) {
    frag.appendChild(h("p", `${notCounting.join(" and ")}, optional no-reference scores, produced no value in this review, so they count toward nothing here and their rows stay out of the table.`));
  }

  frag.appendChild(h("h3", "Reading the stage"));
  frag.appendChild(h("p", "One file fills the stage at a time and every file in the group is laid out in exactly the same frame, so moving between them changes the pixels and nothing else — the sharper file is the one that stops looking soft. With one file kept, the file on the stage is the file you're keeping. If a group caught a different photo alongside real duplicates, press + Keep too under it (or Shift and its number, or K for the file on the stage). While more than one file is kept, the tabs and arrows only change what's on the stage, and the Keep bars alone decide what stays. A group of two to four shows them side by side instead, with the kept ones outlined in blue — unless a group of three or four holds a really huge photo (over 50 megapixels) or the window is too narrow to give each its own usable pane."));
  frag.appendChild(h("p", "A file tagged Same file as 1 (or another number) is byte for byte the same as that one, so there is nothing to compare: keep whichever you like. A group made only of such copies says Identical files above the table, and Keep one of each, under the queue count, confirms every such group at once, keeping the file shown in each and leaving groups with any real difference for you. On a scan of subfolders, once you've kept only what was in one folder every time it was up against another (five groups or more), Trust that folder appears there too: in every pending group with a file there it keeps all of that folder's files and moves only the files outside it. Groups you've decided or started on stay as you left them. A close call is measured between the top file and the best file that actually differs from it."));
  frag.appendChild(h("p", "Click the stage (or press Z) to inspect at 1:1; a click zooms in on the exact spot under the pointer. On a very large photo, 1:1 shows only a sliver: drag the zoom slider at the bottom-right of the stage to inspect at a lower level instead, and every later group opens at that level. The − and = keys step it. At that zoom the largest file in the group is shown at its true pixels and the others are scaled to match the same part of the scene, so an export upscaled from a smaller original gives itself away. Scroll the wheel (or pinch) to zoom in and out around the pointer. Drag or hold shift with the arrow keys to pan; the spot you're inspecting stays put as you move between files, and side-by-side panes pan together."));
  frag.appendChild(h("p", "n/a in the table means that measurement has no value for that file — either it's an optional measurement that isn't available here, or it failed on that one image. A measurement missing for any file is dropped from the whole group's score and the remaining weights are rescaled, so the group is still scored, just on fewer inputs."));

  frag.appendChild(h("h3", "Keyboard"));
  const keys = document.createElement("dl");
  keys.className = "keys";
  [
    ["← →", "Move between the files in this group"],
    ["1 – 9", "Keep a specific file (just look at it, while several are kept)"],
    ["Shift + 1 – 9", "Keep that file as well, or stop keeping it"],
    ["K", "Same, for the file on the stage"],
    ["↑ ↓", "Move between groups"],
    ["N", "Next group still waiting for a decision"],
    ["Enter / C", "Confirm keep"],
    ["S / Delete / Backspace", "Skip group — on a confirmed group, Undo keep: move its files back and decide it again"],
    ["Z", "Inspect (at the zoom slider's level)"],
    ["− / =", "Zoom out / in"],
    ["Shift + arrows", "Pan while inspecting"],
    ["O", "Open the file on the stage full-res in a new tab"],
    ["M", "Show or hide the measurements"],
    ["? / F1", "This panel"],
    ["Esc", "Stop inspecting; close the scan panel or this one"],
    ["Q, Q", "Quit — press twice to stop the server"],
  ].forEach(([k, v]) => {
    keys.appendChild(h("dt", k));
    keys.appendChild(h("dd", v));
  });
  frag.appendChild(keys);

  frag.appendChild(h("h3", "Stopping and finishing"));
  frag.appendChild(h("p", "Confirm and skip apply immediately — there's no save step and nothing is left half-done, so it's safe to close this tab at any point. Non-kept files are moved, never deleted. Closing the tab leaves the server running, so reopening this URL picks up where you left off."));
  frag.appendChild(h("p", "Quit in the top bar stops the program itself, for every page on this URL — use it when you're done, especially if the scan is running on a machine you'd otherwise have to go and find a terminal on. The button acts on the first click; the Q key asks for a second press, since a stray key would otherwise end the session. It can't be undone from here: starting the review again means running find-duplicates on that machine. The tab closes itself where the browser allows that, and otherwise just tells you the server has stopped."));
  return frag;
}

// aria-modal is a claim the browser doesn't enforce: without this, Tab walks
// straight out of the sheet and into the page behind it.
function trapTab(e) {
  const panel = sheetPanel();
  const items = Array.from(panel.querySelectorAll(
    'button, [href], input, select, textarea, [tabindex]:not([tabindex="-1"])',
  )).filter((el) => !el.disabled && el.offsetParent !== null);
  if (!items.length) { e.preventDefault(); return; }
  const active = document.activeElement;
  const first = items[0];
  const last = items[items.length - 1];
  // The panel itself holds focus when the sheet opens: treat that like being
  // outside, or Shift+Tab from it walks backwards into the page behind.
  const outside = !panel.contains(active) || active === panel;
  if (e.shiftKey && (active === first || outside)) { last.focus(); e.preventDefault(); }
  else if (!e.shiftKey && (active === last || outside)) { first.focus(); e.preventDefault(); }
}

// ---------------------------------------------------------------------------
// Quit: stop the server from the page. The review is meant to be driven from
// another machine -- a NAS or a headless box has no terminal to Ctrl-C -- so
// the exit lives here too. One press does the whole thing: stop the server,
// close the tab.
// ---------------------------------------------------------------------------

let quitting = false;

// The Q key asks twice; the Quit button doesn't. Quitting stops the server
// for every tab on this URL and takes the undo record, every skip and the
// scan cache with it -- on a headless box, getting back means SSH -- and Q
// sits next to S, which skips. So a lone Q only arms it: the Quit label
// says what a second press does, and the arm lapses on its own.
const QUIT_ARM_MS = 3000;
const QUIT_ARM_MSG = "Press Q again to stop the server — for every tab on this URL.";
let quitArmedUntil = 0;
let quitArmTimer = null;

function quitKey() {
  if (Date.now() < quitArmedUntil) { disarmQuit(); quitNow(); return; }
  quitArmedUntil = Date.now() + QUIT_ARM_MS;
  $("btn-quit").textContent = "Q again to quit";
  $("btn-quit").classList.add("is-armed");
  showToast(QUIT_ARM_MSG);
  clearTimeout(quitArmTimer);
  quitArmTimer = setTimeout(disarmQuit, QUIT_ARM_MS);
}

function disarmQuit() {
  clearTimeout(quitArmTimer);
  quitArmedUntil = 0;
  if (quitting) return;
  $("btn-quit").textContent = "Quit";
  $("btn-quit").classList.remove("is-armed");
  if ($("toast").textContent === QUIT_ARM_MSG) $("toast").hidden = true;
}

function groupWord(n) { return `${n} group${n === 1 ? "" : "s"}`; }

async function quitNow() {
  if (quitting) return;
  quitting = true;
  $("btn-quit").disabled = true;
  $("btn-quit").textContent = "Stopping…";
  closeSheet();
  try {
    await api("/api/quit", { method: "POST" });
  } catch {
    // The socket can die before the reply lands. The server is on its way out
    // either way, and the curtain below says exactly that.
  }
  if (state.eventSource) { state.eventSource.close(); state.eventSource = null; }
  clearTimeout(progressGraceTimer);
  progressGraceTimer = null;
  clearTimeout(showToast._t);
  $("toast").hidden = true;
  window.close();
  // A browser only lets a script close a tab the script itself opened, and it
  // refuses silently -- there is nothing to catch. If we're still running a
  // tick later the close was refused, so draw the goodbye instead.
  setTimeout(showFarewell, 150);
}

function showFarewell() {
  const { confirmed, skipped, pending, total } = reviewCounts();
  $("farewell-tally").textContent = !total
    ? "No groups were reviewed."
    : (pending
        ? `${groupWord(total)} — ${confirmed} kept, ${skipped} skipped, ${pending} left unreviewed.`
        : `All ${groupWord(total)} reviewed — ${confirmed} kept, ${skipped} skipped.`);
  const dry = !!(state.params && state.params.dry_run);
  $("farewell-note").textContent = dry
    ? "Dry run: no file was moved. You can close this tab."
    : (confirmed
        ? `The files you kept are where they always were; the rest are in ${state.params.dest}. You can close this tab.`
        : "No file was moved. You can close this tab.");
  $("farewell").hidden = false;
  // The curtain covers the page but doesn't remove it from the tab order:
  // without this, Tab still reaches Confirm keep underneath and fires a
  // request at a server that is gone, with the error toast painting beneath
  // the curtain where nobody sees it.
  for (const el of document.body.children) {
    if (el.id !== "farewell") el.inert = true;
  }
  $("farewell").querySelector(".farewell-panel").focus();
  document.title = "Stopped — duplicate review";
}

// ---------------------------------------------------------------------------
// Keyboard shortcuts. Bindings read KeyboardEvent.code (physical key
// position) rather than .key: an alternate layout remaps .key to a
// different character before the browser sees it.
// ---------------------------------------------------------------------------

function attachKeyboardHandler() {
  document.addEventListener("keydown", (e) => {
    if (e.metaKey || e.ctrlKey || e.altKey) return;
    if (quitting) return;  // the server is gone; every shortcut would fail

    if (openSheetId) {
      if (e.code === "Escape" || e.key === "?" || e.code === "F1") { closeSheet(); e.preventDefault(); }
      else if (e.code === "Tab") trapTab(e);
      return;
    }

    const el = document.activeElement;
    // A focused zoom slider keeps only the keys that move it; every other
    // shortcut still works, and Escape hands focus back.
    if (el && el.id === "zoom-slider") {
      if (e.code === "Escape") { el.blur(); e.preventDefault(); return; }
      if (/^(Arrow|Home$|End$|Page)/.test(e.code)) return;
    }
    else if (el && (el.tagName === "INPUT" || el.tagName === "TEXTAREA")) {
      if (e.code === "Escape") { setScanPanelOpen(false); $("scope-toggle").focus(); e.preventDefault(); }
      return;
    }

    if (e.code === "F1" || e.key === "?") { showHelp(); e.preventDefault(); return; }
    if (e.code === "Escape") {
      if (view.zoom) { setZoom(false); e.preventDefault(); }
      else if (!$("scan-panel").hidden) { setScanPanelOpen(false); e.preventDefault(); }
      return;
    }

    // Held keys must never chain destructive actions: confirm advances to the
    // next group, so one leaned-on Enter would walk the queue moving files
    // group after group. Arrows repeat on purpose (flipping candidates and
    // stepping the queue are both safe).
    const destructive = e.code === "Enter" || e.code === "KeyC"
      || e.code === "Delete" || e.code === "Backspace" || e.code === "KeyS"
      || e.code === "KeyQ";
    if (destructive && e.repeat) { e.preventDefault(); return; }

    // Enter belongs to whatever control has focus. Without this, Enter on
    // Help, Skip, a queue row or a candidate tab would confirm the group and
    // preventDefault would swallow the button's own activation -- a stray
    // Enter or click must never silently confirm/skip a group.
    const focused = document.activeElement;
    const onControl = !!(focused && focused.matches && focused.matches("button, a[href], summary"));

    if (view.zoom && e.shiftKey && e.code.startsWith("Arrow")) {
      const step = { ArrowLeft: [-1, 0], ArrowRight: [1, 0], ArrowUp: [0, -1], ArrowDown: [0, 1] }[e.code];
      panBy(step[0], step[1]);
      e.preventDefault();
    }
    else if (e.code === "ArrowLeft") { pickRelative(-1); e.preventDefault(); }
    else if (e.code === "ArrowRight") { pickRelative(1); e.preventDefault(); }
    else if (e.code === "ArrowUp") { stepGroup(-1); e.preventDefault(); }
    else if (e.code === "Enter") { if (!onControl) { confirmGroup(); e.preventDefault(); } }
    else if (e.code === "ArrowDown") { stepGroup(1); e.preventDefault(); }
    else if (e.code === "KeyC") { confirmGroup(); e.preventDefault(); }
    else if (e.code === "Delete" || e.code === "Backspace" || e.code === "KeyS") { skipGroup(); e.preventDefault(); }
    else if (e.code === "KeyK") { if (!e.repeat && state.detail) togglePin(shownIdx()); e.preventDefault(); }
    else if (e.code === "KeyZ") { setZoom(!view.zoom); e.preventDefault(); }
    else if (e.code === "Equal" || e.code === "NumpadAdd") { stepZoom(1); e.preventDefault(); }
    else if (e.code === "Minus" || e.code === "NumpadSubtract") { stepZoom(-1); e.preventDefault(); }
    else if (e.code === "KeyO") { openFullRes(); e.preventDefault(); }
    else if (e.code === "KeyM") { setLedgerOpen(!state.ledgerOpen); e.preventDefault(); }
    else if (e.code === "KeyN") { nextPending(); e.preventDefault(); }
    else if (e.code === "KeyQ") { quitKey(); e.preventDefault(); }
    else if (e.code.startsWith("Digit")) {
      const n = parseInt(e.code.slice(5), 10);
      if (n >= 1 && n <= 9 && state.detail && n <= state.detail.paths.length) {
        // A held toggle would flicker the pin on and off.
        if (e.shiftKey) { if (!e.repeat) togglePin(n - 1); } else selectFile(n - 1);
        e.preventDefault();
      }
    }
  });
}

// ---------------------------------------------------------------------------
// Wiring
// ---------------------------------------------------------------------------

function attachHandlers() {
  $("scope-toggle").addEventListener("click", () => setScanPanelOpen($("scan-panel").hidden));
  $("btn-confirm").addEventListener("click", confirmGroup);
  $("btn-skip").addEventListener("click", skipGroup);
  $("btn-open").addEventListener("click", openFullRes);
  $("btn-help").addEventListener("click", showHelp);
  $("help-close").addEventListener("click", closeSheet);
  $("help-scrim").addEventListener("click", closeSheet);
  $("btn-quit").addEventListener("click", quitNow);
  $("btn-identical").addEventListener("click", keepOneOfEachIdentical);
  $("btn-trust").addEventListener("click", trustFolder);
  $("ledger-toggle").addEventListener("click", () => setLedgerOpen(!state.ledgerOpen));

  $("scan-panel").addEventListener("submit", async (e) => {
    e.preventDefault();
    const cost = rescanCost();
    if (cost && !rescanArmed) {
      rescanArmed = true;
      $("scan-warning").textContent = cost;
      $("scan-warning").hidden = false;
      renderScanButton();
      return;
    }
    const body = {
      directory: $("f-directory").value,
      threshold: parseInt($("f-threshold").value, 10),
      recursive: $("f-recursive").checked,
      dest: $("f-dest").value || null,
      dry_run: $("f-dry-run").checked,
    };
    $("scan-btn").disabled = true;
    try {
      await api("/api/scan", { method: "POST", body: JSON.stringify(body) });
      setScanPanelOpen(false);  // also disarms
      state.detail = null;
      state.activeIndex = -1;
      renderProgress({ label: "", done: 0, total: 0 });
      connectProgress();
    } catch (err) {
      // In the panel, next to the field it's about, not in a toast that
      // times out while the path is being fixed.
      rescanArmed = false;
      $("scan-warning").textContent = `Scan didn't start: ${err.message}`;
      $("scan-warning").hidden = false;
      $("f-directory").focus();
    } finally {
      renderScanButton();
    }
  });

  attachStageHandlers();
  attachKeyboardHandler();
  attachLedgerResize();
  window.addEventListener("resize", layoutStage);
}

async function init() {
  attachHandlers();
  // On a short screen the ledger would take the height the stage needs, and
  // the stage is where the decision is actually made -- the candidate strip
  // still carries each file's dimensions, size and score. One press of M (or
  // the header) brings the full table back.
  setLedgerOpen(window.innerHeight >= 940);
  await refreshState();
  populateForm();
  if (state.status === "scanning") connectProgress();
  else await loadFirstPending();
}

init();
