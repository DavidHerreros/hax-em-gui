// AI assistant chat panel: a chat-history sidebar (new / rename / delete, grouped
// by project) beside a streaming conversation with a live activity trace, Markdown
// rendering, and a Stop button. Only routed when /api/assistant/status reports the
// optional hax-em-assistant package is installed (see app.js).
//
// Each chat's conversation + WebSocket + streaming buffers live in a module-level
// record that OUTLIVES the route view, so a question keeps running in the
// background when you leave the page or open another chat: on return the view
// rebuilds from the record and you see the ongoing answering process — or the
// finished answer.
import { h, clear, append } from "../h.js";
import { icon } from "../icons.js";
import { errText, toastError } from "../toast.js";
import { confirmModal } from "./confirmModal.js";
import { assistantChat, api } from "../api.js";
import { renderMarkdown } from "../markdown.js";
import { navigate, currentPath } from "../router.js";
import { store } from "../store.js";
import { createTerminal } from "./terminal.js";
import { runBrowser, folderName } from "./runBrowser.js";
import { jobLabelChips } from "./labels.js";
import { jobTimeEl } from "./jobs.js";
import { rememberWorkflowToOpen } from "./workflows.js";
import { loadCommands, customCommands, findCommand, expandCommand, onCommandsChange,
         slashMenu, openCommandEditor } from "./assistantCommands.js";
import { setFloating } from "./assistantFloat.js";
import { onJobEvent } from "../events.js";
import { cardState, CHOICES, gpuChoice, isCardStub, isLiveCard, isWorkBlock, stubText, workState } from "./scriptCardState.js";
import { placeReply } from "./chatOrder.js";
import { atEnd, keptInner, keptScroll } from "./chatScroll.js";
import { meterState, popoverState, ringSvg } from "./contextMeter.js";
import { fileChip, isImage, showable, refusal, rememberThumb, MAX_FILES, PRIVACY, NO_PROJECT, NOT_SHOWN } from "./chatFiles.js";

const GREETING =
  "Hi! I can help you pick programs and parameters, explain options from the docs, "
  + "diagnose a failed run's log, and reason about results. Ask me anything about your hax workflows.";

// ── persistent controller (survives view unmount) ───────────────────────────
const ctrl = {
  newChatProject: "",      // project_id for the next new chat
  grounded: true,
  hooks: null,             // set by the mounted view; null while unmounted
};
const MAX_ATTACHED = 8;           // runs a chat turn reads (the server caps it too)
// One record per chat with live state in this tab; chats answer side by side, each on its own socket.
function blankChat(project) {
  return {
    id: null,                // persisted chat id (null = unsaved new chat)
    project: project || "",  // project_id of the chat (scopes the run picker, and where its workflows go)
    history: [],             // {role, content}
    attachedRun: null,       // {job_id,label,has_*} attached-run context (primary: full artifacts)
    extraRuns: [],           // more attached runs (MAX_ATTACHED in all): each read like the first
    files: [],               // files picked for the next message: {file, name, size, url (an image's preview)}
    // live turn state (an in-flight answer)
    streaming: false,
    turn: 0,                 // client turn id (echoed on the server's done)
    draining: null,          // a stopped turn whose late frames (up to its done) are dropped
    liveRaw: "",             // partial assistant answer accumulated so far
    liveSteps: [],           // activity-trace step texts for the current turn
    liveActions: [],         // proposed-action records for this turn
    liveQuestion: null,      // a question the assistant is waiting on (ask-and-wait)
    stopped: false,
    liveError: null,         // transient transport/model error — shown, never persisted
    turnNoAct: false,        // this turn came from a command that may not act: its proposals stay drafts
    unread: false,           // an answer finished while the chat was not on screen
    socket: null,            // opened on the first send, closed when the record is dropped
    saving: Promise.resolve(),   // this chat's persist chain
    deleted: false,
  };
}
let active = blankChat("");      // the chat on screen
const kept = new Set([active]);  // active, plus the chats answering or unread in the background
const recordOf = (id) => [...kept].find((c) => c.id === id) || null;
const view = (c) => (c === active ? ctrl.hooks : null);   // the mounted view, while it shows `c`
function drop(c) {
  kept.delete(c);
  if (c.socket) { c.socket.close(); c.socket = null; }
}
// What the floating chat's pill and the chat list show.
const watchers = new Set();
function changed() { for (const fn of watchers) fn(); }
export function onAssistantActivity(fn) { listen(); watchers.add(fn); return () => watchers.delete(fn); }
export function assistantActivity() {
  const all = [...kept];
  return { streaming: all.filter((c) => c.streaming).length, unread: all.some((c) => c.unread) || serverUnread.size > 0,
           pending: all.reduce((n, c) => n + (c.liveQuestion ? 1 : 0) + c.liveActions.filter((r) => !r.resolved).length, 0) };
}
function resolved(rec) { if (rec && !rec.resolved) { rec.resolved = true; changed(); } }

// Messages the server posts into a chat (the run monitor's findings, the assistant's reviews of them),
// also while no browser shows it: merged into its record at their place; unread unless on screen.
const serverUnread = new Set();   // chats with unseen posted messages and no record here
const openBlocks = new Set();     // the working blocks the user expanded, by task (each update re-renders them)
const openSteps = new Set();      // the steps whose code and output the user opened
const stepsScroll = new Map();    // each block's steps list: where the user scrolled it
const taskCache = new Map();      // the last task each card showed: a re-render shows it at once, then refreshes
let listening = false;
function listen() {
  if (listening) return;
  listening = true;
  onJobEvent((m) => {
    if (m.kind === "chat" && m.chat_id) refreshPosted(m.chat_id);
    if (m.kind === "chat_context" && m.chat_id && ctrl.hooks && active.id === m.chat_id) ctrl.hooks.onContext();
  });
  api.chats().then((list) => {
    for (const c of list) if (c.unread && !recordOf(c.id)) serverUnread.add(c.id);
    changed();
  }).catch(() => {});
}
async function refreshPosted(cid) {
  const c = recordOf(cid);
  if (!c) { serverUnread.add(cid); changed(); return; }
  let got;
  try { got = await api.chat(cid); } catch { return; }
  mergePosted(c.history, got.messages || []);
  const v = view(c);
  if (v) { markSeen(c); v.onPosted(); } else c.unread = true;
  changed();
}
// As the server's chats.py merge: a posted message replaces its copy, or goes after its `after`-th own one.
function mergePosted(history, server) {
  for (const m of server) {
    if (!m.posted) continue;
    const i = history.findIndex((x) => x.posted && x.id === m.id);
    if (i >= 0) { history[i] = { ...m, seen: Boolean(history[i].seen || m.seen) }; continue; }
    let own = 0, at = history.length;
    for (let k = 0; k < history.length; k++) {
      if (own === m.after) { at = k; break; }
      if (!history[k].posted) own++;
    }
    while (at < history.length && history[at].posted) at++;
    history.splice(at, 0, { ...m });
  }
}
function markSeen(c) {
  let any = false;
  for (const m of c.history) if (m.posted && !m.seen) { m.seen = true; any = true; }
  serverUnread.delete(c.id);
  if (any) persist(c);
}

const TABS = [["/jobs", "Project"], ["/project", "Project"], ["/metrics", "Metrics"], ["/viewer", "3D viewer"],
              ["/workflows", "Workflows"], ["/compare", "Compare"], ["/settings", "Settings"], ["/assistant", ""]];
// The tab the user is on, and the run it shows when the route names one.
function describeRoute() {
  const path = currentPath();
  const hit = TABS.find(([p]) => path.startsWith(p));
  const m = /^\/jobs\/([^/]+)/.exec(path);
  return { tab: hit ? hit[1] : "Home", jobId: m ? decodeURIComponent(m[1]) : null };
}
// Workflow-card state (preview, creation) keyed by its action object, which a chat's liveActions
// keeps across re-renders: a re-rendered card shows the same state and never creates twice.
const wfCards = new WeakMap();
const stopCards = new WeakMap();   // the same for a stop card: a re-render never stops twice

function ensureSocket(c) {
  if (c.socket) return c.socket;
  // Frames of a stopped turn still on the wire (up to its done) must not land in the next one.
  const live = () => c.streaming && c.draining == null;
  c.socket = assistantChat({
    onStatus: (text) => {
      if (!live()) return;
      c.liveSteps.push(text);
      const v = view(c);
      if (v) v.onStep(text);
    },
    onAction: (action) => {
      if (!live()) return;
      const rec = { action, noAct: c.turnNoAct };
      c.liveActions.push(rec);
      changed();
      const v = view(c);
      if (v) v.onAction(rec);
    },
    onReport: (r) => {
      if (live()) api.assistantRunReport(r.job_id, true, "GET").catch((e) => toastError(e, "Report download failed."));
    },
    onQuestion: (q) => {
      if (!live()) return;
      c.liveQuestion = q;
      changed();
      const v = view(c);
      if (v) v.onQuestion(q);
    },
    onToken: (t) => {
      if (!live()) return;
      c.liveRaw += t;
      const v = view(c);
      if (v) v.onToken();
    },
    // Ignore a done that belongs to an earlier (stopped) turn: after
    // stop-then-ask, the cancelled turn's done can land while the new
    // question is already streaming and must not complete it.
    onDone: (turn) => {
      if (c.draining != null && turn === c.draining) c.draining = null;
      else if (c.streaming && (turn == null || turn === c.turn)) completeTurn(c);
    },
    onError: (err) => {
      if (!live()) return;
      // Shown in the transcript but NEVER pushed into history: a transport
      // error used to become a permanent assistant turn, re-sent to the model
      // as context on every later message in the chat.
      c.liveError = String(err);
      completeTurn(c);
    },
    onClose: () => {
      // The socket dropped (server restart, network). The turn is lost
      // server-side; unlock the composer instead of staying on "Stop" forever.
      c.draining = null;
      if (!c.streaming) return;
      c.liveError = "connection lost — the server went away mid-answer";
      completeTurn(c);
    },
  });
  return c.socket;
}

// `shown` is what the bubble displays when the text is a command's expanded prompt.
// Sent mid-turn, it interrupts that turn (kept, marked stopped) and the server starts this one at once.
function sendMessage(c, text, { shown, noAct, attachments } = {}) {
  stopTurn(c);
  c.history.push({ role: "user", content: text, ...(shown ? { shown } : {}),
                   ...(attachments && attachments.length ? { attachments } : {}) });
  c.turnNoAct = Boolean(noAct);
  c.streaming = true;
  c.turn = (c.turn || 0) + 1;
  c.liveRaw = "";
  c.liveSteps = [];
  c.liveActions = [];
  c.stopped = false;
  c.liveError = null;
  // a message's attached files go as their stored names; the server resolves them in the chat's folder
  const payload = { messages: c.history.map(({ role, content, attachments: a }) => (a ? { role, content, attachments: a } : { role, content })),
                    grounded: ctrl.grounded, turn: c.turn, project_id: c.project || null };
  const here = describeRoute();
  if (here.jobId) payload.route_job_id = here.jobId;   // "stop the run" on a job's page means that job
  if (c.attachedRun) payload.run_job_ids = [c.attachedRun, ...c.extraRuns].map((r) => r.job_id);
  const v = view(c);
  if (v) v.onSend();
  changed();
  // Saved at once, so a chat answering in the background is in the list; a new chat is sent once it has
  // its id, to which the server links what the turn launches or watches.
  const saved = persist(c);
  const send = () => ensureSocket(c).send({ ...payload, chat_id: c.id });
  if (c.id) send(); else saved.then(send);
}

function completeTurn(c) {
  const pushed = Boolean(c.liveRaw);
  if (pushed) placeReply(c.history, { role: "assistant", content: c.liveRaw });   // before what was posted after it
  else if (!c.stopped && c.history.length &&
           c.history[c.history.length - 1].role === "user") c.history.pop();
  c.streaming = false;
  c.liveRaw = "";
  c.liveQuestion = null;
  const v = view(c);
  if ((pushed || c.liveError) && !v) c.unread = true;
  changed();
  // `pushed` tells the view whether the live bubble has an answer to show:
  // rendering "the last assistant message" unconditionally used to duplicate
  // the PREVIOUS answer into the new bubble on an empty turn.
  if (v) v.onDone(pushed);
  persist(c);
}

function stopTurn(c) {
  if (!c.streaming) return;
  c.stopped = true;
  c.draining = c.turn;
  if (c.socket) c.socket.stop();
  c.liveSteps.push("⏹ stopped");
  const v = view(c);
  if (v) v.onStep("⏹ stopped");
  completeTurn(c);
}

function deriveTitle(c) {
  const u = c.history.find((m) => m.role === "user");
  return u ? (u.shown || u.content).slice(0, 60) : "New chat";
}
// Serialised per chat: two overlapping persists used to both see no id and
// both POST a new chat (one duplicate, one empty). Each chat writes its own
// history, whichever chat is on screen.
function persist(c) {
  c.saving = c.saving.then(async () => {
    if (!c.history.length || c.deleted) return;
    if (!c.id) c.id = (await api.createChat(c.project || null, deriveTitle(c))).id;
    await api.updateChat(c.id, { messages: c.history });
    if (ctrl.hooks && ctrl.hooks.onChatsChanged) ctrl.hooks.onChatsChanged();
  }).catch(() => { /* persistence is best-effort */ });
  return c.saving;
}

// ── the route view (rebuilds from the chat on screen; detaches on unmount) ───
// `compact` is the floating window: no chat list, a line saying what the user is looking
// at, and `headerExtra` (the window buttons) in the header, which doubles as drag handle.
export function AssistantView(_params, { compact = false, headerExtra = [] } = {}) {
  let chats = [];              // chat metadata for the sidebar
  let projects = [];           // {id, name} for grouping + the new-chat selector
  let jobsCache = [];          // jobs for the attach-run picker
  let reportBusy = false;      // a PDF report is being generated (view-local UI)
  let dragChatId = null;       // chat being dragged onto a project group (move)

  // live-turn DOM refs (recreated on mount / on send)
  let current = null, currentActivity = null, raf = 0;

  // ── elements ──────────────────────────────────────────────────────────
  const log = h("div", { class: "chat-log" });
  const input = h("textarea", {
    class: "chat-input",
    rows: "1",
    placeholder: "Ask anything, or type / for commands", "aria-label": "Message",
  });
  // Send works during a turn too (it interrupts the turn); Stop ends the turn without sending.
  const sendBtn = h("button", { class: "chat-send", title: "Send", "aria-label": "Send", onclick: () => send() },
    icon("arrowUp", 17));
  const stopBtn = h("button", { class: "chat-send danger", title: "Stop", "aria-label": "Stop",
    onclick: () => stopTurn(active) }, icon("stop", 14));
  function setComposerMode() { stopBtn.style.display = active.streaming ? "" : "none"; }

  const groundBtn = h("button", {
    class: "chip",
    title: "Ground answers in the hax docs + program schema",
    onclick: () => { ctrl.grounded = !ctrl.grounded; groundBtn.classList.toggle("active", ctrl.grounded); },
  }, "docs grounding");
  groundBtn.classList.toggle("active", ctrl.grounded);

  // Autonomy (also `/autonomy [level]` in the composer): may the assistant act on jobs?
  let autonomyLevel = "";
  const autonomySeg = h("div", {
    class: "chat-seg", role: "group", "aria-label": "Autonomy", style: { display: "none" },
    title: "Autonomy: may the assistant launch, stop or relaunch jobs? (also /autonomy in the chat)",
  }, ...[["advisory", "Advisory"], ["ask", compact ? "Ask" : "Ask first"], ["auto", "Auto"]].map(([level, label]) =>
    h("button", { "data-level": level, onclick: () => { if (level !== autonomyLevel) autonomyCommand(level); } }, label)));
  function showAutonomy(level) {
    autonomyLevel = level;
    for (const b of autonomySeg.children) {
      b.classList.toggle("active", b.dataset.level === level);
      b.setAttribute("aria-pressed", String(b.dataset.level === level));
    }
  }
  let workspaceError = null;
  const wsWarn = h("span", { class: "chat-action-warn" });

  const statusText = h("span", { class: "chat-status-text" }, "");
  // Rebuild the docs index in place so edits to hax-em-docs are picked up
  // without restarting the GUI. The index also auto-rebuilds on process start
  // whenever the docs content hash changes; this is the live path.
  const reindexBtn = h("button", {
    class: "chat-reindex btn-icon", title: "Reindex docs (pick up hax-em-docs edits without a restart)",
    onclick: async () => {
      reindexBtn.disabled = true;
      const prev = statusText.textContent;
      statusText.textContent = "reindexing docs…";
      try {
        const r = await api.assistantReindexDocs();
        if (r.ok) {
          statusText.textContent = `docs reindexed · ${r.chunks} doc chunks`;
          api.assistantStatus().then(showStatus).catch(() => {});
        } else {
          statusText.textContent = `reindex failed: ${r.reason || "unknown"}`;
        }
      } catch (e) {
        statusText.textContent = prev;
      } finally {
        reindexBtn.disabled = false;
      }
    },
  }, icon("refresh", 13));
  const settingsLink = h("a", { href: "#/settings", class: "chat-reindex", title: "Assistant settings: provider, models, docs",
    style: { display: "inline-flex", alignItems: "center", justifyContent: "center" } }, icon("gear", 13));
  // the context meter: a ring next to the model's name (what the model sees in this chat); see refreshMeter
  const meterRing = h("span", { class: "chat-meter-ring" });
  const meterPct = h("span", { class: "chat-meter-pct" }, "");
  const meterEl = h("button", { class: "chat-meter", style: { display: "none" }, "aria-label": "Context used",
    onclick: () => openCompact() }, meterRing, meterPct);
  let lastMeter = null, pop = null;
  const statusLine = h("div", { class: "chat-status" }, statusText, compact ? null : meterEl, reindexBtn,
    settingsLink, wsWarn);
  function showStatus(s) {
    statusText.textContent = s.available
      ? `model: ${s.model}  ·  docs: ${s.docs_grounding ? "on" : "off"}  ·  ${s.programs} programs, ${s.doc_chunks} doc chunks`
      : "assistant unavailable";
    statusText.title = statusText.textContent;
    reindexBtn.style.display = s.available ? "" : "none";
    autonomySeg.style.display = s.available && s.autonomy ? "" : "none";
    if (s.autonomy) showAutonomy(s.autonomy);
    seesImages = s.available ? Boolean(s.vision) : null;
    renderFiles();
    workspaceError = (s.available && s.workspace_error) || null;
    wsWarn.textContent = workspaceError ? "⚠ assistant actions off" : "";
    wsWarn.title = workspaceError || "";
  }
  api.assistantStatus().then(showStatus).catch(() => { statusText.textContent = ""; });

  // ── attach a run (explicit): scope to the chat's project when it has one ──
  const attachRow = h("div", { class: "chat-attach" });
  // ── attach files: picked or dropped, uploaded when the message is sent ──
  const fileRow = h("div", { class: "chat-files" });
  let fileError = null, uploading = false, seesImages = null;
  const filePick = h("input", { type: "file", multiple: true, style: { display: "none" },
    onchange: (e) => { addFiles(e.target.files); e.target.value = ""; } });
  function addFiles(list) {
    fileError = null;
    for (const file of list || []) {
      const why = refusal(file, active.files.length);
      if (why) { fileError = why; continue; }
      active.files.push({ file, name: file.name, size: file.size, url: showable(file.name) ? URL.createObjectURL(file) : null });
    }
    renderFiles();
  }
  function renderFiles() {
    const c = active;
    fileRow.replaceChildren();
    const blind = seesImages === false && c.files.some((f) => isImage(f.name));
    if (c.files.length) {
      fileRow.append(h("div", { class: "chat-file-chips" }, ...c.files.map((f) => fileChip(f, {
        url: f.url, warn: seesImages === false && isImage(f.name) ? NOT_SHOWN : null,
        onRemove: uploading ? null : () => { c.files = c.files.filter((x) => x !== f); if (f.url) URL.revokeObjectURL(f.url); renderFiles(); } }))));
      fileRow.append(h("div", { class: "chat-file-note" }, icon("eye", 12),
        h("span", null, uploading ? "Uploading…" : [PRIVACY, c.project ? "" : NO_PROJECT, blind ? NOT_SHOWN : ""].filter(Boolean).join(" "))));
    }
    if (fileError) fileRow.append(h("div", { class: "chat-file-error", role: "alert" }, fileError));
  }
  // Uploads the picked files into the chat (created first if new), then sends the message with their references.
  async function sendFiles(c, text) {
    const files = c.files.slice();
    uploading = true; fileError = null; sendBtn.disabled = true; renderFiles();
    try {
      const made = c.saving.then(async () => {
        if (!c.id) c.id = (await api.createChat(c.project || null, (text || files[0].name).slice(0, 60))).id;
      });
      c.saving = made.catch(() => {});
      await made;
      const refs = [];
      for (const f of files) {
        const r = await api.uploadChatAttachment(c.id, f.file);
        rememberThumb(c.id, r.id, f.url);
        refs.push({ id: r.id, name: r.name, size: r.size, kind: r.kind });
      }
      c.files = c.files.filter((f) => !files.includes(f));
      sendMessage(c, text, { attachments: refs });
    } catch (e) {
      fileError = `Not sent: ${errText(e)}`;
      if (!input.value) { input.value = text; autosize(); }
    } finally {
      uploading = false; sendBtn.disabled = false;
      if (c === active) renderFiles();
    }
  }
  async function loadJobs() {
    try { jobsCache = await api.jobs(); } catch { jobsCache = []; }
  }
  // ── run picker (modal): every run grouped by project, with filters + labels,
  //    so a run is easy to find by project / program / name / folder. ──────────
  let runPicker = null;
  function closeRunPicker() {
    if (!runPicker) return;
    runPicker.remove();
    document.removeEventListener("keydown", onRunPickerKey);
    runPicker = null;
  }
  function onRunPickerKey(e) { if (e.key === "Escape") closeRunPicker(); }
  function attachRunRow(j) {
    return h("button", { class: "run-row", onclick: () => { closeRunPicker(); attachJob(j.id); } },
      h("span", { class: "run-prog mono" }, j.name || j.program),
      j.name ? h("span", { class: "run-sub mono" }, j.program) : null,
      h("span", { class: "run-folder mono" }, folderName(j.workdir)),
      (j.status && j.status !== "succeeded") ? h("span", { class: "run-status" }, j.status) : null,
      (j.labels && j.labels.length) ? jobLabelChips(j) : null,
      jobTimeEl(j, "run-time"),
      h("span", { class: "run-open" }, icon("paperclip", 14), "Attach"));
  }
  function openRunPicker() {
    const browser = runBrowser({
      renderRow: attachRunRow,
      emptyText: "No runs yet. Launch a program, then attach its run here.",
    });
    const modal = h("div", { class: "modal run-picker", onclick: (e) => e.stopPropagation() },
      h("div", { class: "modal-head" }, h("span", null, "Attach a run"),
        h("button", { class: "btn-icon", style: { border: "none" }, onclick: closeRunPicker }, icon("x", 18))),
      h("div", { class: "run-picker-list" }, browser.el));
    runPicker = h("div", { class: "overlay", onclick: closeRunPicker }, modal);
    document.body.appendChild(runPicker);
    document.addEventListener("keydown", onRunPickerKey);
    browser.setStatus(h("p", { class: "muted", style: { padding: "12px" } }, "Loading runs…"));
    // Refresh on open so a just-finished run shows; the cache is the fallback.
    loadJobs().then(() => { if (runPicker) browser.setJobs(jobsCache); });
  }
  function renderAttachRow() {
    attachRow.replaceChildren();
    renderFiles();
    renderContext();
    if (active.attachedRun) {
      const ar = active.attachedRun;
      const tags = ["metrics", "latents", "volumes"].filter((k) => ar["has_" + k])
        .map((k) => (k === "latents" && ar.latents_from) ? `latents ← ${ar.latents_from}` : k);
      const hasArtifacts = ["metrics", "latents", "volumes"].some((k) => ar["has_" + k]);
      const reportBtn = reportBusy
        ? h("span", { class: "chat-attach-busy" }, "Generating PDF…")
        : h("button", {
            class: "chat-item-btn", title: "Generate a PDF report of this run",
            disabled: hasArtifacts ? undefined : "true",
            onclick: downloadReport,
          }, icon("fileText", 14));
      const chip = h("div", { class: "chat-attach-chip" },
        icon("paperclip", 14),
        h("span", { class: "chat-attach-name" }, ar.label),
        h("span", { class: "chat-attach-tags" },
          tags.length ? tags.join(" · ") : "no readable artifacts"),
        reportBtn,
        h("button", { class: "chat-item-btn", title: "Detach run", onclick: detachRun }, icon("x", 14)));
      attachRow.appendChild(chip);
      // More attached runs: the assistant gets a summary of each, and analyses the ones the question needs.
      active.extraRuns.forEach((er, i) => {
        attachRow.appendChild(h("div", { class: "chat-attach-chip extra", title: "Also attached: the assistant sees its summary and the flags that differ from the first run, and analyses it when the question needs it" },
          icon("grid", 13),
          h("span", { class: "chat-attach-name" }, er.label),
          h("button", { class: "chat-item-btn", title: "Detach", onclick: () => { active.extraRuns.splice(i, 1); renderAttachRow(); } }, icon("x", 13))));
      });
      if (1 + active.extraRuns.length < MAX_ATTACHED) {
        attachRow.appendChild(h("button", { class: "chat-attach-btn",
          title: `Attach another run (up to ${MAX_ATTACHED}): the assistant gets a summary of each and analyses those the question is about`,
          onclick: openRunPicker }, icon("plus", 13), "Attach another…"));
      }
    }
  }
  // Floating window only: the tab behind it, and the run it shows when the route names one.
  const contextRow = h("div", { class: "chat-context" });
  let askedJobs = null;
  function renderContext() {
    if (!compact) return;
    const here = describeRoute();
    const job = here.jobId && jobsCache.find((j) => j.id === here.jobId);
    if (here.jobId && !job && askedJobs !== here.jobId) { askedJobs = here.jobId; loadJobs().then(renderContext); }
    const attached = [active.attachedRun, ...active.extraRuns].some((r) => r && r.job_id === here.jobId);
    clear(contextRow);
    append(contextRow, [icon("eye", 13),
      h("span", null, "Looking at ", h("strong", null, here.tab + (job ? ` · ${job.name || job.program}` : ""))),
      here.jobId && !attached ? h("button", { class: "chat-link", onclick: () => attachJob(here.jobId) }, "Attach this run") : null,
      meterEl]);
  }
  async function attachJob(id) {
    if (!id) { active.attachedRun = null; active.extraRuns = []; renderAttachRow(); return; }
    let preview;
    try { preview = await api.assistantRunPreview(id); }
    catch { preview = { job_id: id, label: "run", has_metrics: false, has_latents: false, has_volumes: false }; }
    if (active.attachedRun && active.attachedRun.job_id !== id) {
      // A further pick is attached next to the first rather than replacing it.
      if (!active.extraRuns.some((r) => r.job_id === id) && 1 + active.extraRuns.length < MAX_ATTACHED) active.extraRuns.push(preview);
    } else {
      active.attachedRun = preview;
    }
    renderAttachRow();
  }
  // Detaching the primary promotes the first comparison run (its artifacts load next turn).
  function detachRun() { active.attachedRun = active.extraRuns.shift() || null; renderAttachRow(); }
  async function downloadReport() {
    if (!active.attachedRun || reportBusy) return;
    reportBusy = true; renderAttachRow();
    try {
      await api.assistantRunReport(active.attachedRun.job_id, true);
    } catch (e) {
      toastError(e, "Report generation failed.");
    } finally {
      reportBusy = false; renderAttachRow();
    }
  }

  const chatList = h("div", { class: "chat-list" });
  const titleEl = h("span", null, "New chat");
  const projectSelect = h("select", {
    class: "chat-project-select",
    onchange: (e) => {
      ctrl.newChatProject = e.target.value;
      // an unsaved chat follows the picker's project scope immediately
      if (!active.id) { active.project = ctrl.newChatProject; renderAttachRow(); }
    },
  });

  // ── conversation rendering ────────────────────────────────────────────
  function bubble(role, text, shown, files) {
    const body = h("div", { class: "chat-body" });
    const cmd = shown && /^(\/\S+)\s*([\s\S]*)$/.exec(shown);
    if (cmd) { body.title = text; body.append(h("code", { class: "chat-cmd" }, cmd[1]), cmd[2] ? " " + cmd[2] : ""); }
    else if (role === "user") body.textContent = text;
    else body.replaceChildren(renderMarkdown(text));
    const chips = files && files.length
      ? h("div", { class: "chat-msg-files" }, ...files.map((r) => fileChip(r, { chatId: active.id }))) : null;
    if (chips && !text) body.style.display = "none";
    log.appendChild(h("div", { class: `chat-msg ${role}` }, body, chips));
    return body;
  }
  // Rebuild the whole log from the chat on screen: history, the in-flight turn (if
  // streaming), and any proposed-action cards. Called on mount and on chat switch.
  function renderConversation(keep) {
    log.replaceChildren();
    current = currentActivity = questionCard = null;
    if (!active.history.length && !active.streaming) { bubble("assistant", GREETING); }
    else active.history.forEach((m, i) => {
      const first = log.childElementCount;
      if (m.moved) return;                  // a working block's old place: it moved under its card
      if (isCardStub(m)) {                  // the task's live card is further down
        log.appendChild(h("div", { class: "chat-msg assistant" }, h("div", { class: "chat-card-stub" }, m.content)));
      } else if (m.script) scriptCard(m);   // the card says it all, from the task's current state
      else if (isWorkBlock(m)) workBlock(m);
      else if (m.posted === "compact" && m.compact) compactMarker(m);
      else {
        bubble(m.role, m.content, m.shown, m.attachments);
        if (m.watch) findingCard(m);
        if (m.next && !m.next.used) nextStepCard(m);
      }
      for (let k = first; k < log.childElementCount; k++) log.children[k].dataset.key = `${m.id || i}:${k - first}`;
    });
    if (active.liveError && !active.streaming) {   // a turn that failed while the chat was not on screen
      log.appendChild(h("div", { class: "chat-msg assistant" }, h("div", { class: "chat-error muted" }, `⚠ ${active.liveError}`)));
      active.liveError = null;
    }
    if (active.streaming) {
      startLiveTurn();
      for (const s of active.liveSteps) appendStep(s);
      if (active.liveRaw) current.replaceChildren(renderMarkdown(active.liveRaw));
    }
    for (const rec of active.liveActions) renderActionCard(rec.action, rec);
    if (active.streaming && active.liveQuestion) renderQuestionCard(active.liveQuestion);
    if (keep) restorePlace(keep); else log.scrollTop = log.scrollHeight;
    setComposerMode();
  }
  // What the user looks at, kept across a change the server made (chatScroll.js decides where to scroll).
  function place() {
    const top = log.getBoundingClientRect().top;
    const anchor = [...log.children].find((el) => el.getBoundingClientRect().bottom > top + 1);
    return { scrollTop: log.scrollTop, atEnd: atEnd(log), key: anchor && anchor.dataset.key, el: anchor,
             anchorRel: anchor ? anchor.getBoundingClientRect().top - top : null };
  }
  function restorePlace(was, sent = false) {
    log.scrollTop = was.scrollTop;
    const el = was.el && was.el.isConnected ? was.el                    // the same element, or its re-render
      : was.key ? [...log.children].find((x) => x.dataset.key === was.key) : null;
    log.scrollTop = keptScroll(was, { scrollHeight: log.scrollHeight, clientHeight: log.clientHeight,
      anchorRel: el ? el.getBoundingClientRect().top - log.getBoundingClientRect().top : null }, sent);
  }
  // Every change to the log: the view follows it only when the user was at the end (or sent it), else stays put.
  function follow(change, sent = false) {
    const was = place();
    change();
    restorePlace(was, sent);
  }

  function autosize() {
    input.style.height = "auto";
    input.style.height = Math.min(input.scrollHeight, 200) + "px";
  }
  // "/" menu: Enter runs the command, Tab (or a command that takes a value) fills it in.
  const editCommands = (select) => openCommandEditor({
    select, lastMessage: (active.history.filter((m) => m.role === "user" && !m.shown).pop() || {}).content || "",
    onTry: (draft) => runCustom(draft, ""),
  });
  const menu = slashMenu({
    autonomy: () => autonomyLevel,
    onNew: () => { menu.close(); editCommands(); },
    onManage: () => { menu.close(); editCommands((customCommands()[0] || {}).name); },
    onPick: (item, fill) => {
      menu.close();
      input.value = "/" + item.name + (fill || item.arg ? " " : "");
      if (fill || item.arg) input.focus(); else send();
    },
  });
  input.addEventListener("input", () => { autosize(); menu.update(input.value); });
  input.addEventListener("blur", () => menu.close());
  input.addEventListener("keydown", (e) => {
    if (menu.key(e)) return;
    if (e.key === "Enter" && !e.shiftKey) { e.preventDefault(); send(); }
  });

  // ── live turn DOM ─────────────────────────────────────────────────────
  function startLiveTurn() {
    const activity = h("details", { class: "chat-activity" },
      h("summary", { class: "chat-step live" }, h("span", { class: "chat-step-dot" }), h("span", null, "Thinking…")),
      h("div", { class: "chat-steps" }));
    const body = h("div", { class: "chat-body streaming" });
    log.appendChild(h("div", { class: "chat-msg assistant" }, activity, body));
    current = body;
    currentActivity = activity;
  }
  function appendStep(text) {
    if (!currentActivity) return;
    currentActivity.firstElementChild.lastElementChild.textContent = text;
    currentActivity.lastElementChild.appendChild(h("div", { class: "chat-step" },
      h("span", { class: "chat-step-dot" }), h("span", null, text)));
  }
  // Re-parsing the whole accumulated answer on every animation frame was
  // O(n²) across a long reply and visibly janked. Throttle to one full render
  // per RENDER_MS; finishRender always does a final exact pass.
  const RENDER_MS = 150;
  let lastRender = 0;
  function scheduleRender() {
    if (raf || !current) return;
    raf = requestAnimationFrame(() => {
      raf = 0;
      const now = performance.now();
      if (now - lastRender < RENDER_MS) { scheduleLate(); return; }
      lastRender = now;
      if (current) follow(() => current.replaceChildren(renderMarkdown(active.liveRaw)));
    });
  }
  let lateTimer = 0;
  function scheduleLate() {
    // Tokens stopped arriving before the throttle window closed: make sure the
    // tail still gets painted.
    if (lateTimer) return;
    lateTimer = setTimeout(() => { lateTimer = 0; scheduleRender(); }, RENDER_MS);
  }
  function finishRender(pushed) {
    if (raf) { cancelAnimationFrame(raf); raf = 0; }
    if (lateTimer) { clearTimeout(lateTimer); lateTimer = 0; }
    const last = active.history[active.history.length - 1], was = place();
    if (pushed && last && last.posted) {     // the reply went before what the server posted during the turn
      dismissQuestion();
      renderConversation(was);
      return;
    }
    if (current) {
      // Only show an answer this turn actually produced. Reading "the last
      // assistant message" unconditionally re-rendered the PREVIOUS answer
      // into the new bubble whenever a turn ended empty.
      const content = pushed && active.history.length &&
        active.history[active.history.length - 1].role === "assistant"
        ? active.history[active.history.length - 1].content : "";
      current.replaceChildren(renderMarkdown(content));
      if (active.liveError) {
        current.appendChild(h("div", { class: "chat-error muted" }, `⚠ ${active.liveError}`));
        active.liveError = null;
      }
      current.classList.remove("streaming");
    }
    if (currentActivity) {
      const summary = currentActivity.firstElementChild, n = currentActivity.lastElementChild.childElementCount;
      summary.classList.remove("live");
      if (n > 1) summary.lastElementChild.textContent = `${n} steps`;
      else if (!n) currentActivity.remove();
      currentActivity = null;
    }
    dismissQuestion();   // the turn ended (or was stopped): nothing waits on it any more
    restorePlace(was);
    setComposerMode();
  }

  // ── cards ─────────────────────────────────────────────────────────────
  // The badge says what the card wants from you: "proposal" (nothing runs from here),
  // "ask" (waits for your OK), "done" (already acted), "blocked", "muted" (dismissed).
  const badge = (kind, text) => h("span", { class: `chat-badge ${kind}` }, text);
  const cardHead = (iconName, kind, text, ...title) => h("div", { class: "chat-action-head" },
    icon(iconName, 15), h("span", { class: "chat-action-title" }, ...title), badge(kind, text));

  // ── a question the assistant is waiting on (ask-and-wait) ─────────────
  // The answer goes back as an {answer:{id, value}} frame, which does not stop
  // the turn; Skip sends {id, cancel:true}; Stop in the composer ends the turn.
  let questionCard = null, answerPending = null;   // the composer answers a pending question too
  function dismissQuestion() {
    if (questionCard) { questionCard.remove(); questionCard = null; }
    answerPending = null;
  }
  function renderQuestionCard(q) {
    dismissQuestion();
    const chat = active;
    const controls = h("div", { class: "chat-action-actions" });
    const reply = (payload, shown) => {
      chat.liveQuestion = null;
      changed();
      ensureSocket(chat).answer({ id: q.id, ...payload });
      controls.replaceChildren(h("span", { class: "muted chat-action-note" }, shown));
      answerPending = null;
    };
    answerPending = (text) => reply({ value: text }, `Answered: ${text}`);
    const choices = q.kind === "confirm" ? ["yes", "no"] : (q.kind === "choice" ? (q.choices || []) : []);
    if (choices.length) {
      for (const c of choices) {
        controls.appendChild(h("button", {
          class: "btn small" + (c === q.default ? "" : " secondary"),
          onclick: () => reply({ value: c }, `Answered: ${c}`),
        }, c));
      }
    } else {
      const field = h("input", {
        class: "chat-action-gpu", style: { minWidth: "260px" }, value: q.default ?? "",
        placeholder: q.kind === "path" ? "a path on the server" : "your answer",
      });
      const submit = () => reply({ value: field.value }, `Answered: ${field.value || q.default || ""}`);
      field.addEventListener("keydown", (e) => { if (e.key === "Enter") { e.preventDefault(); submit(); } });
      controls.appendChild(field);
      controls.appendChild(h("button", { class: "btn small", onclick: submit }, "Answer"));
      setTimeout(() => field.focus({ preventScroll: true }), 0);
    }
    controls.appendChild(h("button", { class: "btn small ghost",
      onclick: () => reply({ cancel: true }, "Skipped.") }, "Skip"));
    const card = h("div", { class: "chat-action" },
      cardHead("chat", "ask", "Needs your answer", "The assistant asks"),
      h("div", { class: "chat-action-body" },
        h("div", { style: { whiteSpace: "pre-wrap" } }, q.text),
        q.error ? h("div", { class: "chat-action-warn" }, q.error) : null,
        controls));
    questionCard = h("div", { class: "chat-msg assistant" }, card);
    log.appendChild(questionCard);
  }

  // ── a run-monitor finding, or the assistant's review of it, posted by the server ──
  // One decision, wherever Apply is clicked (here or in the notification): the server checks it again.
  function findingCard(m) {
    const w = m.watch, chat = active;
    const act = (label, primary, call) => h("button", { class: "btn small" + (primary ? "" : " secondary"),
      onclick: async (e) => {
        e.currentTarget.disabled = true;
        try { await call(); } catch (err) { toastError(err, "Could not apply it."); }
        refreshPosted(chat.id);
      } }, label);
    const same = w.rule && w.proposed && w.proposed.restart === w.rule.restart
      && JSON.stringify(w.proposed.changes) === JSON.stringify(w.rule.changes);
    const buttons = w.resolved ? [] : [
      m.posted === "review" && w.proposed
        ? act(same ? "Apply" : "Apply the assistant's change", true, () => api.assistantApplyReview(w.job_id, w.kind)) : null,
      (m.posted === "watch" && w.needs_confirmation) || (m.posted === "review" && w.proposed && w.rule && !same)
        ? act(m.posted === "review" ? "Apply the rule's change" : "Apply", m.posted === "watch",
              () => api.assistantWatchApply(w.job_id, w.kind)) : null].filter(Boolean);
    if (!w.resolved && !buttons.length) return;
    log.appendChild(h("div", { class: "chat-msg assistant" }, h("div", { class: "chat-action-actions" },
      w.resolved ? h("div", { class: "chat-action-done" }, icon("check", 14), ` Decided: ${w.resolved.message || "applied"}`)
                 : buttons)));
  }

  // ── the next step of a run the assistant launched: Continue sends its note as the user's message ──
  function nextStepCard(m) {
    const chat = active;
    log.appendChild(h("div", { class: "chat-msg assistant" }, h("div", { class: "chat-action-actions" },
      h("button", { class: "btn small", onclick: async (e) => {
        e.currentTarget.disabled = true;
        try { await api.assistantContinueUsed(chat.id, m.id); } catch (err) { toastError(err, "Could not continue."); return; }
        m.next.used = true;
        sendMessage(chat, m.next.prompt, { shown: m.next.shown });
      } }, icon("play", 14), " Continue"))));
  }

  // ── a custom script the model proposed: the user approves, saves, rejects or stops it ──
  // The card is the server's task (re-read on every render, so it survives chat switches and reloads).
  function scriptCard(m) {
    const chat = active, slot = h("div", { class: "chat-action-body" }, h("span", { class: "muted" }, "Loading…"));
    const el = h("div", { class: "chat-msg assistant" }, h("div", { class: "chat-action" },
      cardHead("terminal", "proposal", "Custom script", "A script from the assistant"), slot));
    log.appendChild(el);
    let picked = null;                      // the GPU answer, only ever the user's click
    const fill = (task) => {
      const was = place();                  // filled after the render: the view stays where it was
      taskCache.set(task.id, task);
      if (!isLiveCard(task, m)) {           // not the task's live card: a line pointing to it, no buttons
        el.replaceChildren(h("div", { class: "chat-card-stub" }, stubText(task)));
        restorePlace(was);
        return;
      }
      const c = cardState(task);
      if (!c) { slot.replaceChildren(h("span", { class: "muted" }, "Nothing to show.")); return; }
      const g = gpuChoice(task, picked);
      const row = (label, ...v) => h("div", { class: "chat-action-row" }, h("span", { class: "muted" }, label), ...v);
      const decide = (choice) => h("button", { class: "btn small" + (choice === "approve_run" ? "" : " secondary"),
        disabled: choice === "approve_run" && g && !g.canApprove ? true : null,
        title: choice === "approve_run" && g && !g.canApprove ? "Choose a GPU, or no GPU, first" : null,
        onclick: async (e) => {
          e.currentTarget.disabled = true;
          try { fill(await api.scriptDecide(task.id, choice, choice === "approve_run" && g ? g.chosen : null, c.revision)); }
          catch (err) { toastError(err, "Not done."); }       // an out-of-date card: the current one is at the end
          refreshPosted(chat.id);
        } }, c.labels[choice] || CHOICES[choice]);
      const gpuRows = c.gpu ? [row("GPU", h("div", null, `It asks for one: ${c.gpu.reason}`,
          c.gpu.ranOn ? h("div", null, `Runs on ${c.gpu.ranOn}.`) : null,
          h("div", { class: "muted" }, "A GPU's memory cannot be limited: the script can use all of it."))),
        g ? h("div", { class: "chat-wf-choices" }, g.noneDetected ? h("div", { class: "muted" }, "No GPU was detected here: it can only run on the CPU.") : null,
          ...g.options.map((o) => h("label", { class: "row", style: { gap: "6px" } },
            h("input", { type: "radio", name: `gpu-${task.id}`, checked: g.chosen === o.value || null,
              onchange: () => { picked = o.value; fill(task); } }), h("span", null, o.label)))) : null] : [];
      clear(slot);
      append(slot, [
        h("div", null, h("strong", null, `${c.title}`), h("span", { class: "muted" }, ` · ${c.kind} · revision ${c.revision} · ${c.label}`)),
        h("div", { class: "chat-wf-why" }, c.method),
        c.plan ? row("Plan", h("pre", { class: "chat-code", style: { whiteSpace: "pre-wrap" } }, c.plan)) : null,
        c.planNote ? h("div", { class: "chat-wf-why" }, c.planNote) : null,
        row("Inputs", ...c.inputs.map((i) => h("div", null, h("code", { class: "md-code" }, i.name), ` ${i.kind}: ${i.value}`))),
        c.params.length ? row("Params", c.params.map((p) => `${p.name}=${p.value}`).join(", ")) : null,
        row("Outputs", ...c.outputs.map((o) => h("div", null, h("code", { class: "md-code" }, o.name), ` ${o.kind} → ${o.path}`))),
        c.expected.length ? row("Expected results", ...c.expected.map((e) => h("div", null,
          h("code", { class: "md-code" }, e.name), ` ${e.text}`))) : null,
        c.judgedBy.length ? row("How the result will be judged", h("ol", { class: "chat-points" },
          ...c.judgedBy.map((x) => h("li", null, x)))) : null,
        row("May read", ...c.reads.map((r) => h("div", null, h("code", { class: "md-code" }, r)))),
        row("Writes only", c.writes),
        row("Network", c.network ? `yes — ${c.networkReason}` : "no"),
        ...gpuRows,
        row("Limits", `${c.limits.timeout_s} s, ${c.limits.memory_mb} MB memory, ${c.limits.max_output_mb} MB output`
          + (c.limits.max_files ? `, ${c.limits.max_files} files` : "") + (c.expectedText ? `; ${c.expectedText}` : "")),
        ...c.missing.map((x) => h("div", { class: "chat-action-warn" }, `⚠ Not protected here: ${x}`)),
        ...c.notes.map((x) => h("div", { class: "chat-action-warn" }, x)),
        c.message ? h("div", { class: "chat-wf-why" }, c.message) : null,
        c.changes.length ? row("What changes", ...c.changes.map((x) => h("div", { class: "chat-action-warn" }, x))) : null,
        c.job ? row("Job", c.job) : null,
        c.budget ? row("Budget", c.budget) : null,
        c.result ? row("Result", h("div", null, c.result.how ? h("div", { class: "chat-wf-why" }, c.result.how) : null,
          ...c.result.lines.map((x) => h("div", null, x)),
          ...c.result.checks.map((x) => h("div", { class: `chat-check ${x.verdict || "open"}` }, x.text,
            x.evidence ? h("div", { class: "muted" }, x.evidence) : null)),
          ...c.result.flags.map((x) => h("div", { class: "chat-action-warn" }, `⚠ ${x}`)),
          ...c.result.notes.map((x) => h("div", { class: "chat-action-warn" }, x)))) : null,
        c.attempts.length ? row("Attempts", h("div", { class: "chat-attempts" }, ...c.attempts.map((a) => h("details", { open: a.n === c.attempts.length || null },
          h("summary", { class: a.outcome === "failed" ? "chat-action-warn" : null }, a.text),
          a.note ? h("div", { class: "chat-wf-why" }, a.note) : null,
          a.why ? h("div", { class: "muted" }, a.why) : null,
          a.error ? h("pre", { class: "chat-code" }, a.error) : null,
          a.diff ? h("details", null, h("summary", { class: "muted" }, "Changes from the version before"),
            h("pre", { class: "chat-code" }, a.diff)) : null)))) : null,
        c.runs.length ? row("Runs", ...c.runs.map((r) => r.log
          ? h("details", null, h("summary", null, r.text), h("pre", { class: "chat-code" }, r.log)) : h("div", null, r.text))) : null,
        c.coveredLeft ? h("div", { class: "muted" }, `A revision after a failed run can run without asking you, ${c.coveredLeft} more time(s), while it keeps these inputs, outputs, needs and network.`) : null,
        ...c.versions.filter((v) => !(v.plan && c.plan)).map((v) => h("details", { open: v.open || null },
          h("summary", { class: "muted" }, `${v.plan ? "Plan" : "Code"}, revision ${v.n}`
            + (v.version ? ` (stored as version ${v.version})` : "") + ` — ${v.state}`),
          h("pre", { class: "chat-code" }, v.code))),
        h("div", { class: "chat-action-actions" }, ...c.buttons.map(decide),
          c.canStopAttempt ? decide("stop_attempt") : null, c.canStop ? decide("stop") : null,
          c.canTidy ? h("button", { class: "btn small secondary", title: "Remove the run folders of the failed attempts "
            + "(their error logs stay on this card); the stored versions of the script are kept",
            onclick: async (e) => {
              e.currentTarget.disabled = true;
              try { fill(await api.scriptTidy(task.id)); } catch (err) { toastError(err, "Not done."); }
              refreshPosted(chat.id);
            } }, "Clean up failed attempts") : null,
          h("span", { class: "muted chat-action-note" }, "custom · unverified method"))]);
      restorePlace(was);                    // at the end, it stays there: its buttons in view
    };
    if (taskCache.has(m.script.task_id)) fill(taskCache.get(m.script.task_id));
    api.scriptTask(m.script.task_id).then(fill)
      .catch((e) => slot.replaceChildren(h("span", { class: "chat-action-warn" }, "Could not load it: " + errText(e))));
  }

  // ── where the conversation the model sees was compacted: a thin line, its summary inside ──
  function compactMarker(m) {
    log.appendChild(h("div", { class: "chat-msg assistant" }, h("details", { class: "chat-compact-marker" },
      h("summary", null, m.content), h("div", { class: "chat-compact-summary" }, renderMarkdown(m.compact.summary || "")))));
  }

  // ── the context meter: what the model sees in this chat; a click offers to compact it ──
  async function refreshMeter() {
    const id = active.id;
    if (!id) { meterEl.style.display = "none"; closeCompact(); return; }
    let m;
    try { m = await api.chatContext(id); } catch { meterEl.style.display = "none"; return; }
    if (active.id !== id) return;
    lastMeter = m;
    const st = meterState(m);
    meterEl.style.display = st.show ? "" : "none";
    meterRing.innerHTML = ringSvg(st);
    meterPct.textContent = st.short || "";
    meterEl.className = `chat-meter ${st.level}${st.estimated ? " est" : ""}${st.pct == null ? " unknown" : ""}`;
    meterEl.title = st.title;
    if (pop) pop.update(m, st);
  }
  function closeCompact() { if (pop) { pop.close(); pop = null; } }
  // The popover lives in a layer of its own on the page (no chat layout clips it), placed under the ring and kept
  // in the window; it closes on a click outside (a window drag too), Escape, a chat switch; it follows the compaction.
  function openCompact() {
    if (pop) { closeCompact(); return; }
    const id = active.id, m0 = lastMeter || {};
    const prev = { compactedAt: (m0.compacted || {}).at || null, failedAt: m0.failed_at || null };
    let asked = false, timer = 0;
    const head = h("div", { class: "chat-meter-pop-head" }, meterState(m0).label);
    const note = h("div", { class: "field-help" }, "");
    const go = h("button", { class: "btn small", onclick: async () => {
      go.disabled = true;
      asked = true;
      try {
        const r = await api.compactChat(id);
        note.textContent = r.queued ? "Queued: it runs when the current turn ends." : "Compacting…";
        if (pop && lastMeter && popoverState(prev, lastMeter).done) pop.update(lastMeter, meterState(lastMeter));
      } catch (e) { asked = false; note.textContent = errText(e); go.disabled = false; }
    } }, "Compact");
    const el = h("div", { class: "chat-meter-pop", role: "dialog" }, head,
      h("div", null, "Compact the conversation the model sees? Your chat on screen stays complete."),
      h("div", { class: "row", style: { gap: "8px", marginTop: "8px" } }, go,
        h("button", { class: "btn small secondary", onclick: closeCompact }, "Cancel")), note);
    document.body.appendChild(el);
    const place = () => {                   // under the ring, inside the window
      const r = meterEl.getBoundingClientRect();
      let top = r.bottom + 6;
      if (top + el.offsetHeight > window.innerHeight - 8) top = Math.max(8, r.top - el.offsetHeight - 6);
      el.style.top = `${top}px`;
      el.style.left = `${Math.min(Math.max(8, r.right - el.offsetWidth), window.innerWidth - el.offsetWidth - 8)}px`;
    };
    place();
    const outside = (e) => { if (!el.contains(e.target) && !meterEl.contains(e.target)) closeCompact(); };
    const key = (e) => { if (e.key === "Escape") closeCompact(); };
    document.addEventListener("mousedown", outside, true);
    document.addEventListener("keydown", key, true);
    window.addEventListener("resize", place);
    pop = {
      update(m, st) {
        head.textContent = st.label;
        if (!asked) return;
        const ps = popoverState(prev, m);
        note.textContent = ps.text;
        if (ps.done && !timer) timer = setTimeout(closeCompact, ps.closeMs);
      },
      close() {
        clearTimeout(timer);
        el.remove();
        document.removeEventListener("mousedown", outside, true);
        document.removeEventListener("keydown", key, true);
        window.removeEventListener("resize", place);
      },
    };
  }
  async function compactCommand() {
    if (!active.id) { notice("compact: nothing has been sent in this chat yet"); return; }
    try {
      const r = await api.compactChat(active.id);
      notice(r.queued ? "compact: queued until the running turn ends" : "compact: compacting the conversation the model sees…");
    } catch (e) { notice("compact: " + errText(e)); }
  }

  // ── a script task's working block: one line while it works, its steps when opened (the thinking disclosure) ──
  function workBlock(m) {
    const w = workState(m), chat = active;
    const control = (on, choice, label, title) => on ? h("button", { class: "btn small ghost chat-work-stop", title,
      onclick: async (e) => {
        e.preventDefault();                 // a click in the summary would toggle the block
        e.currentTarget.disabled = true;
        try { await api.scriptDecide(w.taskId, choice); } catch (err) { toastError(err, "Not done."); }
        refreshPosted(chat.id);
      } }, label) : null;
    const stop = [control(w.canStopSnippet, "stop_snippet", "Stop snippet", "Stop the snippet that runs now"),
                  control(w.canStopAttempt, "stop_attempt", "Stop this attempt", "Stop the running attempt only: the "
                    + "job waits for the next version"),
                  control(w.canStop, "stop", "Stop", "Stop the task's job")];
    const step = (text, warn) => h("div", { class: "chat-step" + (warn ? " warn" : "") },
      h("span", { class: "chat-step-dot" }), h("span", null, text));
    const key = w.key || m.id;              // the block keeps its state when it moves under its card
    const detailed = (s) => h("details", { class: "chat-step-detail", open: openSteps.has(`${key}|${s.text}`) || null,
      ontoggle: (e) => { if (e.currentTarget.open) openSteps.add(`${key}|${s.text}`); else openSteps.delete(`${key}|${s.text}`); } },
      h("summary", { class: "chat-step" + (s.warn ? " warn" : "") }, h("span", { class: "chat-step-dot" }),
        h("span", null, s.text)),
      h("pre", { class: "chat-code" }, s.detail.code), s.detail.output ? h("pre", { class: "chat-code" }, s.detail.output) : null);
    const list = h("div", { class: "chat-steps", onscroll: (e) => stepsScroll.set(key,
      { scrollTop: e.currentTarget.scrollTop, atEnd: atEnd(e.currentTarget, 8) }) },
      w.earlier ? step(w.earlier) : null, ...w.steps.map((s) => (s.detail ? detailed(s) : step(s.text, s.warn))));
    const block = h("details", { class: "chat-activity chat-work", open: openBlocks.has(key) || null,
      ontoggle: (e) => { if (e.currentTarget.open) openBlocks.add(key); else openBlocks.delete(key); } },
      h("summary", { class: "chat-step" + (w.live ? " live" : "") }, h("span", { class: "chat-step-dot" }),
        h("span", null, w.line), stop), list);
    log.appendChild(h("div", { class: "chat-msg assistant" }, block));
    list.scrollTop = keptInner(stepsScroll.get(key), list);   // the latest steps, unless the user scrolled up
  }

  // ── client-side commands (never sent to the model) ────────────────────
  function notice(text) {               // the answer to the user's command: shown at the end
    follow(() => log.appendChild(h("div", { class: "chat-msg assistant" },
      h("div", { class: "chat-step" }, h("span", { class: "chat-step-dot" }), h("span", null, text)))), true);
  }
  // `/scripts` shows the scripts settings; `/scripts task|execution` changes only the approval mode.
  async function scriptsCommand(arg) {
    try {
      const want = (arg || "").trim().replace(/^approval\s+/, "");
      if (want && !["task", "execution"].includes(want)) { notice("scripts: /scripts task | execution"); return; }
      const s = want ? await api.putScripts({ approval: want }) : await api.scriptsStatus();
      notice(`scripts: ${s.scripts_enabled ? "on" : "off"}; network ${s.scripts_network ? "on" : "off"}; approval per `
        + `${s.scripts_approval}` + (s.scripts_enabled ? "" : " — switch them on in Settings → Assistant")
        + (want ? "" : "  (change the approval with /scripts task | execution)"));
    } catch (e) { notice(`scripts: ${errText(e)}`); }
  }
  async function autonomyCommand(level) {
    try {
      const a = level ? await api.setAssistantAutonomy(level) : await api.assistantAutonomy();
      showAutonomy(a.level);
      const others = Object.keys(a.levels || {}).filter((l) => l !== a.level);
      notice(`autonomy: ${a.level} — ${a.description}`
        + (level ? "" : `  (change with /autonomy ${others.join(" | ")})`)
        + (a.env_override ? "  [HAX_ASSISTANT_AUTONOMY overrides the saved setting]" : "")
        + (workspaceError && a.level !== "advisory" ? `  ⚠ actions are refused: ${workspaceError}` : ""));
    } catch (e) {
      notice(`autonomy: ${errText(e)}`);
      api.assistantAutonomy().then((a) => showAutonomy(a.level)).catch(() => {});
    }
  }

  // ── proposed-action card (create a draft job from a data path) ────────
  // The project the server placed a proposal in: one the request names, else the chat's.
  const placedIn = (action) => ("project_id" in action ? action.project_id : active.project) || "";
  function renderActionCard(action, rec) {
    if (!action) return;
    if (action.kind === "prepare_motion") { renderPrepareMotionCard(action, rec); return; }
    if (action.kind === "workflow") { renderWorkflowCard(action, rec); return; }
    if (action.kind === "stop_job") { renderStopCard(action, rec); return; }
    if (action.kind !== "create_job") return;
    const card = h("div", { class: "chat-action" });
    const body = h("div", { class: "chat-action-body" }, h("span", { class: "muted" }, "Preparing proposal…"));
    card.appendChild(cardHead("sliders", "proposal", "Proposal", "Create a ", h("strong", null, action.program), " job"));
    card.appendChild(body);
    log.appendChild(h("div", { class: "chat-msg assistant" }, card));

    api.assistantPreviewJob(action.program, action.input_path)
      .then(({ spec, inspect }) => follow(() => fillActionCard(body, action, spec, inspect, rec)))
      .catch((e) => follow(() => body.replaceChildren(h("span", { class: "chat-action-warn" },
        "Could not prepare the proposal: " + (e && (e.detail || e.message) || "error")))));
  }
  function fillActionCard(body, action, spec, inspect, rec) {
    body.replaceChildren();
    const facts = [];
    if (inspect) {
      if (!inspect.exists) facts.push("⚠ path not found");
      else {
        if (inspect.kind) facts.push(inspect.kind);
        if (inspect.columns) facts.push(`${inspect.columns.length} columns`);
        if (inspect.volumes != null) facts.push(`${inspect.volumes} volumes`);
        if (inspect.metadata_files != null) facts.push(`${inspect.metadata_files} metadata`);
        if (inspect.box) facts.push(`box ${inspect.box.join("×")}`);
        if (inspect.has_latents) facts.push("has latents");
        if (inspect.has_ctf) facts.push("has CTF");
      }
    }
    body.appendChild(h("div", { class: "chat-action-row" },
      h("span", { class: "muted" }, "Input"),
      h("code", { class: "md-code" }, action.input_path || "(none)"),
      facts.length ? h("span", { class: "chat-action-facts" }, facts.join(" · ")) : null));
    body.appendChild(h("div", { class: "chat-action-row" },
      h("span", { class: "muted" }, "Maps to"),
      h("code", { class: "md-code" }, "--" + (spec.input_arg || "?"))));
    if (spec.recipe) {
      body.appendChild(h("div", { class: "chat-action-row" }, h("span", { class: "muted" }, "Settings"),
        h("span", null, `from ${spec.recipe}`)));
    }
    if (spec.missing_required && spec.missing_required.length) {
      body.appendChild(h("div", { class: "chat-action-row" },
        h("span", { class: "muted" }, "You'll set"),
        h("span", { class: "chat-action-missing" },
          spec.missing_required.map((m) => "--" + m).join(", "))));
    }
    const pid = placedIn(action);
    const projName = projectName(pid);
    body.appendChild(h("div", { class: "chat-action-row" },
      h("span", { class: "muted" }, "Project"),
      h("span", null, pid ? projName : "none — pick one in the form")));
    const open = h("button", { class: "btn chat-action-open" }, icon("arrowRight", 15), "Open in job builder");
    open.addEventListener("click", () => {
      store.prefillProgram({
        program: action.program, values: spec.args || {},
        projectId: pid || null, projectName: projName,
      });
      body.appendChild(h("div", { class: "chat-action-done muted" },
        "Opened in the job builder (right panel). Complete any required fields and launch it there."));
      open.disabled = true;
      resolved(rec);
    });
    body.appendChild(h("div", { class: "chat-action-actions" }, open,
      h("span", { class: "muted chat-action-note" }, "Draft only — nothing runs until you launch it.")));
  }

  // ── proposed workflow: re-planned on the server, run by the workflow engine ──
  // What the card may do follows the autonomy decision in the preview: propose -> draft
  // only; confirm -> draft or "Create and run"; proceed -> created and started at once.
  const WF_MARK = { pass: "✓", warn: "⚠", fail: "✗" };
  const argText = (v) => (v === true ? "on" : v === false ? "off" : String(v));
  function wfErrText(e) {
    const d = e && e.detail;
    if (d && typeof d === "object" && d.error) {
      return [d.error, ...(d.failed_checks || []).map((c) => `${c.name}: ${c.message}`), ...(d.errors || [])].join(" · ");
    }
    return errText(e);
  }
  function openInBuilder(id) { rememberWorkflowToOpen(id, { first: true }); navigate("/workflows"); }

  function renderWorkflowCard(action, rec) {
    let st = wfCards.get(action);
    if (!st) {
      st = { request: (action.form && action.form.raw) || "", projectId: placedIn(action) || null, chatId: active.id,
             created: null, creating: null, error: null, autoTried: false, dismissed: false, rec };
      st.preview = api.assistantPreviewWorkflow({ request: st.request, projectId: st.projectId });
      wfCards.set(action, st);
    }
    const label = String(action.template || "workflow").replace(/_run$/, " (existing run)").replace(/_/g, " ");
    const body = h("div", { class: "chat-action-body" }, h("span", { class: "muted" }, "Checking the plan…"));
    log.appendChild(h("div", { class: "chat-msg assistant" },
      h("div", { class: "chat-action" }, cardHead("workflow", "muted", "Checking", "Workflow: ", h("strong", null, label)), body)));
    st.preview.then((p) => follow(() => fillWorkflowCard(body, st, p)))
      .catch((e) => follow(() => body.replaceChildren(h("span", { class: "chat-action-warn" },
        "Could not prepare the workflow: " + wfErrText(e)))));
  }

  function fillWorkflowCard(body, st, p) {
    body.replaceChildren(h("div", { class: "muted" }, p.plan.description));
    const inheritedNote = (s) => {
      const names = Object.keys(s.inherited);
      return names.length ? h("div", { class: "chat-wf-why" }, `${names.map((n) => "--" + n).join(", ")}: taken from `
        + `${Object.values(s.inherited)[0]}, as the workflow builder does when wiring its network`) : null;
    };
    body.appendChild(h("ol", { class: "chat-action-steps" }, ...p.steps.map((s) => h("li", null,
      h("strong", null, s.title), s.note ? h("span", { class: "muted" }, ` — ${s.note}`) : null,
      ...Object.entries(s.args).map(([flag, v]) => h("div", { class: "chat-wf-arg" },
        h("code", { class: "md-code" }, `--${flag} ${argText(v)}`),
        s.reasons[flag] ? h("div", { class: "chat-wf-why" }, s.reasons[flag]) : null)),
      ...Object.entries(s.wired).map(([flag, src]) => h("div", { class: "chat-wf-arg" },
        h("code", { class: "md-code" }, `--${flag}`), h("div", { class: "chat-wf-why" }, `← the output of ${src}`))),
      inheritedNote(s)))));
    for (const o of p.omitted) {
      body.appendChild(h("div", { class: "chat-wf-arg muted" }, `${o.index}. ${o.title} — ${o.reason}`));
    }
    const shown = p.plan.checks.filter((c) => c.status !== "pass");
    const passed = p.plan.checks.filter((c) => c.status === "pass");
    const checkRow = (c) => h("div", { class: `chat-wf-check ${c.status}` },
      h("span", { class: "chat-wf-mark" }, WF_MARK[c.status] || "·"), h("span", null, `${c.name}: ${c.message}`));
    body.appendChild(h("div", { class: "chat-wf-checks" }, ...shown.map(checkRow),
      passed.length ? h("details", null, h("summary", { class: "muted" }, `${passed.length} pre-flight checks passed`),
        ...passed.map(checkRow)) : null));
    for (const e of p.errors) body.appendChild(h("div", { class: "chat-action-warn" }, e));
    body.appendChild(h("div", { class: "chat-action-row" }, h("span", { class: "muted" }, "Project"),
      h("span", null, p.project.new ? `a new project “${p.project.name}”` : p.project.name || p.project.id)));
    const actions = h("div", { class: "chat-action-actions" });
    body.appendChild(actions);
    renderWorkflowActions(actions, st, p);
  }

  function renderWorkflowActions(el, st, p) {
    // A command that may not act keeps its proposals as drafts, whatever the autonomy.
    const decision = st.rec && st.rec.noAct ? "propose" : p.autonomy.decision;
    const blocked = !p.ok;
    // Once answered the card folds to its head and this line, so the conversation stays short.
    const card = el.closest(".chat-action");
    if (card) {
      const c = st.created;
      const [kind, text] = c ? (!c.started ? ["proposal", "Draft saved"] : c.auto ? ["done", "Started by the assistant"] : ["done", "Started"])
        : st.dismissed ? ["muted", "Dismissed"] : blocked ? ["blocked", "Blocked"]
        : decision === "confirm" ? ["ask", "Needs your OK"] : decision === "proceed" ? ["done", "Auto"] : ["proposal", "Proposal"];
      card.querySelector(".chat-badge").replaceWith(badge(kind, text));
      card.classList.toggle("folded", Boolean(c || st.dismissed));
    }
    if (st.created || st.dismissed || blocked) resolved(st.rec);
    if (st.dismissed) {
      el.replaceChildren(h("span", { class: "muted" }, "Dismissed. Nothing was changed."),
        h("button", { class: "chat-link", onclick: () => { st.dismissed = false; renderWorkflowActions(el, st, p); } }, "Show again"));
      return;
    }
    if (st.created) {
      const c = st.created;
      const text = !c.started
        ? (c.run_error ? `Saved “${c.name}” as a draft, but it could not start: ${c.run_error}`
                       : `Saved “${c.name}” as a draft. Nothing runs until you run it.`)
        : c.auto ? `Autonomy is auto, so the assistant created and started “${c.name}” on its own. `
                   + "Its steps run one after another in the project; the training is monitored."
                 : `Created and started “${c.name}”. Its steps run one after another in the project; `
                   + "the training is monitored.";
      el.replaceChildren(h("div", { class: c.started ? "chat-action-done" : "muted" }, icon(c.started ? "play" : "check", 14), text),
        h("button", { class: "btn small chat-action-open", onclick: () => openInBuilder(c.workflow_id) },
          icon("workflow", 14), "Open in the workflow builder"));
      return;
    }
    if (st.creating) {
      el.replaceChildren(h("span", { class: "muted" }, st.creatingText));
      st.creating.then(() => follow(() => renderWorkflowActions(el, st, p)));
      return;
    }
    const go = decision === "confirm" ? h("button", { class: "btn chat-action-open", disabled: blocked ? "true" : undefined,
      onclick: () => createWorkflow(el, st, p, true, false) }, icon("play", 15), "Create and run") : null;
    const draft = h("button", { class: "btn chat-action-open" + (go ? " secondary" : ""), disabled: blocked ? "true" : undefined,
      onclick: () => createWorkflow(el, st, p, false, false) }, icon("workflow", 15), go ? "Save as draft" : "Open as draft");
    const dismiss = h("button", { class: "btn ghost chat-action-open",
      onclick: () => { st.dismissed = true; renderWorkflowActions(el, st, p); } }, "Dismiss");
    const n = p.steps.length;
    const note = blocked ? "Failed checks: nothing can be created until they pass."
      : decision === "propose" ? "Nothing runs until you run it."
      : decision === "confirm" ? `Starts ${n} job${n === 1 ? "" : "s"}${n > 1 ? ", one after the other" : ""}`
      : "";
    el.replaceChildren(go || "", draft, dismiss, note ? h("span", { class: "muted chat-action-note" }, note) : "",
      st.error ? h("div", { class: "chat-action-warn" }, st.error) : "");
    // auto: act once, and say so on the card; a failure falls back to the buttons above
    if (decision === "proceed" && !blocked && !st.autoTried) { st.autoTried = true; createWorkflow(el, st, p, true, true); }
  }

  function createWorkflow(el, st, p, run, auto) {
    if (st.creating || st.created) return;          // one workflow per card
    st.error = null;
    st.creatingText = !run ? "Saving the draft…"
      : auto ? "Autonomy is auto: creating and starting the workflow…" : "Creating and starting the workflow…";
    st.creating = api.assistantCreateWorkflow({ request: st.request, projectId: st.projectId, run, auto,
                                                fingerprint: p.fingerprint, chatId: st.chatId })
      .then((res) => {
        st.created = { ...res, auto };
        if (!run && ctrl.hooks === hooks) openInBuilder(res.workflow_id);   // only while this view is up
      })
      .catch((e) => { st.error = wfErrText(e); })
      .finally(() => { st.creating = null; });
    renderWorkflowActions(el, st, p);
  }

  // ── stop a job ("stop the run"): the server named the job(s) and what autonomy allows ──
  // Advisory points to the job's own Stop; ask stops on the click; auto stops alone only the
  // assistant's own job. Stopping keeps the run folder and its checkpoint.
  const KEPT = "Its run folder and checkpoint are kept; nothing is deleted.";
  function renderStopCard(action, rec) {
    let st = stopCards.get(action);
    if (!st) {
      st = { pick: action.jobs.length === 1 ? action.jobs[0] : null, stopping: null, done: null, error: null,
             autoTried: false };
      stopCards.set(action, st);
    }
    const body = h("div", { class: "chat-action-body" });
    const card = h("div", { class: "chat-action" }, cardHead("stop", "muted", "", "Stop a run"), body);
    log.appendChild(h("div", { class: "chat-msg assistant" }, card));
    fillStopCard(card, body, action, st, rec);
  }
  function fillStopCard(card, body, action, st, rec) {
    const j = st.pick;
    const redraw = () => fillStopCard(card, body, action, st, rec);
    const title = card.querySelector(".chat-action-title");
    clear(title);
    append(title, ["Stop ", h("strong", null, j ? j.name : "a run")]);
    clear(body);
    const line = (...kids) => body.appendChild(h("div", null, ...kids));
    const actions = (...kids) => body.appendChild(h("div", { class: "chat-action-actions" }, ...kids));
    const state = () => {
      if (!j && action.unknown) {
        line(h("code", { class: "md-code" }, action.unknown), " is not the folder of a job of the GUI, so nothing is stopped from here.");
        return ["muted", "Nothing to stop"];
      }
      if (!j && !action.jobs.length) {
        const where = action.named || (active.project && projectName(active.project));
        line("Nothing is waiting or running", where ? ` in “${where}”` : "", ", so there is nothing to stop.");
        return ["muted", "Nothing to stop"];
      }
      if (!j) {
        line("Several jobs are waiting or running. Which one should stop?");
        actions(...action.jobs.map((x) => h("button", { class: "btn small secondary",
          onclick: () => { st.pick = x; redraw(); } }, `${x.name} (${x.status})`)));
        return ["ask", "Pick one"];
      }
      const openJob = h("button", { class: "chat-link", onclick: () => navigate(`/jobs/${encodeURIComponent(j.id)}`) }, "Open the job");
      if (st.done) {
        body.appendChild(h("div", { class: "chat-action-done" }, icon("check", 14),
          `${st.done.auto ? "Autonomy is auto and the assistant launched this job, so it stopped it" : "Stopped"}: `
          + `“${j.name}” is now ${st.done.status}. ${KEPT}`));
        return st.done.auto ? ["done", "Stopped by the assistant"] : ["done", "Stopped"];
      }
      if (!j.decision) {
        line(`“${j.name}” already ended (${j.status}): there is nothing to stop.`);
        return ["muted", "Ended"];
      }
      if (j.decision === "propose") {
        line(`The assistant does not stop it: ${j.reason}. Use the Stop button on the job's page. ${KEPT}`);
        actions(openJob);
        return ["proposal", "Proposal"];
      }
      if (st.stopping) {
        line(h("span", { class: "muted" }, "Stopping…"));
        st.stopping.then(() => follow(redraw));
        return ["ask", "Stopping"];
      }
      line(h("span", { class: "muted" }, `${j.program} · ${j.status}. ${KEPT}`));
      actions(h("button", { class: "btn danger chat-action-open", onclick: () => stop(false) }, icon("stop", 14), `Stop “${j.name}”`),
        openJob, st.error ? h("div", { class: "chat-action-warn" }, st.error) : null);
      return ["ask", "Needs your OK"];
    };
    // The click is the confirmation; at auto the card acts once, on the assistant's own job only.
    const stop = (auto) => {
      st.error = null;
      st.stopping = api.assistantStopJob(j.id, auto).then((r) => { st.done = r; }, (e) => { st.error = errText(e); })
        .finally(() => { st.stopping = null; });
      redraw();
    };
    if (j && j.decision === "proceed" && !st.done && !st.autoTried) { st.autoTried = true; stop(true); return; }
    const [kind, text] = state();
    card.querySelector(".chat-badge").replaceWith(badge(kind, text));
    if (kind !== "ask") resolved(rec);
  }

  // Confirm card for preparing a run's deformation field (per-domain motion). This
  // runs GPU compute (predict + decode), so it always warns and asks for a GPU
  // before anything runs.
  function renderPrepareMotionCard(action, rec) {
    const card = h("div", { class: "chat-action" });
    const body = h("div", { class: "chat-action-body" }, h("span", { class: "muted" }, "Loading plan…"));
    card.appendChild(cardHead("box", "ask", "Needs your OK", "Prepare ", h("strong", null, "per-domain motion analysis")));
    card.appendChild(body);
    log.appendChild(h("div", { class: "chat-msg assistant" }, card));

    api.assistantPrepareMotionPlan(action.job_id).then(({ plan, gpus }) => follow(() => {
      body.replaceChildren();
      if (plan.error) { body.appendChild(h("span", { class: "chat-action-warn" }, plan.error)); return; }
      body.appendChild(h("div", { class: "chat-action-warn" }, icon("cpu", 14),
        " Runs on the GPU (" + (plan.predict_needed ? "predict + decode" : "decode") +
        ") — this may take a few minutes."));
      body.appendChild(h("ol", { class: "chat-action-steps" },
        ...(plan.steps || []).map((s) => h("li", null, s))));
      body.appendChild(h("div", { class: "chat-action-row" },
        h("span", { class: "muted" }, "Writes to"),
        h("code", { class: "md-code" }, "decoded_states/deformation/")));

      // GPU picker — only *ask* when several are available (else show the one).
      let gpuValue = (gpus && gpus.length) ? String(gpus[0].index) : "";
      let gpuControl;
      if (gpus && gpus.length > 1) {
        const sel = h("select", { class: "chat-action-gpu" },
          ...gpus.map((g) => h("option", { value: String(g.index) },
            `GPU ${g.index} — ${g.name} (${Math.round(g.mem_free_mb / 1024)} GB free)`)));
        sel.value = gpuValue;
        sel.addEventListener("change", () => { gpuValue = sel.value; });
        gpuControl = sel;
      } else if (gpus && gpus.length === 1) {
        gpuControl = h("span", null, `GPU ${gpus[0].index} — ${gpus[0].name} ` +
          `(${Math.round(gpus[0].mem_free_mb / 1024)} GB free)`);
      } else {
        gpuControl = h("span", { class: "muted" }, "no GPU detected — will use the default device");
      }
      body.appendChild(h("div", { class: "chat-action-row" }, h("span", { class: "muted" }, "GPU"), gpuControl));

      // Live output rendered through the same terminal as job stdout (ANSI colours
      // + carriage-return progress bars update in place).
      const progress = h("div", { class: "chat-action-progress console", style: { display: "none" } });
      const done = h("div");
      const run = h("button", { class: "btn chat-action-open" }, icon("play", 15), "Run");
      const note = h("span", { class: "muted chat-action-note" }, "Nothing runs until you click Run.");
      run.addEventListener("click", () => {
        run.disabled = true; note.textContent = "";
        resolved(rec);
        progress.style.display = "";
        const term = createTerminal(progress);
        term.write("\x1b[2mStarting…\x1b[0m\n");
        api.assistantPrepareMotion({
          jobId: action.job_id, gpu: gpuValue,
          onStatus: (s) => follow(() => term.write(s)),
          onDone: () => follow(() => {
            term.write("\n\x1b[1;32m✓ Deformation field ready.\x1b[0m\n");
            done.appendChild(h("div", { class: "chat-action-done" }, icon("check", 14),
              " Ask about the motion again — or regenerate the report — for the per-domain "
              + "hinge/rotation analysis."));
          }),
          onError: (e) => follow(() => { run.disabled = false; term.write("\n\x1b[1;31mFailed: " + e + "\x1b[0m\n"); }),
        });
      });
      body.appendChild(h("div", { class: "chat-action-actions" }, run, note));
      body.appendChild(progress);
      body.appendChild(done);
    })).catch((e) => follow(() => body.replaceChildren(h("span", { class: "chat-action-warn" },
      "Could not load the plan: " + (e && (e.detail || e.message) || "error")))));
  }

  // ── send / hooks ──────────────────────────────────────────────────────
  async function runCustom(cmd, arg) {
    const here = describeRoute();
    if (cmd.attach_run && !active.attachedRun && here.jobId) await attachJob(here.jobId);
    const text = expandCommand(cmd, {
      run: active.attachedRun && active.attachedRun.label, tab: here.tab, text: arg,
      project: active.project ? projectName(active.project) : "",
    });
    sendMessage(active, text, { shown: `/${cmd.name}${arg ? " " + arg : ""}`, noAct: !cmd.may_act });
  }
  // True when `name` was a command and has been handled: the model never sees the line.
  function runCommand(name, arg) {
    if (name === "autonomy") autonomyCommand(arg);
    else if (name === "scripts") scriptsCommand(arg);
    else if (name === "attach") openRunPicker();
    else if (name === "report") { if (active.attachedRun) downloadReport(); else notice("report: attach a run first (/attach)"); }
    else if (name === "float") { setFloating(!compact); if (compact) navigate("/assistant"); }
    else if (name === "new") newChat();
    else if (name === "compact") compactCommand();
    else if (name === "commands") editCommands();
    else {
      const cmd = findCommand(name);
      if (!cmd) return false;
      runCustom(cmd, arg);
    }
    return true;
  }
  function send() {
    const text = input.value.trim();
    const cmd = /^\/([a-z0-9-]+)(?:\s+([\s\S]*))?$/i.exec(text);
    if (cmd && runCommand(cmd[1].toLowerCase(), (cmd[2] || "").trim())) {
      input.value = "";
      autosize();
      menu.close();
      return;
    }
    if (!text && !active.files.length) return;
    if (uploading) return;
    input.value = "";
    autosize();
    if (text && answerPending && active.liveQuestion) { answerPending(text); return; }   // an answer, not a new request
    if (active.files.length) { sendFiles(active, text); return; }    // uploaded first, then sent with them
    sendMessage(active, text);   // the chat's history + socket turn; onSend renders
  }

  // Hooks the controller calls to drive this view's DOM while it is mounted.
  const hooks = {
    onSend() {
      const last = active.history[active.history.length - 1];
      follow(() => {
        if (last && last.role === "user") bubble("user", last.content, last.shown, last.attachments);
        startLiveTurn();
      }, true);                             // the user sent it: the end
      setComposerMode();
    },
    onStep(text) { follow(() => appendStep(text)); },
    onToken() { scheduleRender(); },
    onAction(rec) { follow(() => renderActionCard(rec.action, rec)); },
    onQuestion(q) { follow(() => renderQuestionCard(q)); },
    onDone(pushed) { finishRender(pushed); refreshMeter(); },
    onContext() { refreshMeter(); },
    onChatsChanged() { refreshChats(); },
    onPosted() { renderConversation(place()); },   // the server changed it: the view stays where it was
  };

  // ── persistence sidebar ───────────────────────────────────────────────
  function projectName(pid) {
    if (!pid) return "No project";
    const p = projects.find((x) => x.id === pid);
    return p ? p.name : "Unknown project";
  }
  async function refreshChats() {
    try { chats = await api.chats(); } catch { chats = []; }
    for (const c of chats) if (c.unread && c.id !== active.id && !recordOf(c.id)) serverUnread.add(c.id);
    renderChatList();
  }
  function renderChatList() {
    titleEl.textContent = (chats.find((c) => c.id === active.id) || {}).title || "New chat";
    chatList.replaceChildren();
    const groups = new Map();
    for (const c of chats) {
      const k = c.project_id || "";
      if (!groups.has(k)) groups.set(k, []);
      groups.get(k).push(c);
    }
    if (!chats.length && !dragChatId) {
      chatList.appendChild(h("div", { class: "chat-empty" }, "No chats yet"));
      return;
    }
    // Show every known project (+ "No project") as a drop zone; empty groups are
    // hidden by CSS unless a drag is in progress (chatList gets the .dragging class).
    const keys = new Set(["", ...projects.map((p) => p.id), ...groups.keys()]);
    const ordered = [...keys].sort((a, b) => projectName(a).localeCompare(projectName(b)));
    for (const k of ordered) {
      const items = groups.get(k) || [];
      const group = h("div", {
        class: "chat-group" + (items.length ? "" : " empty-group"),
        ondragover: (e) => { if (!dragChatId) return; e.preventDefault(); e.currentTarget.classList.add("drop-over"); },
        ondragleave: (e) => e.currentTarget.classList.remove("drop-over"),
        ondrop: (e) => {
          e.preventDefault();
          e.currentTarget.classList.remove("drop-over");
          if (dragChatId) moveChatToProject(dragChatId, k);
        },
      },
        h("div", { class: "chat-group-title" }, projectName(k)),
        ...items.map(chatItem));
      chatList.appendChild(group);
    }
  }
  function chatItem(c) {
    // Answering (pulsing, as a running job), waiting on your answer, or finished while not on screen (dot).
    const rec = recordOf(c.id);
    const state = !rec ? null
      : rec.liveQuestion ? h("span", { class: "chat-badge ask" }, "needs answer")
      : rec.streaming ? h("i", { class: "jt-dot running", title: "Answering…" })
      : rec.unread ? h("span", { class: "chat-step-dot", title: "New reply" }) : null;
    const posted = !rec && serverUnread.has(c.id) ? h("span", { class: "chat-step-dot", title: "New finding" }) : null;
    const renameBtn = h("button", { class: "chat-item-btn", title: "Rename",
      onclick: (e) => { e.stopPropagation(); renameChat(c); } }, icon("pencil", 14));
    const delBtn = h("button", { class: "chat-item-btn", title: "Delete",
      onclick: (e) => { e.stopPropagation(); removeChat(c); } }, icon("trash", 14));
    return h("div", {
      class: "chat-item" + (c.id === active.id ? " active" : ""),
      draggable: "true",
      title: "Drag onto a project to move this chat",
      ondragstart: (e) => {
        dragChatId = c.id;
        try { e.dataTransfer.effectAllowed = "move"; e.dataTransfer.setData("text/plain", c.id); } catch { /* ignore */ }
        chatList.classList.add("dragging");
      },
      ondragend: () => {
        dragChatId = null;
        chatList.classList.remove("dragging");
        chatList.querySelectorAll(".drop-over").forEach((x) => x.classList.remove("drop-over"));
      },
      onclick: () => selectChat(c.id),
    },
      h("span", { class: "chat-item-title", title: c.title }, c.title), state || posted,
      h("span", { class: "chat-item-actions" }, renameBtn, delBtn));
  }
  async function moveChatToProject(chatId, projectId) {
    const c = chats.find((x) => x.id === chatId);
    if (c && (c.project_id || "") === (projectId || "")) return;  // already there
    try {
      await api.updateChat(chatId, { project_id: projectId || null });
      const rec = recordOf(chatId);
      if (rec) rec.project = projectId || "";
      if (rec === active) renderAttachRow();
      await refreshChats();
    } catch { /* ignore */ }
  }
  // Another chat on screen; the one left keeps answering in the background, or is dropped when idle
  // (a card still waiting for you keeps it, so its button is there when you come back).
  function show(c) {
    const left = active;
    active = c;
    kept.add(c);
    c.unread = false;
    markSeen(c);
    if (left !== c && !left.streaming && !left.unread && left.liveActions.every((r) => r.resolved)) drop(left);
    changed();
    renderConversation();
    renderChatList();
    renderAttachRow();
    closeCompact();
    refreshMeter();
  }
  async function selectChat(id) {
    if (id === active.id) return;
    let c = recordOf(id);
    if (!c) {
      try {
        const got = await api.chat(id);
        c = Object.assign(blankChat(got.project_id), { id: got.id,
          history: Array.isArray(got.messages) ? got.messages.slice() : [] });
      } catch { return; }
    }
    show(c);
  }
  function newChat() {
    show(blankChat(ctrl.newChatProject));
    input.focus();
  }
  async function renameChat(c) {
    const name = window.prompt("Rename chat:", c.title);
    if (name == null) return;
    try { await api.updateChat(c.id, { title: name.trim() || c.title }); await refreshChats(); } catch { /* ignore */ }
  }
  async function removeChat(c) {
    if (!(await confirmModal({ title: "Delete chat?", danger: true, okText: "Delete",
        message: `“${c.title}” will be removed.` }))) return;
    const rec = recordOf(c.id);
    if (rec) { rec.deleted = true; stopTurn(rec); }   // a running chat stops first; nothing is saved again
    try {
      await api.deleteChat(c.id);
      if (rec === active) show(blankChat(ctrl.newChatProject));
      else if (rec) { drop(rec); changed(); }
      await refreshChats();
    } catch { if (rec) rec.deleted = false; }
  }

  function buildProjectSelect() {
    projectSelect.replaceChildren(
      h("option", { value: "" }, "No project"),
      ...projects.map((p) => h("option", { value: p.id, selected: p.id === ctrl.newChatProject }, p.name)));
  }

  // ── init (mount): rebuild from the chat on screen, then attach hooks ──
  api.projects().then((p) => { projects = p || []; buildProjectSelect(); renderChatList(); }).catch(() => {});
  loadJobs().then(renderAttachRow);
  refreshChats();
  renderConversation();
  renderAttachRow();
  ctrl.hooks = hooks;   // start receiving live updates for this mount
  listen();
  active.unread = false;
  changed();
  refreshMeter();
  const quickRow = h("div", { class: "chat-quick" });
  const renderQuick = () => quickRow.replaceChildren(...customCommands().filter((c) => c.pinned).map((c) =>
    h("button", { class: "chat-quick-btn", title: c.description, onclick: () => runCustom(c, "") }, "/" + c.name)));
  const offCommands = onCommandsChange(renderQuick);
  const offActivity = onAssistantActivity(() => { if (!compact && !dragChatId) renderChatList(); });
  loadCommands().then(renderQuick);
  if (compact) window.addEventListener("hashchange", renderContext);

  // ── layout ────────────────────────────────────────────────────────────
  const newBtn = h("button", { class: "btn chat-new", onclick: () => newChat() }, icon("plus", 16), "New chat");
  const sidebar = h("aside", { class: "chat-sidebar" },
    newBtn,
    h("label", { class: "chat-project-row" }, h("span", { class: "muted" }, "New chat in"), projectSelect),
    chatList);
  const header = compact
    ? h("div", { class: "chat-header" },
        h("button", { class: "vwin-btn", title: "New chat", "aria-label": "New chat", onclick: () => newChat() }, icon("plus", 15)),
        autonomySeg, h("span", { class: "vwin-spacer" }), ...headerExtra)
    : h("div", { class: "chat-header" },
        h("div", { class: "chat-title" }, titleEl),
        h("div", { class: "chat-header-tools" }, autonomySeg,
          h("button", { class: "btn secondary small", title: "Keep the chat on top of the other tabs (also /float)",
            onclick: () => setFloating(true) }, icon("float", 14), "Float")));
  const tool = (name, title, fn, label) => h("button", { class: "chat-tool", title, "aria-label": title,
    onmousedown: (e) => e.preventDefault(), onclick: fn }, icon(name, 16), label || null);
  const composer = h("div", { class: "chat-composer" }, menu.el, fileRow, attachRow, input, filePick,
    h("div", { class: "chat-tools" },
      tool("paperclip", "Attach runs (up to 8): the assistant gets a summary of each and analyses what your question needs", openRunPicker),
      tool("file", `Attach files or images (up to ${MAX_FILES} per message, 20 MB each; or drop or paste them here). ${PRIVACY}`,
        () => filePick.click(), compact ? null : "Files"),
      tool("slash", "Commands", () => { input.value = "/"; input.focus(); menu.update("/"); }, "Commands"),
      groundBtn, h("span", { class: "vwin-spacer" }), stopBtn, sendBtn));
  const dragging = (e) => [...((e.dataTransfer && e.dataTransfer.types) || [])].includes("Files");
  composer.addEventListener("dragover", (e) => { if (!dragging(e)) return; e.preventDefault(); composer.classList.add("drop"); });
  composer.addEventListener("dragleave", (e) => { if (!composer.contains(e.relatedTarget)) composer.classList.remove("drop"); });
  composer.addEventListener("drop", (e) => {
    composer.classList.remove("drop");
    if (!e.dataTransfer || !e.dataTransfer.files.length) return;
    e.preventDefault();
    addFiles(e.dataTransfer.files);
  });
  // Ctrl+V: files or a screenshot on the clipboard become attachments; plain text pastes as usual
  composer.addEventListener("paste", (e) => {
    const files = [...((e.clipboardData && e.clipboardData.files) || [])];
    if (!files.length) return;
    e.preventDefault();
    const stamp = new Date().toISOString().slice(0, 19).replace(/[-:]/g, "").replace("T", "-");
    addFiles(files.map((f, i) => /^image\.\w+$/.test(f.name)      // a screenshot has no name of its own
      ? new File([f], `pasted-${stamp}${i ? `-${i + 1}` : ""}.${f.name.split(".").pop()}`, { type: f.type }) : f));
  });
  const main = h("div", { class: "chat-main" }, header, compact ? contextRow : statusLine, log, quickRow, composer);
  const el = h("div", { class: "view chat-view" + (compact ? " compact" : "") }, compact ? null : sidebar, main);

  // Detach on route change: stop touching the DOM, but keep the socket + the
  // turn running in the background so the answer is intact when we return.
  return { el, header, cleanup: () => {
    if (ctrl.hooks === hooks) ctrl.hooks = null;
    offCommands();
    offActivity();
    window.removeEventListener("hashchange", renderContext);
    closeCompact();
  } };
}
