// Shared "open the WebGL viewer for a job" helper. For FlexConsensus runs it
// first lets the user choose which consensus output space to view (each space's
// decoder network is auto-detected on the backend). Used by the Viewer view and
// the job detail view so the behaviour is identical.
import { h } from "../h.js";
import { icon } from "../icons.js";
import { api } from "../api.js";
import { store } from "../store.js";
import { promptModal } from "./promptModal.js";
import { confirmModal } from "./confirmModal.js";

// Opens the viewer for `job` (calls store.openViewer). Returns the session, or
// null if the user cancelled one of the choosers.
export async function launchViewerForJob(job) {
  let index;
  if (job.program === "flexconsensus") {
    const { spaces } = await api.flexconsensusSpaces(job.id);
    const viewables = spaces.filter((s) => s.viewable);
    if (viewables.length === 1 && spaces.length === 1) index = viewables[0].index;
    else {
      index = await chooseSpace(spaces);
      if (index == null) return null;
    }
  }
  const gpu = await pickViewerGpu();
  if (gpu == null) return null;
  // Saved sessions, if this run has any: pick one, or start a new one. With none the
  // viewer opens exactly as it always has (and is not reloaded if it is already open).
  let session;
  const { sessions } = await api.viewerSessions(job.id, index).catch(() => ({ sessions: [] }));
  if (sessions && sessions.length) {
    session = await chooseSession(job, index, sessions);
    if (session == null) return null;
  }
  const v = await api.viewerFromJob(job.id, index, gpu);
  if (session) v.url += "?session=" + encodeURIComponent(session);
  // jobId links the tab back to the job for renaming; `subtitle` is the tab's second
  // line for a landscape, whose title is the run name alone — the same "program · run
  // id" the metrics tabs carry. A FlexConsensus title already ends in " · <space>",
  // which the tab prefers, since which space you are looking at matters more.
  store.openViewer({ ...v, jobId: job.id, subtitle: jobSubtitle(job) }, !!session);
  return v;
}

// Modal listing a run's saved viewer sessions, newest first, under a "New session" row.
// Resolves to the chosen session id, "new", or null if cancelled. Sessions can be renamed
// and deleted here, since this is the one place they are all in view.
function chooseSession(job, space, sessions) {
  return new Promise((resolve) => {
    let nested = false;   // a rename/delete dialog is open on top: Escape belongs to it
    const list = h("div", { style: { display: "flex", flexDirection: "column", gap: "6px", overflowY: "auto", minHeight: "0" } });
    const err = h("div", { class: "field-help", style: { color: "var(--err)" } });

    const when = (t) => (t ? new Date(t * 1000).toLocaleString([], { day: "numeric", month: "short", hour: "2-digit", minute: "2-digit" }) : "");
    const detail = (s) => {
      const m = s.summary || {};
      return [
        when(s.updated),
        m.layers != null ? `${m.layers} layer${m.layers === 1 ? "" : "s"}` : null,
        m.n != null && m.n_all != null ? (m.n === m.n_all ? `all ${m.n.toLocaleString()} states` : `${m.n.toLocaleString()} of ${m.n_all.toLocaleString()} states`) : null,
      ].filter(Boolean).join(" · ");
    };
    const guarded = async (fn) => {
      nested = true; err.textContent = "";
      try { await fn(); } catch (e) { err.textContent = e.message || String(e); }
      nested = false;
    };
    const rename = (s) => guarded(async () => {
      const name = await promptModal({ title: "Rename session", label: "Session name", value: s.name, okText: "Rename" });
      if (!name || name === s.name) return;
      s.name = (await api.renameViewerSession(job.id, s.id, name, space)).name;
      draw();
    });
    const remove = (s) => guarded(async () => {
      const ok = await confirmModal({ title: "Delete session", message: `Delete “${s.name}”? This cannot be undone.`, okText: "Delete", danger: true });
      if (!ok) return;
      await api.deleteViewerSession(job.id, s.id, space);
      sessions.splice(sessions.indexOf(s), 1);
      draw();
    });

    function draw() {
      list.replaceChildren(
        h("button", { class: "btn secondary", style: { justifyContent: "space-between", width: "100%", flexWrap: "wrap" }, onclick: () => done("new") },
          h("span", { style: { display: "inline-flex", alignItems: "center", gap: "8px" } }, icon("plus", 15), "New session"),
          h("span", { class: "muted small" }, "the full landscape, no layers")),
        ...sessions.map((s) => h("div", { style: { display: "flex", gap: "6px" } },
          h("button", { class: "btn", style: { flex: "1", minWidth: "0", justifyContent: "space-between", flexWrap: "wrap", textAlign: "left" }, onclick: () => done(s.id) },
            h("span", { class: "mono", style: { overflowWrap: "anywhere" } }, s.name),
            h("span", { class: "btn-sub" }, detail(s))),
          h("button", { class: "btn-icon", title: `Rename “${s.name}”`, onclick: () => rename(s) }, icon("pencil", 15)),
          h("button", { class: "btn-icon", title: `Delete “${s.name}”`, onclick: () => remove(s) }, icon("trash", 15)))));
    }
    draw();

    const modal = h("div", { class: "modal", style: { width: "520px", maxWidth: "calc(100vw - 24px)" }, onclick: (e) => e.stopPropagation() },
      h("div", { class: "modal-head" }, h("span", null, "Choose a session"),
        h("button", { class: "btn-icon", style: { border: "none" }, onclick: () => done(null) }, icon("x", 18))),
      h("div", { class: "prompt-body", style: { minHeight: "0" } },
        h("div", { class: "muted small" }, "Open the viewer where a saved session left it, or start a new one."),
        list, err),
      h("div", { class: "modal-foot" }, h("button", { class: "btn ghost", onclick: () => done(null) }, "Cancel")));

    const overlay = h("div", { class: "overlay", onclick: () => { if (!nested) done(null); } }, modal);
    document.body.appendChild(overlay);
    document.addEventListener("keydown", onKey);
    function onKey(e) { if (e.key === "Escape" && !nested) done(null); }
    function done(v) { overlay.remove(); document.removeEventListener("keydown", onKey); resolve(v); }
  });
}

// Six hex digits of the run id is enough to tell two runs of the same program apart,
// and short enough to sit under a run name without widening the tab.
function jobSubtitle(job) {
  return [job.program, String(job.id || "").slice(0, 6)].filter(Boolean).join(" · ");
}

// Which device the viewer backend loads the network and decodes maps on.
// Resolves to "0" / "cpu" / "" (leave it to JAX), or null if the user cancelled.
//
// The device is fixed when the viewer subprocess starts and cannot be changed
// afterwards, so it has to be settled here. We only ask when there is a real
// choice to make: a device pinned in Settings wins outright, and a machine with
// fewer than two GPUs has nothing to choose between — so the common case stays
// exactly as many clicks as it was.
async function pickViewerGpu() {
  const [settings, gpus] = await Promise.all([
    api.getSettings().catch(() => ({})),
    api.gpus().catch(() => []),
  ]);
  const pinned = (settings.viewer_gpu || "").trim();
  if (pinned) return pinned;
  if (!gpus || gpus.length < 2) return "";
  return chooseGpu(gpus);
}

// Modal listing the GPUs (with what is already running on them, so a busy card is
// visible before you pick it); resolves to the chosen device, or null.
function chooseGpu(gpus) {
  return new Promise((resolve) => {
    const row = (value, label, detail) => h("button", {
      class: "btn", style: { justifyContent: "space-between", width: "100%" },
      onclick: () => done(value),
    }, h("span", { class: "mono" }, label), h("span", { class: "btn-sub" }, detail));

    const gb = (mb) => (mb == null ? null : `${(mb / 1024).toFixed(1)}`);
    const rows = gpus.map((g) => {
      const used = gb(g.memory_used_mb), total = gb(g.memory_total_mb);
      const detail = [
        used && total ? `${used}/${total} GB used` : null,
        g.utilization_pct != null ? `${g.utilization_pct}% busy` : null,
      ].filter(Boolean).join(" · ");
      return row(String(g.index), `GPU ${g.index} · ${g.name}`, detail);
    });
    rows.push(row("cpu", "CPU", "no GPU — slower, but never runs out of memory"));

    const modal = h("div", { class: "modal", onclick: (e) => e.stopPropagation() },
      h("div", { class: "modal-head" }, h("span", null, "Choose a device"),
        h("button", { class: "btn-icon", style: { border: "none" }, onclick: () => done(null) }, icon("x", 18))),
      h("div", { class: "prompt-body", style: { display: "flex", flexDirection: "column", gap: "6px", minWidth: "340px" } },
        h("div", { class: "muted small" }, "The viewer loads the network and decodes maps here. Pick one in Settings to stop being asked."),
        ...rows),
      h("div", { class: "modal-foot" }, h("button", { class: "btn ghost", onclick: () => done(null) }, "Cancel")));

    const overlay = h("div", { class: "overlay", onclick: () => done(null) }, modal);
    document.body.appendChild(overlay);
    document.addEventListener("keydown", onKey);
    function onKey(e) { if (e.key === "Escape") done(null); }
    function done(v) { overlay.remove(); document.removeEventListener("keydown", onKey); resolve(v); }
  });
}

// Modal listing the consensus spaces; resolves to the chosen index, or null.
function chooseSpace(spaces) {
  return new Promise((resolve) => {
    const rows = spaces.map((s) => h("button", {
      class: "btn", disabled: !s.viewable,
      style: { justifyContent: "space-between", width: "100%" },
      title: s.viewable ? `decoder: ${s.decoder_program}` : (s.reason || "not viewable"),
      onclick: () => done(s.index),
    },
      h("span", { class: "mono" }, s.name),
      h("span", { class: "btn-sub" }, s.viewable ? `decoder: ${s.decoder_program}` : (s.reason || ""))));

    const modal = h("div", { class: "modal", onclick: (e) => e.stopPropagation() },
      h("div", { class: "modal-head" }, h("span", null, "Choose a consensus space"),
        h("button", { class: "btn-icon", style: { border: "none" }, onclick: () => done(null) }, icon("x", 18))),
      h("div", { class: "prompt-body", style: { display: "flex", flexDirection: "column", gap: "6px", minWidth: "320px" } },
        h("div", { class: "muted small" }, "Each space is decoded with the network auto-detected from its input method."),
        ...rows),
      h("div", { class: "modal-foot" }, h("button", { class: "btn ghost", onclick: () => done(null) }, "Cancel")));

    const overlay = h("div", { class: "overlay", onclick: () => done(null) }, modal);
    document.body.appendChild(overlay);
    document.addEventListener("keydown", onKey);
    function onKey(e) { if (e.key === "Escape") done(null); }
    function done(v) { overlay.remove(); document.removeEventListener("keydown", onKey); resolve(v); }
  });
}
