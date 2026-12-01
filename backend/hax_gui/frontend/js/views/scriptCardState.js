// What the approval card of a custom script shows and offers, from the server's task (no DOM here, so the
// logic is checked in node). The server decides; the card only offers what the task's state allows.

export const STATUS_LABEL = {
  awaiting: "Needs your approval", running: "Running", succeeded: "Finished", failed: "Failed",
  saved: "Saved as a program, not run", rejected: "Rejected", stopped: "Stopped",
};
export const CHOICES = { approve_run: "Approve and run", save: "Save without running", reject: "Reject", stop: "Stop" };
const KIND = { particles: "particles", volume: "a volume", mask: "a mask", half_maps: "half maps", latents: "latents",
               file: "a file", folder: "a folder" };

export function kindLabel(kind) {
  if (!kind) return "a file";
  return KIND[kind] || (kind.endsWith("_model") ? "a saved network" : kind);
}

export const REPLACED = "Replaced by a newer proposal, in a card further down: this one can no longer be approved.";
export function cardState(task) {
  const props = (task && task.proposals) || [];
  const cur = props[props.length - 1];
  if (!cur) return null;
  const d = cur.decl;
  const awaiting = task.status === "awaiting" && cur.state === "awaiting";
  const coveredLeft = task.approved_mode === "task" && task.mode === "task"
    ? Math.max(0, (task.max_revisions || 0) - (task.auto_revisions || 0)) : 0;
  const values = cur.values || {};
  return {
    title: d.title, kind: d.kind, method: d.description, status: task.status,
    label: STATUS_LABEL[task.status] || task.status, revision: cur.n,
    message: awaiting && task.replaced_by ? REPLACED : (task.message || null),
    inputs: d.inputs.map((i) => ({ name: i.name, kind: kindLabel(i.type),
      value: Array.isArray(values[i.name]) ? values[i.name].join(" + ") : (values[i.name] || "(not given)") })),
    params: Object.entries(cur.params || {}).map(([k, v]) => ({ name: k, value: String(v) })),
    outputs: d.outputs.map((o) => ({ name: o.name, kind: kindLabel(o.type),
      path: Array.isArray(o.path) ? o.path.join(" + ") : o.path })),
    reads: cur.reads || [], writes: cur.writes, network: !!cur.network, networkReason: cur.network_reason || "",
    limits: cur.limits || {},
    // a GPU: the model's reason, and after the decision the one the user picked (kept for covered revisions)
    gpu: cur.gpu_needed ? { reason: cur.gpu_reason || "", ranOn: task.status === "awaiting" ? null
      : (task.gpu != null ? `GPU ${task.gpu}` : "the CPU (no GPU)") } : null,
    missing: cur.missing || [], notes: cur.notes || [],
    buttons: awaiting && !task.replaced_by ? ["approve_run", "save", "reject"] : [],   // a replaced proposal cannot be approved
    canStop: ["running", "failed"].includes(task.status),
    // a failed run may come back revised and run without a click, at most this many times
    coveredLeft: ["running", "failed"].includes(task.status) ? coveredLeft : 0,
    versions: props.map((p) => ({ n: p.n, state: p.state, version: p.version || null, job: p.job_id || null,
                                  code: p.code, open: p === cur && awaiting })),
    runs: (task.attempts || []).map(runLine),
    // the user's tidy-up of failed attempts: when nothing runs, and success did not already do it
    canTidy: !["running"].includes(task.status) && !(task.attempts || []).some((a) => ACTIVE.includes(a.status))
      && (task.status !== "succeeded" || !task.tidy_failed)
      && (task.attempts || []).some((a) => a.status === "failed" && !a.removed),
  };
}

const ACTIVE = ["pending", "queued", "running", "cancelling"];
// One run of the task on its card: removed failed attempts keep their log; left ones say why.
export function runLine(a) {
  const head = `attempt ${a.attempt || "?"} (revision ${a.revision}), job ${a.job_id}`;
  if (a.removed) return { text: `${head} — failed, removed (log kept)`, log: a.log || "" };
  if (a.kept && a.status !== "succeeded") return { text: `${head} — ${a.status || "failed"}, kept: ${a.kept}`, log: null };
  return { text: `${head} — ${a.status || "unknown"}`, log: null };
}

// The GPU question of a waiting proposal that asks for one: the detected GPUs and "No GPU". Nothing is
// preselected while a GPU exists (with one GPU the choice is still that GPU or the CPU); with none, only the CPU.
// "Approve and run" waits for an answer; "Save without running" does not need one.
export const NO_GPU = "cpu";
export function gpuChoice(task, picked) {
  const props = (task && task.proposals) || [];
  const cur = props[props.length - 1];
  if (!cur || !cur.gpu_needed || task.status !== "awaiting" || cur.state !== "awaiting") return null;
  const gpus = task.gpus || [];
  const options = [...gpus.map((g) => ({ value: String(g.index), label: g.label || `GPU ${g.index}` })),
                   { value: NO_GPU, label: "No GPU (run on the CPU)" }];
  const chosen = options.some((o) => o.value === picked) ? picked : (gpus.length ? null : NO_GPU);
  return { reason: cur.gpu_reason || "", options, chosen, noneDetected: !gpus.length, canApprove: chosen != null };
}

// A card's old place once its task moved to a new card at the end of the chat: a line of text, no buttons.
export const isCardStub = (m) => Boolean(m && m.posted === "script" && m.stub && !m.script);
// Whether the card message `m` is the task's live card (the server names it: task.mid). Any other card message of
// the task is shown as a stub line, whatever it says, so there is one card with buttons per task.
export const isLiveCard = (task, m) => Boolean(task && m && (!task.mid || task.mid === m.id));
export const stubText = (task) => `This task continues in the card below — revision ${((task && task.proposals) || []).length}.`;

// The script tasks a chat's history shows cards for, in order (posted by the server, so they survive switches).
export function scriptTaskIds(history) {
  return (history || []).filter((m) => m && m.posted === "script" && m.script && m.script.task_id)
    .map((m) => m.script.task_id);
}
