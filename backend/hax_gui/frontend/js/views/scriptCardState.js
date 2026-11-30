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
    label: STATUS_LABEL[task.status] || task.status, message: task.message || null, revision: cur.n,
    inputs: d.inputs.map((i) => ({ name: i.name, kind: kindLabel(i.type),
      value: Array.isArray(values[i.name]) ? values[i.name].join(" + ") : (values[i.name] || "(not given)") })),
    params: Object.entries(cur.params || {}).map(([k, v]) => ({ name: k, value: String(v) })),
    outputs: d.outputs.map((o) => ({ name: o.name, kind: kindLabel(o.type),
      path: Array.isArray(o.path) ? o.path.join(" + ") : o.path })),
    reads: cur.reads || [], writes: cur.writes, network: !!cur.network, limits: cur.limits || {},
    missing: cur.missing || [], notes: cur.notes || [],
    buttons: awaiting ? ["approve_run", "save", "reject"] : [],
    canStop: ["running", "failed"].includes(task.status),
    // a failed run may come back revised and run without a click, at most this many times
    coveredLeft: ["running", "failed"].includes(task.status) ? coveredLeft : 0,
    versions: props.map((p) => ({ n: p.n, state: p.state, version: p.version || null, job: p.job_id || null,
                                  code: p.code, open: p === cur && awaiting })),
  };
}

// The script tasks a chat's history shows cards for, in order (posted by the server, so they survive switches).
export function scriptTaskIds(history) {
  return (history || []).filter((m) => m && m.posted === "script" && m.script && m.script.task_id)
    .map((m) => m.script.task_id);
}
