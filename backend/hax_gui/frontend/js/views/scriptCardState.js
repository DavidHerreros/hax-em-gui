// What the approval card of a custom script shows and offers, from the server's task (no DOM here, so the
// logic is checked in node). The server decides; the card only offers what the task's state allows.

export const STATUS_LABEL = {
  awaiting: "Needs your approval", running: "Running", succeeded: "Finished", failed: "Failed",
  saved: "Saved as a program, not run", rejected: "Rejected", stopped: "Stopped", paused: "Paused",
};
export const CHOICES = { approve_run: "Approve and run", save: "Save without running", reject: "Reject", stop: "Stop",
                         resume: "Resume", accept: "Accept this result", restart: "Start again",
                         stop_attempt: "Stop this attempt" };
// While a task's job waits for a changed envelope, the same two clicks continue it or end it.
export const LOOP_CHOICES = { approve_run: "Approve the change and continue", reject: "Reject (ends the job)" };
const KIND = { particles: "particles", volume: "a volume", mask: "a mask", half_maps: "half maps", latents: "latents",
               file: "a file", folder: "a folder" };

export function kindLabel(kind) {
  if (!kind) return "a file";
  return KIND[kind] || (kind.endsWith("_model") ? "a saved network" : kind);
}

export const REPLACED = "Replaced by a newer proposal, in a card further down: this one can no longer be approved.";
export const PLAN_NOTE = "No code yet: once you approve, the assistant writes and tests it inside what this card shows, "
  + "and each version appears on this card as it is written.";
export function cardState(task) {
  const props = (task && task.proposals) || [];
  const cur = props[props.length - 1];
  if (!cur) return null;
  const d = cur.decl;
  const awaiting = task.status === "awaiting" && cur.state === "awaiting";
  const looping = Boolean(task.loop && task.job_id);          // a task's one job, already started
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
    // a replaced proposal cannot be approved; a job waiting on a changed envelope: continue or end it
    buttons: awaiting && !task.replaced_by ? (looping || cur.plan ? ["approve_run", "reject"] : ["approve_run", "save", "reject"])
      : task.status === "paused" && looping ? (task.candidate ? ["accept", "resume"] : ["resume"])
      : task.status === "failed" && looping && task.can_restart ? ["restart"] : [],
    labels: looping ? LOOP_CHOICES : {},
    canStop: looping ? ["running", "awaiting", "paused"].includes(task.status) && Boolean(task.job)
      && ACTIVE.includes(task.job.status) : ["running", "failed"].includes(task.status),
    // one attempt alone, while it runs (the job goes on with the next version)
    canStopAttempt: looping && task.status === "running" && Boolean(task.job) && ACTIVE.includes(task.job.status)
      && ((task.loop_attempts || []).slice(-1)[0] || {}).outcome === "running",
    expectedText: d.needs && d.needs.expected_s ? `expected to take about ${duration(d.needs.expected_s)}` : null,
    job: looping && task.job ? `${task.job.name || task.job.id} — ${task.job.status}` : null,
    attempts: (task.loop_attempts || []).map(attemptLine),
    budget: looping && task.budget ? budgetLine(task.budget) : null,
    changes: (task.pending && task.pending.changes) || [],
    // what each output must be (fixed at approval; the defaults always apply), and what the job's result holds
    expected: (cur.expected || []).map((e) => ({ name: e.name, text: (e.lines || []).join("; ") })),
    // how the result will be judged: the acceptance points, and a hax number it recomputes
    judgedBy: (d.acceptance || []).concat((d.reproduces || []).map((r) => `it matches ${r.what} as hax reports it `
      + `(${r.reference})`)),
    result: resultLines(task),
    // a failed run may come back revised and run without a click, at most this many times
    coveredLeft: ["running", "failed"].includes(task.status) ? coveredLeft : 0,
    versions: props.map((p) => ({ n: p.n, state: p.state, version: p.version || null, job: p.job_id || null,
                                  code: p.plan || p.code, plan: Boolean(p.plan), open: p === cur && awaiting })),
    // a plan approved before any code exists: the code is written and tested after the click, inside the envelope
    plan: cur.plan || null,
    planNote: cur.plan && awaiting ? PLAN_NOTE : null,
    runs: (task.attempts || []).map(runLine),
    // the user's tidy-up of failed attempts: when nothing runs, and success did not already do it
    canTidy: !["running"].includes(task.status) && !(task.attempts || []).some((a) => ACTIVE.includes(a.status))
      && (task.status !== "succeeded" || !task.tidy_failed)
      && (task.attempts || []).some((a) => a.status === "failed" && !a.removed),
  };
}

const ACTIVE = ["pending", "queued", "running", "cancelling"];
export const duration = (s) => (s < 90 ? `${Math.round(s)} s` : `${Math.round(s / 60)} min`);
// The result shown on the card: what the accepted (or waiting, or passing) attempt produced, and who accepted it.
export function resultLines(task) {
  const lines = (task && task.result) || [];
  if (!lines.length) return null;
  const acc = task.accepted;
  const how = acc ? (acc.by === "assistant" ? `Checked by the assistant${acc.summary ? `: ${acc.summary}` : ""}`
                                            : "Accepted by you")
    : task.candidate ? `Attempt ${task.candidate} met every expectation: `
      + (task.status === "paused" ? "it waits for you to accept it" : "the assistant is checking it")
    : task.status === "succeeded" ? "Not reviewed" : null;
  const open = (acc && (acc.not_verified || acc.open_points)) || [];
  return { lines, how, checks: (task.judged || []).map(checkLine), flags: task.relapsed || [],
           notes: [(task.unseen_figures || []).length ? `${task.unseen_figures.join(", ")}: figure not looked at by a `
                    + "vision model" : null,
                   open.length ? `${acc.by === "user" ? "Accepted with points open" : "Not verified"}: ${open.join("; ")}`
                     : null].filter(Boolean) };
}
// One acceptance point as the review judged it: its verdict, then the evidence it cited.
const VERDICT = { met: "✓ met", not_met: "✗ not met", cannot_tell: "? cannot tell" };
export function checkLine(p) {
  return { text: `${VERDICT[p.verdict] || "… not checked yet"} — ${p.point}`, evidence: p.evidence || "",
           verdict: p.verdict || null };
}
// One attempt in a task's job: its version, outcome, why it failed, the end of its log and the change from the
// version before.
export function attemptLine(a) {
  const secs = a.seconds != null ? `, ${a.seconds} s` : "";
  const review = { rejected: " · result rejected by the review", accepted: " · accepted" }[a.review] || "";
  return { n: a.n, text: `Attempt ${a.n} · version ${a.version} · ${a.outcome}${secs}${review}`, outcome: a.outcome,
           why: (a.reasons || []).join("; "), note: a.note || "", error: a.error || "", diff: a.diff || "" };
}
export function budgetLine(b) {
  const minutes = (s) => (s / 60).toFixed(1).replace(/\.0$/, "");
  return `${minutes(b.used_s)} of ${minutes(b.run_s)} min of run time used, ${minutes(Math.max(0, b.run_s - b.used_s))} `
    + `min left; ${b.used_turns} of ${b.turns} revisions used, ${Math.max(0, b.turns - b.used_turns)} left`;
}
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

// Settings → Scripts: what the snippets' scratch folders hold now, and what a "Clear" removed.
const mb = (b) => `${((b || 0) / 2 ** 20).toFixed(1)} MB`;
export function scratchLine(x) {
  if (!x) return "";
  return `Scratch now: ${mb(x.bytes)} in ${x.tasks} task(s)`
    + (x.orphans ? `; ${mb(x.orphan_bytes)} in ${x.orphans} folder(s) not belonging to a known task (left as they are)` : "")
    + ".";
}
export function clearedLine(r) {
  return `Cleared the scratch of ${r.tasks} finished task(s): ${r.files} entries, ${mb(r.bytes)}.`
    + (r.left && r.left.length ? ` Left: ${r.left.join("; ")}.` : "");
}

// A script task's (or a launched run's) working block (posted by the server, changed in place): its line, live while
// the job works, the steps (the oldest ones counted), and Stop while there is something to stop.
export const isWorkBlock = (m) => Boolean(m && m.posted === "work" && m.work);
export function workState(m) {
  const w = (m && m.work) || {};
  const n = w.earlier || 0;
  return { taskId: w.task_id || null, key: w.task_id || w.session_id || null, line: w.line || (m && m.content) || "",
           live: w.state === "running",
           ended: w.state === "ended", earlier: n ? `… ${n} earlier step${n === 1 ? "" : "s"}` : null,
           steps: (w.steps || []).map((s) => ({ text: s.at ? `${s.at}  ${s.text}` : s.text,
                                                 warn: ["fail", "warn", "pause", "end"].includes(s.kind),
                                                 detail: s.detail ? { code: String(s.detail.code || ""),
                                                                      output: String(s.detail.output || "") } : null })),
           canStop: Boolean(w.stoppable) && w.state !== "ended",
           canStopAttempt: Boolean(w.attempt_running) && w.state !== "ended",
           canStopSnippet: Boolean(w.snippet_running) && w.state !== "ended" };
}

// The script tasks a chat's history shows cards for, in order (posted by the server, so they survive switches).
export function scriptTaskIds(history) {
  return (history || []).filter((m) => m && m.posted === "script" && m.script && m.script.task_id)
    .map((m) => m.script.task_id);
}
