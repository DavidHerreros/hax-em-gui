// Logic check of the custom-script approval card (frontend/js/views/scriptCardState.js) and of which output a
// canvas wire takes from a custom program (frontend/js/views/customPorts.js), in node:
//   node backend/tests/check_script_card.mjs        (exits 1 on a failed check)
// States, the buttons each offers, the revisions a per-task approval still covers, and that a chat's cards
// come from its posted messages (so they survive switching chats and reloading).
import { cardState, scriptTaskIds, kindLabel, gpuChoice, NO_GPU, isCardStub, isLiveCard, stubText, attemptLine, budgetLine,
         isWorkBlock, workState, resultLines, CHOICES, PLAN_NOTE, scratchLine, clearedLine, duration }
  from "../hax_gui/frontend/js/views/scriptCardState.js";
import { placeReply } from "../hax_gui/frontend/js/views/chatOrder.js";
import { atEnd, keptInner, keptScroll } from "../hax_gui/frontend/js/views/chatScroll.js";
import { meterState, kTokens, ringSvg, popoverState, RING_R } from "../hax_gui/frontend/js/views/contextMeter.js";
import { outputsOfKind, defaultOutput, needsChoice, inputLabel } from "../hax_gui/frontend/js/views/customPorts.js";

let failed = 0;
const ok = (cond, what) => { if (!cond) { failed += 1; console.error("FAIL", what); } else console.log("ok  ", what); };

const decl = {
  name: "split", title: "Split even/odd", description: "Split by row parity.", kind: "script",
  inputs: [{ name: "md", type: "particles" }, { name: "halves", type: "half_maps" }],
  outputs: [{ name: "even", type: "particles", path: "even.xmd" }, { name: "pair", type: "half_maps", path: ["a.mrc", "b.mrc"] }],
};
const prop = (n, state, extra = {}) => ({
  n, state, decl, code: `print(${n})`, values: { md: "/d/p.xmd", halves: ["/h1.mrc", "/h2.mrc"] }, params: { seed: 1 },
  reads: ["/proj", "/d"], writes: "its job's output folder", network: false,
  limits: { timeout_s: 3600, memory_mb: 4096, max_output_mb: 2048 }, missing: [], notes: [], ...extra });
const task = (status, proposals, extra = {}) => ({
  id: "t1", status, proposals, mode: "task", approved_mode: null, auto_revisions: 0, max_revisions: 3, ...extra });

// awaiting: approve / save / reject, code of the waiting revision open
let c = cardState(task("awaiting", [prop(1, "awaiting")]));
ok(c.label === "Needs your approval", "awaiting label");
ok(JSON.stringify(c.buttons) === JSON.stringify(["approve_run", "save", "reject"]), "awaiting offers approve, save, reject");
ok(!c.canStop && c.coveredLeft === 0, "nothing to stop, nothing covered before a click");
const replaced = cardState(task("awaiting", [prop(1, "awaiting")], { replaced_by: "t2" }));
ok(replaced.buttons.length === 0 && /can no longer be approved/.test(replaced.message), "a replaced proposal has no buttons and says why");
ok(c.versions.length === 1 && c.versions[0].open && c.versions[0].code === "print(1)", "the code is shown, open");
ok(c.inputs[1].value === "/h1.mrc + /h2.mrc" && c.inputs[1].kind === "half maps", "half maps shown as one input of two paths");
ok(c.outputs[1].path === "a.mrc + b.mrc", "a half-map output shows its two paths");

// running under a per-task approval: stop offered, 3 covered revisions left
c = cardState(task("running", [prop(1, "approved", { version: 1, job_id: "j1" })], { approved_mode: "task" }));
ok(c.buttons.length === 0 && c.canStop && c.coveredLeft === 3, "running: stop, 3 revisions covered");
ok(c.versions[0].version === 1 && c.versions[0].job === "j1" && !c.versions[0].open, "the stored version and its job");

// failed after two automatic revisions: one left; every version's code stays viewable
const three = [prop(1, "approved", { version: 1 }), prop(2, "approved", { version: 2 }), prop(3, "approved", { version: 3 })];
c = cardState(task("failed", three, { approved_mode: "task", auto_revisions: 2 }));
ok(c.coveredLeft === 1 && c.canStop && c.versions.map((v) => v.code).join() === "print(1),print(2),print(3)",
  "failed: one covered revision left, every revision's code kept");

// per execution: nothing is covered
c = cardState(task("failed", three, { approved_mode: "execution", mode: "execution" }));
ok(c.coveredLeft === 0, "per execution: no revision runs without a click");
// the user switched the mode to per execution after approving per task: nothing covered either
c = cardState(task("failed", three, { approved_mode: "task", mode: "execution" }));
ok(c.coveredLeft === 0, "switching to per execution ends the covered revisions");

// a revision that changed the permissions waits for a click again, older code still listed
c = cardState(task("awaiting", [prop(1, "approved", { version: 1 }), prop(2, "awaiting")], { approved_mode: "task" }));
ok(c.buttons.includes("approve_run") && c.revision === 2 && c.versions[0].code === "print(1)" && c.versions[1].open,
  "changed permissions: a new click, the previous version kept");

// end states offer nothing
for (const s of ["succeeded", "saved", "rejected", "stopped"]) {
  c = cardState(task(s, [prop(1, s === "rejected" ? "rejected" : "approved")]));
  ok(c.buttons.length === 0 && !c.canStop, `${s}: no buttons`);
}
ok(cardState(task("awaiting", [])) === null, "no proposal: no card");

// per-chat persistence: the cards of a chat are its posted messages, in order, wherever it is rendered
const chatA = [{ role: "user", content: "split" }, { role: "assistant", posted: "script", id: "m1", script: { task_id: "t1" } },
               { role: "assistant", content: "done" }, { role: "assistant", posted: "script", id: "m2", script: { task_id: "t2" } }];
const chatB = [{ role: "assistant", posted: "watch", id: "w", watch: {} }];
ok(JSON.stringify(scriptTaskIds(chatA)) === JSON.stringify(["t1", "t2"]), "chat A shows its two script cards");
ok(scriptTaskIds(chatB).length === 0, "chat B shows none");
ok(JSON.stringify(scriptTaskIds(JSON.parse(JSON.stringify(chatA)))) === JSON.stringify(["t1", "t2"]),
  "a reloaded copy of chat A (switched away and back) shows the same cards");
ok(kindLabel("hetsiren_model") === "a saved network" && kindLabel(null) === "a file", "kind labels");
ok(kindLabel("folder") === "a folder", "a folder output is labelled as a folder");

// a task whose card moved to the end of the chat: its old place is a stub (text only), the live card is the new one
const moved = [{ role: "user", content: "masks" },
               { role: "assistant", posted: "script", id: "m1", script: null, stub: { task_id: "t1", rev: 4 },
                 content: "This task continues in the card below — revision 4." },
               { role: "user", content: "check" },
               { role: "assistant", posted: "script", id: "m2", script: { task_id: "t1", status: "awaiting", rev: 4 } }];
ok(isCardStub(moved[1]) && !isCardStub(moved[3]) && !isCardStub(chatA[1]) && !isCardStub(moved[0]),
  "the old place is a stub, the new card and older cards are not");
ok(JSON.stringify(scriptTaskIds(moved)) === JSON.stringify(["t1"]), "one live card per task: the stub shows none");

// the declaration of the reported case draws a full card with its buttons (half maps in; volume, mask, plain file,
// folder and png out)
const locres = { ...decl, name: "local_resolution", title: "Local resolution from half maps",
  inputs: [{ name: "halves", type: "half_maps" }],
  outputs: [{ name: "local_resolution_map", type: "volume", path: "local_resolution.mrc" },
            { name: "local_resolution_mask", type: "mask", path: "local_resolution_mask.mrc" },
            { name: "resolution_stats", type: null, path: "resolution_stats.json" },
            { name: "metrics_log", type: "folder", path: "metrics_log" },
            { name: "local_resolution_slices", type: null, path: "local_resolution_slices.png" }] };
c = cardState(task("awaiting", [prop(1, "superseded", { decl: locres }), prop(2, "approved", { decl: locres, version: 1 }),
                                prop(3, "awaiting", { decl: locres, values: { halves: ["/m/h1.mrc", "/m/h2.mrc"] },
                                                      limits: { timeout_s: 3600, memory_mb: 4096, max_output_mb: 2048, max_files: 10000 } })]));
ok(c && c.revision === 3 && JSON.stringify(c.buttons) === JSON.stringify(["approve_run", "save", "reject"])
  && c.outputs.map((o) => o.kind).join() === "a volume,a mask,a file,a folder,a file"
  && c.inputs[0].value === "/m/h1.mrc + /m/h2.mrc", "the reported declaration: a full card with its buttons");

// a task's one job: its attempts, the budget, and the buttons of each moment
const job = { id: "j1", name: "Split even/odd (script task)", status: "running" };
const looped = (status, extra = {}) => task(status, [prop(1, "approved", { version: 1 }), prop(2, "approved", { version: 2 })],
  { loop: true, job_id: "j1", job, budget: { run_s: 1800, turns: 40, used_s: 95, used_turns: 1 },
    loop_attempts: [{ n: 1, version: 1, outcome: "failed", reasons: ["code 1"], error: "Traceback …", diff: "" },
                    { n: 2, version: 2, outcome: "running", diff: "-a\n+b", note: "fixed the index" }], ...extra });
c = cardState(looped("running"));
ok(c.attempts.length === 2 && c.attempts[0].text === "Attempt 1 · version 1 · failed" && c.attempts[0].error === "Traceback …"
  && c.attempts[1].note === "fixed the index" && c.attempts[1].diff === "-a\n+b", "attempts: version, outcome, log, change");
ok(c.budget === "1.6 of 30 min of run time used, 28.4 min left; 1 of 40 revisions used, 39 left", "the budget used and left");
ok(c.canStop && c.buttons.length === 0 && c.job === "Split even/odd (script task) — running", "running: stop, its job");
c = cardState(looped("paused"));
ok(JSON.stringify(c.buttons) === JSON.stringify(["resume"]) && c.canStop, "paused: resume or stop");
c = cardState(task("awaiting", [prop(1, "approved", { version: 1 }), prop(2, "awaiting")],
  { loop: true, job_id: "j1", job, pending: { kind: "envelope", changes: ["input extra (file): /d/x.txt"] } }));
ok(JSON.stringify(c.buttons) === JSON.stringify(["approve_run", "reject"]) && c.labels.approve_run.startsWith("Approve the change")
  && c.changes[0] === "input extra (file): /d/x.txt", "a changed envelope: continue the same job, or end it");
c = cardState(looped("succeeded", { job: { ...job, status: "succeeded" } }));
ok(!c.canStop && c.buttons.length === 0, "a green job: nothing to click");
ok(attemptLine({ n: 3, version: 3, outcome: "passed", seconds: 2.1 }).text === "Attempt 3 · version 3 · passed, 2.1 s"
  && budgetLine({ run_s: 60, turns: 1, used_s: 90, used_turns: 3 }) === "1.5 of 1 min of run time used, 0 min left; 3 of 1 revisions used, 0 left",
  "lines never go below zero");

// a card message that is not the task's live one (the server's task.mid) is drawn as a stub, whatever it says
const synced = { id: "t1", mid: "m2", proposals: [prop(1, "superseded"), prop(2, "approved"), prop(3, "awaiting")] };
ok(isLiveCard(synced, moved[3]) && !isLiveCard(synced, { id: "m9", posted: "script", script: { task_id: "t1" } }),
  "only the message the task names is its live card");
ok(isLiveCard({ id: "old", proposals: [prop(1, "awaiting")] }, { id: "any" }), "an old task without mid: its card is live");
ok(stubText(synced) === "This task continues in the card below — revision 3.", "the stub names the current revision");

// a turn's reply goes before what the server posted during the turn (anchored after it), after anything earlier
const during = [{ role: "user", content: "a" }, { role: "assistant", content: "r1" },
                { role: "assistant", posted: "job_status", id: "j", after: 2 },
                { role: "user", content: "b" },
                { role: "assistant", posted: "script", id: "c", after: 4 }, { role: "assistant", posted: "job_status", id: "l", after: 4 }];
const at = placeReply(during, { role: "assistant", content: "r2" });
ok(at === 4 && during.map((m) => m.id || m.content).join() === "a,r1,j,b,r2,c,l",
  "the reply lands before the card and the line posted during its turn");
const plain = [{ role: "user", content: "a" }];
ok(placeReply(plain, { role: "assistant", content: "r" }) === 1 && plain[1].content === "r", "no posted messages: appended");

// canvas: a wire from a custom program with two particle outputs takes one by name; hax programs are untouched
const split = { name: "custom.p.split.v1", outputs: [{ name: "even", type: "particles" }, { name: "odd", type: "particles" },
                                                     { name: "report", type: null }] };
const hax = { name: "preprocess_particles", produces: ["particles"] };
ok(JSON.stringify(outputsOfKind(split, "particles")) === JSON.stringify(["even", "odd"]), "two particle outputs");
ok(defaultOutput(split, "particles") === "even" && needsChoice(split, "particles"), "a new wire takes 'even' and offers a choice");
ok(defaultOutput(hax, "particles") === null && !needsChoice(hax, "particles"), "a hax source: no output name, no choice");
const one = { outputs: [{ name: "map", type: "volume" }, { name: "even", type: "particles" }] };
ok(defaultOutput(one, "particles") === "even" && !needsChoice(one, "particles"), "a single output of that kind: named, no choice");
ok(inputLabel("md", [{ from: "n2", output: "odd" }], false) === "md ← odd", "the input row says which output it reads");
ok(inputLabel("md", [{ from: "n1" }], false) === "md", "a hax wire keeps the plain label");
ok(inputLabel("input_space", [{ from: "a" }, { from: "b", output: "z" }], true) === "input_space ×2 ← z", "multi-valued inputs");

// GPU: the user's choice only; nothing preselected while a GPU exists; approve waits for an answer
const gp = (extra = {}) => prop(1, "awaiting", { gpu_needed: true, gpu_reason: "a large 3-D FFT", ...extra });
const twoGpus = [{ index: "0", label: "GPU 0 · RTX" }, { index: "1", label: "GPU 1 · A100" }];
let g = gpuChoice(task("awaiting", [gp()], { gpus: twoGpus }), null);
ok(g && g.options.length === 3 && g.options[2].value === NO_GPU && g.chosen === null && !g.canApprove,
  "two GPUs: three options, none chosen, approve waits");
g = gpuChoice(task("awaiting", [gp()], { gpus: twoGpus }), "1");
ok(g.chosen === "1" && g.canApprove, "the user's pick enables approve");
g = gpuChoice(task("awaiting", [gp()], { gpus: [twoGpus[0]] }), null);
ok(g.options.length === 2 && g.chosen === null && !g.canApprove, "one GPU: still that GPU or the CPU, chosen explicitly");
g = gpuChoice(task("awaiting", [gp()], { gpus: [twoGpus[0]] }), "7");
ok(g.chosen === null, "a value that is not an option is no choice");
g = gpuChoice(task("awaiting", [gp()], { gpus: [] }), null);
ok(g.noneDetected && g.options.length === 1 && g.chosen === NO_GPU && g.canApprove, "no GPU detected: only the CPU");
ok(gpuChoice(task("awaiting", [prop(1, "awaiting")], { gpus: twoGpus }), null) === null, "a CPU script: no GPU question");
c = cardState(task("running", [gp({ state: "approved" })], { gpu: "1" }));
ok(c.gpu.reason === "a large 3-D FFT" && c.gpu.ranOn === "GPU 1", "after the decision the card says which GPU");
c = cardState(task("failed", [gp({ state: "approved" }), gp({ state: "approved" })], { gpu: "1", approved_mode: "task" }));
ok(c.gpu.ranOn === "GPU 1" && gpuChoice(task("failed", [gp({ state: "approved" })], { gpu: "1" }), "0") === null,
  "a covered revision keeps the GPU and asks nothing");
c = cardState(task("running", [gp({ state: "approved" })], { gpu: null }));
ok(c.gpu.ranOn === "the CPU (no GPU)", "'no GPU' shows as the CPU");
ok(cardState(task("awaiting", [prop(1, "awaiting", { network: true, network_reason: "fetches a map" })])).networkReason
  === "fetches a map", "the network line carries the model's reason");

// runs of a task: removed failed attempts keep their log; kept ones say why; the clean-up button
const att = (n, status, extra = {}) => ({ attempt: n, revision: n, job_id: `j${n}`, status, removed: false, kept: null,
                                          log: null, ...extra });
const runs = [att(1, null, { removed: true, log: "Traceback: boom" }), att(2, "failed", { kept: "another job uses its outputs" }),
              att(3, "succeeded")];
c = cardState(task("succeeded", three, { attempts: runs, tidy_failed: true }));
ok(c.runs[0].text === "attempt 1 (revision 1), job j1 — failed, removed (log kept)" && c.runs[0].log === "Traceback: boom",
  "a removed attempt keeps its log on the card");
ok(c.runs[1].text.endsWith("— failed, kept: another job uses its outputs") && c.runs[1].log === null, "a kept one says why");
ok(c.runs[2].text.endsWith("— succeeded"), "the attempt that worked");
ok(!c.canTidy, "success already tidied (setting on): no button");
ok(cardState(task("succeeded", three, { attempts: runs, tidy_failed: false })).canTidy, "setting off: the button");
ok(cardState(task("failed", three, { attempts: [att(1, "failed"), att(2, "failed")], tidy_failed: true })).canTidy,
  "ended without success: the button");
ok(!cardState(task("running", three, { attempts: [att(1, "failed"), att(2, "running")] })).canTidy,
  "a run still active: no button");
ok(!cardState(task("failed", three, { attempts: [att(1, "failed", { removed: true })] })).canTidy,
  "nothing left to clean: no button");
ok(!cardState(task("failed", three, { attempts: [att(1, "cancelled")] })).canTidy, "only failed attempts count");

// a script task's working block: one live line, its steps, the oldest counted, Stop until it has ended
const steps = [{ at: "10:00:01", kind: "start", text: "Attempt 1 started: version 1" },
               { at: "10:00:03", kind: "fail", text: "Attempt 1 failed: exit code 1 — ZeroDivisionError: division by zero" },
               { at: "10:00:04", kind: "tool", text: "Used propose_script (code: 3 lines)" }];
const block = (state, extra = {}) => ({ posted: "work", id: "w1", content: "line", work: { task_id: "t1",
  line: "Working on Split: attempt 2 running… · 1 failed · 0.1 of 30 min used", state, steps, earlier: 0,
  stoppable: state !== "ended", ...extra } });
ok(isWorkBlock(block("running")) && !isWorkBlock({ posted: "script", script: {} }) && !isWorkBlock({ posted: "work" }),
  "a working block is a posted message of its own kind");
let wb = workState(block("running"));
ok(wb.live && !wb.ended && wb.canStop && wb.taskId === "t1" && wb.line.startsWith("Working on Split: attempt 2"),
  "while the job works: the live line and Stop");
ok(wb.steps.length === 3 && wb.steps[0].text === "10:00:01  Attempt 1 started: version 1" && !wb.steps[0].warn
   && wb.steps[1].warn && !wb.steps[2].warn && wb.earlier === null, "the steps in order, a failure marked");
ok(!workState(block("paused")).live && workState(block("paused")).canStop, "paused: not live, still stoppable");
wb = workState(block("ended", { line: "Worked 4 min · 3 attempts · passed", earlier: 7 }));
ok(wb.ended && !wb.live && !wb.canStop && wb.line === "Worked 4 min · 3 attempts · passed", "ended: frozen, no Stop");
ok(wb.earlier === "… 7 earlier steps" && workState(block("running", { earlier: 1 })).earlier === "… 1 earlier step",
  "the steps no longer kept are counted");
ok(!workState(block("ended", { stoppable: true })).canStop, "an ended block never offers Stop");
// a launched job's or workflow's block: the same block, keyed by its session, with nothing to stop from it
const run = { posted: "work", id: "w2", content: "x", work: { session_id: "s1", line: "Job “train”: running 3 min",
  state: "running", steps: [{ at: "10:02:00", kind: "warn", text: "Check-in: silent: its log has not grown for 2 min" }],
  earlier: 0 } };
wb = workState(run);
ok(isWorkBlock(run) && wb.key === "s1" && wb.taskId === null && wb.live && wb.steps[0].warn
   && !wb.canStop && !wb.canStopAttempt && !wb.canStopSnippet, "a run's block: its own key, live, no Stop");
ok(workState(block("running")).key === "t1" && workState({ posted: "work", work: {} }).key === null,
  "a task's block keeps the task as its key");

// expected results before approval, the result of the job, and the user's accept of a result kept on a pause
const expected = [{ name: "masks", lines: ["as many files as input states", "each file a valid mask (the box of input states)",
                                           "at least one file (always applied)"] }];
c = cardState(task("awaiting", [prop(1, "awaiting", { expected })]));
ok(c.expected.length === 1 && c.expected[0].name === "masks" && c.expected[0].text.startsWith("as many files as input states; each")
   && c.expected[0].text.endsWith("(always applied)"), "the card says what each output must be, the defaults too");
ok(cardState(task("awaiting", [prop(1, "awaiting")])).expected.length === 0, "an older proposal: no expected results row");
const produced = ["masks: 3 files: mask_001.mrc (1024 bytes), mask_002.mrc (1024 bytes), mask_003.mrc (1024 bytes)"];
c = cardState(looped("paused", { candidate: 2, result: produced }));
ok(JSON.stringify(c.buttons) === JSON.stringify(["accept", "resume"]) && CHOICES.accept === "Accept this result" && c.canStop,
   "paused with a result kept: accept it, resume or stop");
ok(c.result.lines[0] === produced[0] && c.result.how === "Attempt 2 met every expectation: it waits for you to accept it",
   "the kept result and what it waits for");
ok(cardState(looped("running", { candidate: 2, result: produced })).result.how.endsWith("the assistant is checking it"),
   "while the assistant reviews it");
c = cardState(looped("succeeded", { job: { ...job, status: "succeeded" }, result: produced,
                                    accepted: { attempt: 2, by: "assistant", summary: "Three masks, one per state." } }));
ok(c.result.how === "Checked by the assistant: Three masks, one per state." && c.buttons.length === 0, "checked by the assistant");
ok(resultLines({ status: "succeeded", result: produced, accepted: { attempt: 2, by: "user" } }).how === "Accepted by you"
   && resultLines({ status: "succeeded", result: produced }).how === "Not reviewed" && resultLines({ result: [] }) === null,
   "accepted by you, not reviewed, nothing to show");
ok(attemptLine({ n: 1, version: 1, outcome: "passed", review: "rejected" }).text.endsWith("· result rejected by the review"),
   "a result the review rejected says so");

// a plan before any code: approve or reject (nothing to save), the plan shown, the note on what comes after the click
c = cardState(task("awaiting", [prop(1, "awaiting", { plan: "read both halves\ncompute the local FSC", code: "# A plan" })]));
ok(JSON.stringify(c.buttons) === JSON.stringify(["approve_run", "reject"]) && c.plan.startsWith("read both halves")
   && c.planNote === PLAN_NOTE && c.versions[0].plan && c.versions[0].code.startsWith("read both"), "a plan card");
c = cardState(looped("running", { proposals: [prop(1, "approved", { version: 1, plan: "read both halves" }),
                                              prop(2, "approved", { version: 2 })] }));
ok(c.plan === null && c.planNote === null && c.versions[0].plan && !c.versions[1].plan, "after it: its versions follow");
// a snippet step carries its code and output (text, never markup)
wb = workState(block("running", { steps: [{ at: "10:01:00", kind: "snippet", text: "Snippet 1: read the header — exit 0",
                                            detail: { code: "print(1)", output: "<b>1</b>" } }] }));
ok(wb.steps[0].detail.code === "print(1)" && wb.steps[0].detail.output === "<b>1</b>" && !wb.steps[0].warn
   && workState(block("running")).steps.every((x) => x.detail === null), "a snippet step's detail");

// a running attempt can be stopped alone; a job that never ran an attempt can start again; the estimate is shown
c = cardState(looped("running"));
ok(c.canStopAttempt && c.canStop && CHOICES.stop_attempt === "Stop this attempt", "a running attempt: stop it alone");
ok(!cardState(looped("running", { loop_attempts: [{ n: 1, version: 1, outcome: "failed" }] })).canStopAttempt,
   "nothing running: no Stop this attempt");
c = cardState(looped("failed", { job: { ...job, status: "failed" }, can_restart: true }));
ok(JSON.stringify(c.buttons) === JSON.stringify(["restart"]) && CHOICES.restart === "Start again", "Start again");
ok(cardState(looped("failed", { job: { ...job, status: "failed" } })).buttons.length === 0, "an ordinary failure: none");
const timedDecl = { ...decl, needs: { expected_s: 150 } };
c = cardState(task("awaiting", [{ ...prop(1, "awaiting", { plan: "x" }), decl: timedDecl }]));
ok(c.expectedText === "expected to take about 3 min" && duration(45) === "45 s", "the model's estimate on the card");
wb = workState(block("running", { attempt_running: true }));
ok(wb.canStopAttempt && !wb.canStopSnippet && workState(block("running", { snippet_running: true })).canStopSnippet
   && !workState(block("ended", { attempt_running: true })).canStopAttempt, "the block's stops");
ok(scratchLine({ tasks: 2, bytes: 3 * 2 ** 20, orphans: 0, orphan_bytes: 0 }) === "Scratch now: 3.0 MB in 2 task(s)."
   && scratchLine({ tasks: 0, bytes: 0, orphans: 1, orphan_bytes: 2 ** 20 }).includes("1.0 MB in 1 folder(s) not "
   + "belonging to a known task (left as they are)"), "the scratch line in Settings");
ok(clearedLine({ tasks: 1, files: 4, bytes: 2 ** 20, left: [] }) === "Cleared the scratch of 1 finished task(s): 4 "
   + "entries, 1.0 MB.", "what a clear removed");

// a task's card and its working block are the last two messages: a reply of the turn goes above the pair
const pair = [{ role: "user", content: "a" }, { role: "assistant", posted: "script", id: "c", after: 2 },
              { role: "assistant", posted: "work", id: "w", after: 2 }];
ok(placeReply(pair, { role: "assistant", content: "r" }) === 1 && pair.map((m) => m.id || m.content).join() === "a,r,c,w",
  "the reply lands above the card and its block");

// a server update: the view jumps to the end only when the user was there, else the top element stays put
const view = (scrollTop, scrollHeight, clientHeight = 500) => ({ scrollTop, scrollHeight, clientHeight });
ok(atEnd(view(1480, 2000)) && atEnd(view(1500, 2000)) && !atEnd(view(1450, 2000)), "at the end within 24 px");
ok(keptScroll({ scrollTop: 1500, atEnd: true, anchorRel: 0 }, { scrollHeight: 2300, clientHeight: 500, anchorRel: 0 })
   === 1800, "at the end: a new step keeps the end in view");
ok(keptScroll({ scrollTop: 600, atEnd: false, anchorRel: -20 }, { scrollHeight: 2300, clientHeight: 500, anchorRel: -20 })
   === 600, "above the end: a step added below moves nothing");
ok(keptScroll({ scrollTop: 600, atEnd: false, anchorRel: -20 }, { scrollHeight: 2500, clientHeight: 500, anchorRel: 180 })
   === 800, "content grew above the element at the top: the view follows it");
ok(keptScroll({ scrollTop: 600, atEnd: false, anchorRel: 10 }, { scrollHeight: 2000, clientHeight: 500, anchorRel: null })
   === 600 && keptScroll({ scrollTop: 1800, atEnd: false, anchorRel: null },
   { scrollHeight: 1200, clientHeight: 500, anchorRel: null }) === 700, "no anchor: where it was, within the log");
// follow(): measured before each change (a step, a token, a card, a fill), restored after it
const before = (scrollTop, scrollHeight, anchorRel = 0) => ({ scrollTop, atEnd: atEnd(view(scrollTop, scrollHeight)), anchorRel });
const grown = { scrollHeight: 2600, clientHeight: 500, anchorRel: 0 };
ok(keptScroll(before(1500, 2000), grown) === 2100, "at the end: the view follows the new content");
ok([81, 200, 900].every((n) => keptScroll(before(1500 - n, 2000), grown) === 1500 - n),
   "scrolled up by N px: the view stays exactly where it was");
ok(keptScroll(before(600, 2000), grown, true) === 2100 && keptScroll(before(1500, 2000), grown, true) === 2100,
   "the user sends a message: the view jumps to the end");
ok(keptInner(undefined, { scrollHeight: 900, clientHeight: 300 }) === 600
   && keptInner({ scrollTop: 600, atEnd: true }, { scrollHeight: 1000, clientHeight: 300 }) === 700
   && keptInner({ scrollTop: 120, atEnd: false }, { scrollHeight: 1000, clientHeight: 300 }) === 120,
   "a steps list: new or at its end follows the latest step, else stays where the user scrolled it");

// the context meter: tokens used of the context, "~" when estimated, its colour at the auto-compact threshold
let ms = meterState({ prompt: 37900, completion: 300, used: 38200, size: 128000, auto: true, auto_at: 0.75,
  size_source: "Ollama /api/show", estimated: false });
ok(ms.show && ms.label === "38k / 128k · 30 %" && ms.pct === 30 && ms.level === "ok", "the meter's line and bar");
ok(ms.title.includes("the system prompt and tools, the conversation, and its last reply")
   && ms.title.includes("Compacts by itself above 75 %") && ms.title.includes("Not compacted yet"), "its tooltip says what counts");
ms = meterState({ prompt: 99000, completion: 1000, used: 100000, size: 128000, auto: true, auto_at: 0.75, estimated: true,
  compacted: { at: 1, before: 120000, after: 9000 } });
ok(ms.label === "~100k / 128k · 78 %" && ms.level === "high" && ms.title.includes("120k → 9.0k tokens")
   && ms.title.includes("estimated"), "estimated, past the threshold, and when it was compacted");
ms = meterState({ prompt: 5100, completion: 20, used: 5120, size: null, auto: true, auto_at: 0.75 });
ok(ms.label === "5.1k tokens" && ms.pct === null && ms.title.includes("Context size unknown")
   && ms.title.includes("off (the size is unknown)"), "an unknown size: only the tokens, no automatic compaction");
ms = meterState({ prompt: 8150, completion: 40, used: 8190, size: 8192, auto: true, auto_at: 0.75, cut: true,
  failed: "the summary came back empty" });
ok(ms.level === "warn" && ms.cut && ms.title.includes("cutting this conversation") && ms.failed, "a cut and a failed compaction");
ok(meterState({ tier: "free" }).show && meterState({ tier: "free" }).label === "0 tokens" && !meterState(null).show
   && kTokens(950) === "0.9k" && kTokens(12345) === "12k", "nothing sent yet, and the token numbers");

// the ring: the share used, its words beside it when there is room, every number in the tooltip
const C = 2 * Math.PI * RING_R;
ms = meterState({ prompt: 22000, completion: 300, used: 22300, size: 256000, auto: true, auto_at: 0.75 });
ok(ms.short === "9 %" && ms.title.split("\n")[0] === "22k / 256k · 9 %" && ringSvg(ms).includes(
  `stroke-dasharray="${(0.09 * C).toFixed(2)} ${C.toFixed(2)}"`), "the ring fills with the share, the numbers in the tooltip");
ms = meterState({ prompt: 5100, completion: 20, used: 5120, size: null, auto: true, estimated: true });
ok(ms.short === "~5.1k" && !ringSvg(ms).includes("ring-fill") && ringSvg(ms).includes("ring-track")
   && ms.title.startsWith("~5.1k tokens"), "an unknown size: an empty ring, the tokens beside and in the tooltip");
ok(ringSvg(meterState({ used: 100, size: 200000 })).includes(`stroke-dasharray="${(0.03 * C).toFixed(2)} `),
   "a sliver still shows when almost nothing is used");
ms = meterState({ used: 250000, size: 256000, cut: true, auto: true, auto_at: 0.75 });
ok(ms.level === "warn" && ms.short === "98 %", "the truncation warning colours the ring");
// the Compact popover follows the outcome
const was = { compactedAt: 10, failedAt: null };
ok(popoverState(was, { queued: true }).text === "Queued: it runs when the current turn ends."
   && !popoverState(was, { queued: true }).done, "queued behind the running turn");
ok(popoverState(was, { compacting: true }).text === "Compacting…"
   && popoverState(was, { compacted: { at: 10, before: 100000, after: 12000 } }).text === "Compacting…",
   "running, or nothing new yet");
let ps = popoverState(was, { compacted: { at: 20, before: 100000, after: 12000, after_estimated: true } });
ok(ps.done && ps.ok && ps.text === "Compacted: 100k → ~12k tokens." && ps.closeMs > 0, "done: the numbers, then it closes");
ps = popoverState(was, { failed: "the summary came back empty", failed_at: 30, failed_line: true });
ok(ps.done && !ps.ok && ps.text === "Not compacted: the summary came back empty — see the line at the end of the chat.",
   "failed: the reason, and the line in the chat");
// how a result will be judged, and how it was
c = cardState(task("awaiting", [{ ...prop(1, "awaiting", { plan: "x" }), decl: { ...decl, acceptance: ["one mask per state"],
  reproduces: [{ what: "the FSC", reference: "fsc.txt" }] } }]));
ok(c.judgedBy.length === 2 && c.judgedBy[0] === "one mask per state" && c.judgedBy[1] === "it matches the FSC as hax "
   + "reports it (fsc.txt)", "the plan card says how the result will be judged");
const judged = looped("succeeded", { result: ["masks: 3 files"], accepted: { by: "assistant", summary: "ok",
  not_verified: ["it covers the molecule"] }, judged: [{ point: "one mask per state", verdict: "met", evidence: "snippet 2: 3" },
  { point: "it covers the molecule", verdict: "cannot_tell", evidence: "no outline" }],
  relapsed: ["attempt 2 now meets what attempt 1 failed (…)"], unseen_figures: ["fsc.png"] });
const rl = resultLines(judged);
ok(rl.checks.map((x) => x.text).join(" | ") === "✓ met — one mask per state | ? cannot tell — it covers the molecule"
   && rl.checks[0].evidence === "snippet 2: 3" && rl.flags.length === 1
   && rl.notes.includes("fsc.png: figure not looked at by a vision model")
   && rl.notes.includes("Not verified: it covers the molecule"), "the result's verdicts, flags and what was not verified");
ok(resultLines(looped("succeeded", { result: ["x"], accepted: { by: "user", open_points: ["a"] } })).notes[0]
   === "Accepted with points open: a", "the user's accept keeps the open points");

console.log(failed ? `${failed} check(s) failed` : "all checks passed");
process.exit(failed ? 1 : 0);
