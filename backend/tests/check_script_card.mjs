// Logic check of the custom-script approval card (frontend/js/views/scriptCardState.js) and of which output a
// canvas wire takes from a custom program (frontend/js/views/customPorts.js), in node:
//   node backend/tests/check_script_card.mjs        (exits 1 on a failed check)
// States, the buttons each offers, the revisions a per-task approval still covers, and that a chat's cards
// come from its posted messages (so they survive switching chats and reloading).
import { cardState, scriptTaskIds, kindLabel, gpuChoice, NO_GPU, isCardStub } from "../hax_gui/frontend/js/views/scriptCardState.js";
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

console.log(failed ? `${failed} check(s) failed` : "all checks passed");
process.exit(failed ? 1 : 0);
