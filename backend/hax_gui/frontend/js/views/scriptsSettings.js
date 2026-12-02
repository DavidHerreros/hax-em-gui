// Settings → Assistant → Scripts: may the assistant create scripts and run commands, may they use the network,
// and how approval works. Only these switches change it; the assistant cannot. The server refuses to switch it
// on where the sandbox is unavailable, and asks for an acknowledgement when this machine lacks some protections.
import { h, clear, append } from "../h.js";
import { api } from "../api.js";
import { errText } from "../toast.js";
import { openFilePicker } from "./filePicker.js";
import { scratchLine, clearedLine } from "./scriptCardState.js";

export function ScriptsBlock() {
  const root = h("div", { id: "setting-scripts", style: { marginTop: "22px" } });
  let s = null, ack = false, msg = null, tools = [];
  api.scriptsStatus().then((x) => { s = x; render(); }).catch(() => clear(root));
  const loadTools = () => api.customTools().then((x) => { tools = x; if (s) render(); }).catch(() => {});
  loadTools();
  return root;

  async function put(body) {
    try { s = await api.putScripts(body); msg = null; ack = false; }
    catch (e) { msg = errText(e); }
    render();
  }
  async function folders(call) {
    try { s = await call; msg = null; } catch (e) { msg = errText(e); }
    render();
  }
  function toggle(label, checked, disabled, onchange) {
    return h("label", { class: "row", style: { gap: "8px", alignItems: "center", opacity: disabled ? 0.55 : 1 } },
      h("input", { type: "checkbox", checked: checked || null, disabled: disabled || null,
        onchange: (e) => onchange(e.target.checked) }), h("span", null, label));
  }
  function render() {
    clear(root);
    const sb = s.sandbox || {};
    const missing = sb.missing || [];
    append(root, [
      h("h3", { class: "section", style: { fontSize: "15px" } }, "Scripts"),
      h("p", { class: "field-help", style: { margin: "0 0 10px" } },
        "When hax lacks something, the assistant can write a Python script or a shell command for it. You approve "
        + "each one on a card in the chat; it runs as a job in a sandbox that reads only the project and its inputs "
        + "and writes only its own job folder, and it becomes a program of the project."),
      toggle("The assistant may create scripts and run commands", s.scripts_enabled, !sb.available, (on) => {
        if (on && missing.length && !ack) { msg = "Tick the box below to accept the missing protections first."; render(); return; }
        put({ enabled: on, acknowledge_missing: ack });
      }),
      !sb.available ? h("div", { class: "asst-status err" }, `Not available here: ${sb.reason}`) : null,
      sb.available && missing.length && !s.scripts_enabled ? h("div", { class: "asst-status warn" },
        h("div", null, "This machine cannot apply every protection:"),
        ...missing.map((m) => h("div", null, "• " + m)),
        toggle("I accept these and want to switch scripts on anyway", ack, false, (v) => { ack = v; render(); })) : null,
      s.scripts_enabled ? h("div", { style: { marginLeft: "24px", marginTop: "8px" } },
        toggle("Scripts may use the network", s.scripts_network, false, (on) => put({ network: on })),
        toggle("Remove failed attempts automatically once a later attempt works (tasks from before one job per task)",
          s.scripts_tidy_failed, false, (on) => put({ tidy_failed: on })),
        h("div", { class: "field-help" }, "Only a task's own failed run folders, checked one by one; their error logs "
          + "stay on its card, and the stored versions of the script are kept."),
        toggle("Remove a script task's scratch files when it ends", s.scripts_scratch_cleanup, false,
          (on) => put({ scratch_cleanup: on })),
        h("div", { class: "row", style: { gap: "8px", alignItems: "center", flexWrap: "wrap" } },
          h("span", { class: "field-help" }, scratchLine(s.scratch)),
          h("button", { class: "btn small secondary", onclick: async (e) => {
            e.currentTarget.disabled = true;
            try { const r = await api.clearScratch(); s = { ...s, scratch: r.scratch, cleared: clearedLine(r) }; msg = null; }
            catch (err) { msg = errText(err); }
            render();
          } }, "Clear scratch of finished tasks"),
          s.cleared ? h("span", { class: "field-help" }, s.cleared) : null),
        h("div", { class: "row", style: { gap: "8px", alignItems: "center", marginTop: "10px", flexWrap: "wrap" } },
          h("span", null, "After your approval the assistant keeps fixing a script in its one job for up to"),
          h("input", { class: "input", type: "number", min: s.budget_range.scripts_budget_minutes[0],
            max: s.budget_range.scripts_budget_minutes[1], value: s.scripts_budget_minutes, style: { width: "80px" },
            onchange: (e) => put({ budget_minutes: Number(e.target.value) }) }),
          h("span", null, "minutes of run time and"),
          h("input", { class: "input", type: "number", min: s.budget_range.scripts_budget_turns[0],
            max: s.budget_range.scripts_budget_turns[1], value: s.scripts_budget_turns, style: { width: "80px" },
            onchange: (e) => put({ budget_turns: Number(e.target.value) }) }),
          h("span", null, "revisions; then it stops and reports, and you can resume it on the card.")),
        h("div", { class: "field-help" }, s.network_warning),
        h("div", { class: "row", style: { gap: "8px", alignItems: "center", marginTop: "10px" } },
          h("span", null, "Approval"),
          h("select", { class: "input", style: { width: "auto" }, onchange: (e) => put({ approval: e.target.value }) },
            h("option", { value: "task", selected: s.scripts_approval === "task" || null },
              "per task (one click covers every version with the same inputs, outputs, network, GPU and limits)"),
            h("option", { value: "execution", selected: s.scripts_approval === "execution" || null },
              "per version (every new version asks; the assistant cannot try code in snippets)"))),
        s.scripts_allow_degraded ? h("div", { class: "asst-status warn" },
          "Switched on with protections missing on this machine (you accepted them).") : null) : null,
      sb.gpu ? h("div", { class: "field-help", style: { marginTop: "8px" } }, `GPU: ${sb.gpu}`) : null,
      sb.available ? h("details", { style: { marginTop: "10px" } }, h("summary", { class: "muted" }, "What the sandbox enforces here"),
        h("pre", { class: "chat-code" }, sb.text || "")) : null,
      h("h4", { class: "section", style: { fontSize: "14px", marginTop: "14px" } }, "Data folders scripts may read"),
      h("p", { class: "field-help", style: { margin: "0 0 6px" } },
        "Scripts, built-in operations and saved tools the assistant launches may read the project, the data its jobs "
        + "already use, and these folders; any other path it gives them is refused. Your own launches are not limited."),
      ...(s.scripts_data_folders || []).map((f) => h("div", { class: "row", style: { gap: "8px", alignItems: "center" } },
        h("span", { class: "mono small" }, f),
        h("button", { class: "btn small", style: { marginLeft: "auto" }, onclick: () => folders(api.removeDataFolder(f)) }, "Remove"))),
      h("button", { class: "btn small", onclick: () => openFilePicker("directory", (p) => folders(api.addDataFolder(p))) },
        "Add folder"),
      h("h4", { class: "section", style: { fontSize: "14px", marginTop: "14px" } }, "Saved tools"),
      h("p", { class: "field-help", style: { margin: "0 0 6px" } },
        "Approved custom programs you saved with “Save as tool” on their job's page. They are listed in every project "
        + "while scripts are on. Hiding one keeps it, and the jobs that used it."),
      ...(tools.length ? tools.map((t) => h("div", { class: "row", style: { gap: "8px", alignItems: "center", opacity: t.hidden ? 0.6 : 1 } },
        h("span", null, t.title), h("span", { class: "mono small muted" }, t.name),
        h("span", { class: "muted small" }, `from ${t.source || "?"} · saved ${(t.saved || "").slice(0, 10)}`),
        h("button", { class: "btn small", style: { marginLeft: "auto" },
          onclick: () => api.hideCustomTool(t.slug, !t.hidden).then(loadTools).catch((e) => { msg = errText(e); render(); }) },
          t.hidden ? "Show" : "Hide"))) : [h("p", { class: "muted small" }, "None yet.")]),
      msg ? h("div", { class: "asst-status err" }, msg) : null]);
  }
}
