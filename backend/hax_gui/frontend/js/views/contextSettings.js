// Settings → Assistant → Context: the size of the model's context (what the model server tells, or the user's own
// number), and whether a chat's conversation compacts by itself when it fills. The user's route only.
import { h, clear } from "../h.js";
import { api } from "../api.js";
import { errText } from "../toast.js";
import { kTokens } from "./contextMeter.js";

export function ContextBlock() {
  const root = h("div", { style: { marginTop: "26px" } });
  let s = null, msg = null;
  api.contextSettings().then((x) => { s = x; render(); }).catch(() => clear(root));
  return root;

  async function put(body) {
    try { s = await api.putContextSettings(body); msg = null; } catch (e) { msg = errText(e); }
    render();
  }
  function render() {
    clear(root);
    const det = s.detected || {};
    const told = det.in_force || det.max;
    root.append(
      h("h3", { class: "section" }, "Context"),
      h("div", { class: "field-help", style: { marginBottom: "10px" } }, "Each chat keeps one continuous conversation for "
        + "the model (its messages, tool calls and results). The meter next to the model name in a chat shows how full "
        + "it is; clicking it compacts it."),
      h("label", { class: "row", style: { gap: "8px", alignItems: "center", flexWrap: "wrap" } },
        h("span", null, `Context size of ${s.model} (tokens)`),
        h("input", { class: "input", type: "number", min: 1024, step: 1024, style: { width: "120px" },
          value: s.size || "", placeholder: told ? String(told) : "unknown",
          onchange: (e) => put({ size: Number(e.target.value) || 0 }) })),
      h("div", { class: "field-help" }, told
        ? `The model server tells ${kTokens(told)} tokens${det.in_force && det.max && det.in_force !== det.max
          ? ` in force (the model's maximum is ${kTokens(det.max)})` : ""} (${det.source}). Leave it empty to use that; a `
          + "number here is sent to Ollama with each request."
        : "The model server does not tell its context size: give it here, or the meter shows only the tokens used and "
          + "nothing compacts by itself."),
      !s.size && String(det.source || "").startsWith("Ollama") && det.max && det.in_force && det.max > det.in_force
        ? h("div", { class: "asst-status warn" }, `This model can hold ${kTokens(det.max)} tokens, but Ollama runs it `
          + `with ${kTokens(det.in_force)} (its num_ctx), and every request already carries several thousand tokens of `
          + "instructions and tools: a larger size here gives long tasks room before a compaction.") : null,
      h("label", { class: "row", style: { gap: "8px", alignItems: "center", marginTop: "10px", flexWrap: "wrap" } },
        h("input", { type: "checkbox", checked: s.context_auto || null, onchange: (e) => put({ auto: e.target.checked }) }),
        h("span", null, "Compact a chat's conversation by itself when a request fills more than"),
        h("input", { class: "input", type: "number", min: 30, max: 95, style: { width: "70px" },
          value: Math.round(s.context_auto_at * 100), onchange: (e) => put({ auto_at: Number(e.target.value) / 100 }) }),
        h("span", null, "% of the context")),
      msg ? h("div", { class: "asst-status err" }, msg) : null);
  }
}
