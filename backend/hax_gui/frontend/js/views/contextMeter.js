// The chat's context meter (no DOM here, so it is checked in node): what the model sees in the chat, against the
// size of its context, and when it compacts by itself.
export const kTokens = (n) => (n == null ? "?" : n < 10000 ? `${(n / 1000).toFixed(1)}k` : `${Math.round(n / 1000)}k`);

const when = (t) => (t ? new Date(t * 1000).toLocaleString() : "");

export function meterState(m) {
  if (!m || (m.used == null && m.prompt == null)) return { show: Boolean(m && m.tier === "free"), label: "0 tokens",
    pct: null, level: "ok", title: "Nothing sent to the model in this chat yet." };
  const used = m.used != null ? m.used : m.prompt;
  const est = m.estimated ? "~" : "";
  const size = m.size || null;
  const pct = size ? Math.min(100, Math.round((100 * used) / size)) : null;
  const autoOn = Boolean(m.auto && size);
  const level = m.cut ? "warn" : size && used >= (m.auto_at || 0.75) * size ? "high" : "ok";
  const label = size ? `${est}${kTokens(used)} / ${kTokens(size)} · ${pct} %` : `${est}${kTokens(used)} tokens`;
  const lines = [
    `What the model sees in this chat: the system prompt and tools, the conversation, and its last reply — `
      + `${kTokens(m.prompt)} sent + ${kTokens(m.completion || 0)} replied in the last request`
      + (m.estimated ? " (estimated: the model server did not say)" : "") + ".",
    size ? `Context size ${kTokens(size)} tokens (${m.size_source || "detected"}).`
      : "Context size unknown: set it in Settings → Assistant → Context.",
    autoOn ? `Compacts by itself above ${Math.round((m.auto_at || 0.75) * 100)} %.`
      : "Automatic compaction is off" + (m.auto && !size ? " (the size is unknown)." : "."),
    m.compacted ? `Last compacted ${when(m.compacted.at)}: ${kTokens(m.compacted.before)} → ${kTokens(m.compacted.after)} tokens.`
      : "Not compacted yet.",
    m.cut ? "⚠ The model server is cutting this conversation: raise its context length, or compact." : null,
    m.failed ? `The last compaction did not happen: ${m.failed}.` : null,
    "Click to compact it.",
  ].filter(Boolean);
  return { show: true, label, pct, level, title: lines.join("\n"), failed: m.failed || null, cut: Boolean(m.cut) };
}
