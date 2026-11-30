// Which output a wire takes from a custom program that has several of the same kind (e.g. even and odd
// particles). Pure (no DOM), so the canvas logic is checked in node.

// The names of a catalog entry's outputs of `kind`, in declaration order ([] for a hax program).
export function outputsOfKind(entry, kind) {
  return ((entry && entry.outputs) || []).filter((o) => o.type === kind).map((o) => o.name);
}

// The output a new wire takes: the only one, or the first of several (the user can change it); none for hax.
export function defaultOutput(entry, kind) {
  const outs = outputsOfKind(entry, kind);
  return outs.length ? outs[0] : null;
}

// Whether the user should be offered a choice for this wire.
export function needsChoice(entry, kind) {
  return outputsOfKind(entry, kind).length > 1;
}

// The input row's label: the field, how many wires feed a multi-valued one, and the custom output it reads.
export function inputLabel(field, wired, multi) {
  const named = wired.filter((e) => e.output).map((e) => e.output);
  return field + (multi && wired.length ? ` ×${wired.length}` : "") + (named.length ? ` ← ${named.join(", ")}` : "");
}
