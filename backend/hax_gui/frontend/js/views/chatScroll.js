// Where the chat scrolls when the server changes what it shows (a step, a card, a job line) and not the user: to the
// end only when the user already was there, else so that the element at the top of the view stays where it was.
// Pure (no DOM here, so it is checked in node): the view measures, these decide.
export const AT_END_PX = 24;
export const atEnd = (box, px = AT_END_PX) => box.scrollHeight - box.scrollTop - box.clientHeight < px;

// before: {scrollTop, atEnd, anchorRel} measured before the change (anchorRel: the top element's offset from the
// view's top, null without one); now: {scrollHeight, clientHeight, anchorRel} measured after it, at the old
// scrollTop; sent: the user sent this change (a message, a command), which always shows the end. Returns the
// scrollTop to set.
export function keptScroll(before, now, sent = false) {
  const max = Math.max(0, now.scrollHeight - now.clientHeight);
  if (sent || before.atEnd) return max;
  const top = before.anchorRel == null || now.anchorRel == null ? before.scrollTop
    : before.scrollTop + (now.anchorRel - before.anchorRel);
  return Math.min(max, Math.max(0, top));
}

// A working block's own steps list: at its end when it was at its end (or is new), else where the user left it.
export function keptInner(before, now) {
  const max = Math.max(0, now.scrollHeight - now.clientHeight);
  return !before || before.atEnd ? max : Math.min(max, before.scrollTop);
}
