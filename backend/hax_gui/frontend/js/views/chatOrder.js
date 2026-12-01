// Where a turn's reply goes in a chat's history (no DOM here, so it is checked in node). Messages the server posts
// while a turn streams (a script card, a job line) are anchored after that turn's reply (their `after` counts it),
// so the reply is put before them, never after: what the chat shows, and what it saves, keeps them last.
export function placeReply(history, reply) {
  const own = history.filter((m) => !m.posted).length;     // the chat's own messages before the reply
  let at = history.length;
  while (at > 0 && history[at - 1].posted && (history[at - 1].after ?? 0) > own) at--;
  history.splice(at, 0, reply);
  return at;
}
