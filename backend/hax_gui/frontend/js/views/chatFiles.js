// Files attached to a chat message: chips in the composer (before sending) and under a sent message.
// A sent message keeps only references (the stored name, size, kind); images get a thumbnail.
import { h } from "../h.js";
import { icon } from "../icons.js";
import { api } from "../api.js";

export const MAX_FILES = 8;                      // per message (the server caps it too)
export const MAX_FILE_BYTES = 20 * 1024 * 1024;  // per file
export const PRIVACY = "Attached files are sent to the model provider: text excerpts, and images when the model sees images.";
export const NO_PROJECT = "This chat has no project: the assistant can read these files, but scripts cannot use them.";
export const NOT_SHOWN = "This model cannot see images: they are attached but not shown to it (it gets their name and size).";
const KINDS = [[/\.(txt|md|log|json|ya?ml|py|sh|cfg|ini|toml)$/i, "text"], [/\.(csv|tsv|star|xmd)$/i, "table"],
  [/\.(png|jpe?g|gif|webp|bmp|tiff?)$/i, "image"], [/\.(mrc|map)$/i, "map"], [/\.mrcs$/i, "particle stack"],
  [/\.pdf$/i, "PDF"]];
const SHOWABLE = /\.(png|jpe?g|gif|webp|bmp)$/i;  // what a browser draws as a thumbnail

export const fileKind = (name) => (KINDS.find(([re]) => re.test(name || "")) || [null, "file"])[1];
export const isImage = (name) => fileKind(name) === "image";
export const showable = (name) => SHOWABLE.test(name || "");

export function humanSize(n) {
  if (n >= 1024 * 1024) return `${(n / 1024 / 1024).toFixed(1)} MB`;
  if (n >= 1024) return `${(n / 1024).toFixed(1)} KB`;
  return `${n} B`;
}

// Why a picked file cannot be attached, or null.
export function refusal(file, count) {
  if (count >= MAX_FILES) return `At most ${MAX_FILES} files per message: ${file.name} was not added.`;
  if (file.size > MAX_FILE_BYTES) return `${file.name} is larger than 20 MB, so it was not added.`;
  if (!file.size && !file.type && !/\.[^./]+$/.test(file.name)) return `${file.name} looks like a folder: attach the files in it.`;
  return null;
}

const thumbs = new Map();          // "chat/stored name" -> object URL, for the page's life
export function rememberThumb(chatId, id, url) { if (url) thumbs.set(`${chatId}/${id}`, url); }
function storedThumb(chatId, ref) {
  const key = `${chatId}/${ref.id}`;
  const img = h("img", { class: "chat-file-thumb", alt: "" });
  if (thumbs.has(key)) img.src = thumbs.get(key);
  else {
    api.chatAttachmentImage(chatId, ref.id)
      .then((b) => { const u = URL.createObjectURL(b); thumbs.set(key, u); img.src = u; })
      .catch(() => img.replaceWith(icon("image", 14)));
  }
  return img;
}

// A chip: a thumbnail (images) or an icon, the name and the size; `onRemove` adds the remove button.
export function fileChip(ref, { chatId = null, url = null, onRemove = null, warn = null } = {}) {
  const thumb = url ? h("img", { class: "chat-file-thumb", src: url, alt: "" })
    : chatId && showable(ref.name) ? storedThumb(chatId, ref)
    : icon(isImage(ref.name) ? "image" : "file", 14);
  return h("div", { class: "chat-file-chip" + (warn ? " warn" : ""), title: warn || `${ref.name} · ${fileKind(ref.name)}` },
    thumb,
    h("span", { class: "chat-file-name" }, ref.name),
    h("span", { class: "chat-file-size" }, humanSize(ref.size || 0)),
    onRemove ? h("button", { class: "chat-item-btn", title: "Remove (it is not sent)", "aria-label": `Remove ${ref.name}`,
      onclick: onRemove }, icon("x", 13)) : null);
}
