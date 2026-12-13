"use strict";
/* s-translator's web app, the browser's side: the chapter list and its settings, adding chapters (uploads, the PC's
   folders), a chapter's pages and messages, the page viewer and Edit text. It asks the server (web.py) for the
   list every second while something runs and shows what comes back; every change is a request, and its answer is
   the list as it is then. Nothing here is built from text as HTML: names and page text only ever become text. */
(() => {
const GLYPHS = {  // the desktop app's line icons (gui_look.GLYPHS) and a few more; true: filled
  "file-add": ["M14 3H7a2 2 0 0 0-2 2v14a2 2 0 0 0 2 2h10a2 2 0 0 0 2-2V8zM14 3v5h5M12 11v7M8.5 14.5h7"],
  folder: ["M3 7a2 2 0 0 1 2-2h4l2 2h8a2 2 0 0 1 2 2v8a2 2 0 0 1-2 2H5a2 2 0 0 1-2-2z"],
  file: ["M14 3H7a2 2 0 0 0-2 2v14a2 2 0 0 0 2 2h10a2 2 0 0 0 2-2V8zM14 3v5h5"],
  stop: ["M7 6h10a1 1 0 0 1 1 1v10a1 1 0 0 1-1 1H7a1 1 0 0 1-1-1V7a1 1 0 0 1 1-1z", true],
  again: ["M20 11a8 8 0 1 0-2.3 5.7M20 4.5V11h-6.5"],
  x: ["M6 6l12 12M18 6L6 18"],
  check: ["M5 12.5l4.5 4.5L19 7.5"],
  clear: ["M4 7h16M9 7V4.5h6V7M6.5 7l1 13h9l1-13"],
  messages: ["M5 7h14M5 12h14M5 17h9"],
  pages: ["M5 4h5a1 1 0 0 1 1 1v8a1 1 0 0 1-1 1H5a1 1 0 0 1-1-1V5a1 1 0 0 1 1-1zM14 4h5a1 1 0 0 1 1 1v8a1 1 0 0 1-1 1h-5a1 1 0 0 1-1-1V5a1 1 0 0 1 1-1zM4 18h16M4 21h10"],
  follow: ["M12 3v3M12 18v3M3 12h3M18 12h3M12 7.5a4.5 4.5 0 1 1 0 9a4.5 4.5 0 1 1 0-9z"],
  up: ["M6 15l6-6 6 6"], down: ["M6 9l6 6 6-6"], left: ["M15 6l-6 6 6 6"], right: ["M9 6l6 6-6 6"],
  edit: ["M4 20h4L19 9l-4-4L4 16zM13.5 6.5l4 4"],
  side: ["M5 5h5a1 1 0 0 1 1 1v12a1 1 0 0 1-1 1H5a1 1 0 0 1-1-1V6a1 1 0 0 1 1-1zM14 5h5a1 1 0 0 1 1 1v12a1 1 0 0 1-1 1h-5a1 1 0 0 1-1-1V6a1 1 0 0 1 1-1z"],
  fit: ["M4 9V4h5M20 9V4h-5M4 15v5h5M20 15v5h-5"],
  undo: ["M9 14L4 9l5-5M4 9h10.5a5.5 5.5 0 0 1 0 11H11"],
  plus: ["M12 5v14M5 12h14"],
  more: ["M5 12h.01M12 12h.01M19 12h.01"],
  sliders: ["M4 7h9M17 7h3M4 17h3M11 17h9M15 4.5v5M9 14.5v5"],
  download: ["M12 4v11M7 10.5l5 5 5-5M5 20h14"],
  upload: ["M12 16V5M7 9.5l5-5 5 5M5 20h14"],
  images: ["M5 5h14a1 1 0 0 1 1 1v12a1 1 0 0 1-1 1H5a1 1 0 0 1-1-1V6a1 1 0 0 1 1-1zM4 16l4.5-4.5 4 4 3-3L20 17M9 9.5h.01"],
  pc: ["M4 5h16a1 1 0 0 1 1 1v9a1 1 0 0 1-1 1H4a1 1 0 0 1-1-1V6a1 1 0 0 1 1-1zM9 20h6M12 16v4"],
  out: ["M10 5H6a1 1 0 0 0-1 1v12a1 1 0 0 0 1 1h4M15 8l4 4-4 4M19 12H10"],
};
const STAGES = ["original", "erased", "translated"];
const STAGE_TEXT = {original: "Original", erased: "Erased", translated: "Translated"};
const STEPS = ["Read", "Erase", "Translate", "Letter"];
const VIEW_WIDTHS = [800, 1200, 1600, 2400];
const ARCHIVE = /\.(cbz|zip)$/i, PICTURE = /\.(jpe?g|png|webp|bmp)$/i;

// --- small things
function h(tag, props, ...kids) {
  const el = document.createElement(tag);
  for (const [k, v] of Object.entries(props || {})) {
    if (v == null || v === false) continue;
    if (k === "class") el.className = v;
    else if (k === "text") el.textContent = v;
    else if (k.startsWith("on")) el.addEventListener(k.slice(2), v);
    else if (k in el && !k.startsWith("aria")) el[k] = v;
    else el.setAttribute(k, v === true ? "" : v);
  }
  for (const kid of kids.flat()) if (kid != null && kid !== false && kid !== "") el.append(kid);
  return el;
}
function icon(name) {
  const [d, solid] = GLYPHS[name];
  const svg = document.createElementNS("http://www.w3.org/2000/svg", "svg");
  svg.setAttribute("viewBox", "0 0 24 24");
  svg.setAttribute("class", solid ? "ic solid" : "ic");
  svg.setAttribute("aria-hidden", "true");
  const p = document.createElementNS("http://www.w3.org/2000/svg", "path");
  p.setAttribute("d", d);
  svg.append(p);
  return svg;
}
function button(cls, ic, text, onclick, more) {
  return h("button", {class: cls, type: "button", onclick, ...(more || {})}, ic && icon(ic), text);
}
function iconButton(ic, label, onclick, cls) {
  return h("button", {class: cls || "iconbtn", type: "button", onclick, title: label, "aria-label": label}, icon(ic));
}
function set(el, text) {
  if (el.textContent !== text) el.textContent = text;
}
function show(el, on) {
  if (el.hidden === !!on) el.hidden = !on;
}
function plural(n, one, many) {
  return `${n} ${n === 1 ? one : many || one + "s"}`;
}
function timeLeft(s) {
  return s < 45 ? "less than a minute left" : `about ${Math.max(1, Math.round(s / 60))} min left`;
}
function megabytes(n) {
  return n < 1048576 ? `${Math.max(1, Math.round(n / 1024))} KB` : `${(n / 1048576).toFixed(n < 104857600 ? 1 : 0)} MB`;
}
function stored(key, value) {  // the browser's own memory (drafts, the page last read); it may be switched off
  try {
    if (value === undefined) return JSON.parse(localStorage.getItem(key) || "null");
    localStorage.setItem(key, JSON.stringify(value));
  } catch (e) { /* (private browsing: kept for this visit only) */ }
  return null;
}
function toast(text, bad) {
  const t = h("div", {class: bad ? "toast bad" : "toast", text, onclick: () => t.remove()});
  const box = document.getElementById("toasts");
  while (box.childElementCount > 1) box.firstChild.remove();  // (two at most: they lie over the page)
  box.append(t);
  setTimeout(() => t.remove(), bad ? 9000 : 6000);
}
class Quiet extends Error {}  // (already told, or nothing to tell)
function tell(e) {
  if (!(e instanceof Quiet)) toast(e.message || String(e), true);
}
function doing(fn) {  // a click's work: what goes wrong is said
  return (...a) => Promise.resolve().then(() => fn(...a)).catch(tell);
}
function once(fn) {  // ...and a second click while the first is still at work does nothing
  let busy = false;
  return async (...a) => {
    if (busy) return;
    busy = true;
    try {
      await fn(...a);
    } finally {
      busy = false;
    }
  };
}

// --- the server
const app = {state: null, route: {name: "list"}, pages: null, log: null, signedOut: false, started: false,
  polling: false, timer: null, upload: null, fullLog: false, offline: false, login: null};
async function api(method, path, body, patience) {
  const stop = new AbortController();  // (an answer that never comes is given up: the asking goes on)
  const timer = setTimeout(() => stop.abort(), patience || 30000);
  const opt = {method, headers: {"X-S-Translator": "1"}, credentials: "same-origin", cache: "no-store",
    signal: stop.signal};
  if (body !== undefined) {
    opt.headers["Content-Type"] = "application/json";
    opt.body = JSON.stringify(body);
  }
  let r, data = null;
  try {
    r = await fetch(path, opt);
    try {
      data = await r.json();
    } catch (e) {
      if (stop.signal.aborted) throw e;  // (else no JSON: the status says it)
    }
  } catch (e) {
    throw new Error("The PC doesn't answer (is s-translator-web still running?)");
  } finally {
    clearTimeout(timer);
  }
  if (r.status === 401) {
    signIn();
    throw new Quiet();
  }
  if (!r.ok) {
    const err = new Error((data && data.error) || `The PC answered ${r.status}`);
    err.wait = data && data.wait;
    throw err;
  }
  if (data && data.messages && data.messages.length) toast(data.messages.join("\n"));
  if (data && data.state && data.state.chapters) setState(data.state);  // (a change's answer: the list as it is now)
  return data;
}
function busy() {
  const s = app.state;
  return !!(s && (s.current || s.active)) || app.route.name !== "list";
}
async function poll() {
  if (app.polling) return;
  app.polling = true;
  if (!document.hidden && !app.signedOut) {
    try {
      setState(await api("GET", "/api/state"));
      offline(false);
      if (!app.started) {  // the first answer: the screen the address names
        app.started = true;
        route();
      } else if (app.route.id) {
        await loadChapter().catch(() => {});
      }
    } catch (e) {
      if (!(e instanceof Quiet)) offline(true);
    }
  }
  app.polling = false;
  clearTimeout(app.timer);
  app.timer = setTimeout(poll, busy() ? 1000 : 3000);
}
function offline(on) {
  if (app.offline === on) return;
  app.offline = on;
  show(ui.offline, on);
}

// --- the address: a screen is the address's # part, a sheet an entry of the history without one
let depth = (history.state && history.state.i) || 0;
const sheets = [];
let closing = null, closed = null;
function go(hash) {
  depth += 1;
  history.pushState({i: depth}, "", hash);
  route();
}
function swap(hash) {
  try {
    history.replaceState({i: depth}, "", hash);
  } catch (e) { /* (a browser allows only so many a minute: a key held down) */ }
  route();
}
function back(parent) {
  if (depth > 0) history.back();
  else swap(parent);
}
function codeInAddress() {  // the address the PC shows (and its QR code) holds the access code: it leaves it at once
  const m = /^#code=([A-Za-z0-9-]+)$/.exec(location.hash);
  if (m) history.replaceState(history.state, "", location.pathname);
  return m && m[1];
}
window.addEventListener("popstate", () => {
  const code = codeInAddress();
  if (code && app.login) app.login(code);
  depth = (history.state && history.state.i) || 0;
  while (sheets.length && sheets[sheets.length - 1].i > depth) {
    const s = sheets.pop();
    s.veil.remove();
    if (s.onclose) s.onclose();
  }
  if (closed) {
    const done = closed;
    closed = closing = null;
    done();
  }
  route();
});
function openSheet(sheet, onclose, firm) {
  // firm: a tap beside it doesn't close it (an upload in progress)
  depth += 1;
  history.pushState({i: depth, sheet: true}, "", location.hash || "#/");
  let down = null;  // (a tap beside the sheet closes it; a drag that started inside it, a text selection, doesn't)
  const veil = h("div", {class: "veil", onpointerdown: e => {
    down = e.target;
  }, onclick: e => {
    if (e.target === veil && down === veil && !firm) closeSheet();
  }}, sheet);
  document.getElementById("modals").append(veil);
  const mine = {i: depth, veil, onclose};
  sheets.push(mine);
  return mine;
}
function closeSheet(mine) {
  // Through the history, so the phone's Back does the same; resolves once it is gone. mine (what openSheet gave):
  // only if that sheet is still the one on top (it may have been closed by hand while its work was going on).
  const own = mine && mine.veil ? mine : null;
  if (!sheets.length || (own && sheets[sheets.length - 1] !== own)) return Promise.resolve();
  if (!closing) {
    closing = new Promise(done => {
      closed = done;
    });
    history.back();
  }
  return closing;
}
function sheet(title, body, footer, cls) {
  return h("div", {class: "sheet " + (cls || ""), role: "dialog", "aria-label": title},
    h("header", null, h("h2", {class: "grow", text: title}), iconButton("x", "Close", closeSheet, "iconbtn ghost")),
    h("div", {class: "scroll"}, body), footer && h("footer", null, footer));
}
function ask(title, lines, ok, danger) {  // a question; resolves true for its button
  return new Promise(done => {
    let yes = false;
    openSheet(h("div", {class: "sheet dialog", role: "alertdialog", "aria-label": title},
      h("div", {class: "scroll"}, h("h2", {text: title}), [].concat(lines).map(t => h("p", {text: t}))),
      h("footer", null, button("btn", null, "Cancel", closeSheet),
        button(danger ? "btn danger" : "btn filled", null, ok, () => {
          yes = true;
          closeSheet();
        }))), () => done(yes));
  });
}
function menu(title, items) {  // [[icon, text, action, {disabled, danger}] | null (a line)]
  openSheet(h("div", {class: "sheet", role: "menu", "aria-label": title},
    h("header", null, h("h2", {class: "grow ell", text: title}), iconButton("x", "Close", closeSheet, "iconbtn ghost")),
    h("div", {class: "menu"}, items.map(it => it === null ? h("hr") : h("button", {
      type: "button", role: "menuitem", class: it[3] && it[3].danger ? "danger" : "", disabled: !!(it[3] && it[3].disabled),
      onclick: doing(async () => {
        await closeSheet();
        await it[2]();
      })}, icon(it[0]), it[1])))));
}

// --- the page's frame: the list with its bars; the screens over it are made when they open
const ui = {};
function build() {
  const root = document.getElementById("app");
  ui.strip = h("div", {class: "strip only-narrow", hidden: true}, ui.stripName = h("span", {class: "grow ell muted"}),
    ui.stripBar = h("div", {class: "bar"}, h("i")), ui.stripPct = h("b"), ui.stripLeft = h("span", {class: "muted"}));
  ui.go = button("btn filled big", null, "Translate", doing(() => api("POST", "/api/start")));
  ui.halt = button("btn danger big", "stop", "Stop", doing(() => api("POST", "/api/stop")));
  ui.status = h("div", {class: "status"});
  ui.dock = h("div", {class: "dock"}, ui.status, ui.go, ui.halt);
  ui.offline = h("div", {class: "box bad offline", hidden: true,
    text: "The PC doesn't answer: is s-translator-web still running, and this device on the same network?"});
  document.body.append(ui.offline);  // (over whatever shows: the list, a chapter, the viewer)
  ui.notice = h("div", {class: "box bad notice", hidden: true}, ui.noticeText = h("span", {class: "grow"}),
    button("link", null, "OK", doing(() => api("POST", "/api/notice"))));
  ui.count = h("span", {class: "count"});
  ui.summary = h("span", {class: "summary muted small grow"});
  ui.clear = button("link", null, "Clear finished", doing(clearFinished));
  ui.head = h("div", {class: "head"}, h("h2", {text: "Chapters"}), ui.count, ui.summary, ui.clear);
  ui.cards = h("div", {class: "cards"});
  ui.empty = h("div", {class: "empty"}, h("img", {src: "/static/icon.svg", alt: ""}), h("h2", {text: "Add chapters"}),
    h("p", {class: "muted", text: "CBZ or ZIP files, or page images: images added together are one chapter."}),
    button("btn filled big", "plus", "Add chapters", openAdd),
    h("div", {class: "steps"}, ["Add one chapter or many", "Pick Fast or Quality in the settings",
      "Translate: read each one here, or download its translated .cbz"].map((t, i) =>
      h("div", null, h("b", {text: String(i + 1)}), h("span", {text: t})))));
  ui.settings = buildSettings();
  ui.side = h("aside", {class: "side"}, ui.settings.el);
  root.append(
    h("div", {class: "topwrap"},
      h("header", {class: "top"}, h("div", {class: "brand"}, h("img", {src: "/static/icon.svg", alt: ""}),
        h("span", {class: "ell", text: "s-translator"})),
        iconButton("sliders", "Settings", openSettings, "iconbtn only-narrow"),
        button("btn", "plus", "Add", openAdd, {title: "Add chapters"}), ui.dock),
      ui.strip),
    h("div", {class: "layout"}, ui.side,
      h("main", {class: "main"}, ui.notice, ui.head, ui.cards, ui.empty)));
  // files dropped on the window (a desktop browser) are uploaded as chosen ones are
  let over = 0;
  window.addEventListener("dragenter", e => {
    if (e.dataTransfer && [...e.dataTransfer.types].includes("Files") && !app.signedOut) {
      over += 1;
      document.body.classList.add("dropping");
    }
  });
  window.addEventListener("dragleave", () => {
    over = Math.max(0, over - 1);
    if (!over) document.body.classList.remove("dropping");
  });
  window.addEventListener("dragover", e => e.preventDefault());
  window.addEventListener("drop", e => {
    e.preventDefault();
    over = 0;
    document.body.classList.remove("dropping");
    if (e.dataTransfer && e.dataTransfer.files.length && !app.signedOut) chosen([...e.dataTransfer.files]).catch(tell);
  });
}

function setState(s) {
  app.state = s;
  document.getElementById("app").hidden = false;  // (shown with the first answer: never an empty list that isn't one)
  renderList();
  ui.settings.update(s);
  if (app.route.name !== "list") renderScreen();
}

// --- the list
const cards = new Map();
function renderList() {
  const s = app.state;
  const cur = s.chapters.find(c => c.id === s.current);
  const running = cur && cur.state === "running" && cur.started;
  show(ui.strip, !!running);
  if (running) {
    set(ui.stripName, cur.label);
    ui.stripBar.firstChild.style.setProperty("--p", `${Math.round(cur.frac * 100)}%`);
    set(ui.stripPct, `${Math.floor(cur.frac * 100)}%`);
    set(ui.stripLeft, cur.left != null ? `· ${timeLeft(cur.left)}` : "");
  }
  document.title = running ? `${Math.floor(cur.frac * 100)}% · ${cur.label} — s-translator`
    : cur ? `${cur.label} — s-translator` : "s-translator";
  show(ui.dock, s.chapters.length > 0);
  show(ui.go, !cur);
  show(ui.halt, !!cur);
  ui.go.disabled = !(s.waiting > 0 && !s.active);
  ui.halt.disabled = !(cur && cur.state === "running");
  set(ui.status, cur ? `Translating ${cur.label}` + (s.waiting ? ` · ${s.waiting} waiting` : "")
    : s.waiting ? `${plural(s.waiting, "chapter")} waiting · press Translate`
    : s.chapters.length ? "Nothing to translate" : "");
  show(ui.notice, !!s.notice);
  set(ui.noticeText, s.notice || "");
  show(ui.head, s.chapters.length > 0);
  show(ui.cards, s.chapters.length > 0);
  show(ui.empty, s.chapters.length === 0);
  set(ui.count, String(s.chapters.length));
  set(ui.summary, s.summary);
  show(ui.clear, s.finished > 0);
  let prev = null;
  const seen = new Set();
  for (const c of s.chapters) {
    let card = cards.get(c.id);
    if (!card) cards.set(c.id, card = makeCard(c.id));
    updateCard(card, c, s);
    const want = prev ? prev.nextSibling : ui.cards.firstChild;
    if (card.el !== want) ui.cards.insertBefore(card.el, want);
    prev = card.el;
    seen.add(c.id);
  }
  for (const [id, card] of cards) {
    if (!seen.has(id)) {
      card.el.remove();
      cards.delete(id);
    }
  }
  pruneDrafts(seen);
}
function chapter(id) {
  return app.state && app.state.chapters.find(c => c.id === id);
}
function act(id, key) {
  return api("POST", `/api/chapter/${id}/${key}`);
}
function badge() {
  const el = h("span", {class: "badge"}, h("i"), h("span"));
  el.update = b => {
    const cls = "badge " + b[0];
    if (el.className !== cls) el.className = cls;
    set(el.firstChild, b[1]);
    set(el.lastChild, b[2]);
  };
  return el;
}
function meter() {
  const cells = STEPS.map(name => {
    const n = h("b"), bar = h("div", {class: "bar"}, h("i"));
    return {n, bar, el: h("div", null, h("span", null, name, n), bar)};
  });
  const el = h("div", {class: "meter", hidden: true}, cells.map(c => c.el));
  el.update = (counts, live) => {
    show(el, !!counts);
    if (!counts) return;
    cells.forEach((c, i) => {
      set(c.n, `${counts[i + 1]}/${counts[0]}`);
      c.bar.className = live ? "bar" : "bar frozen";
      c.bar.firstChild.style.setProperty("--p", `${Math.min(100, 100 * counts[i + 1] / Math.max(1, counts[0]))}%`);
    });
  };
  return el;
}
function readAt(id) {  // the page last looked at in the viewer, to go on reading there
  const at = (stored("st-read") || {})[id];
  return `#/c/${id}/p/${at || 1}`;
}
function actions(id, cls) {
  // a chapter's own buttons, shown as its state allows: Read and Resume filled, the rest plain
  const a = {};
  a.read = button("btn filled", null, "Read", () => go(readAt(id)));
  a.resume = button("btn filled", null, "Resume", doing(() => act(id, "resume")));
  a.stop = button("btn danger", "stop", "Stop", doing(() => act(id, "stop")));
  a.log = button("btn", "messages", "Messages", () => go(`#/c/${id}/messages`));
  a.download = h("a", {class: "iconbtn", href: `/api/chapter/${id}/download`, download: "", title: "Download the English CBZ",
    "aria-label": "Download the English CBZ"}, icon("download"));
  a.more = iconButton("more", "More", () => chapterMenu(id), "iconbtn ghost more");
  a.el = h("div", {class: cls}, a.read, a.resume, a.stop, a.log, a.download);
  a.update = c => {
    const st = c.state, done = st === "done" || st === "exists";
    show(a.read, done && c.there);
    show(a.download, done && c.there);
    show(a.resume, st === "stopped" || st === "failed");
    set(a.resume, st === "failed" ? "Try again" : "Resume");
    show(a.stop, st === "running");
    show(a.log, st === "failed" || st === "refused");
    show(a.el, (done && c.there) || ["stopped", "failed", "running", "refused"].includes(st));
  };
  return a;
}
function makeCard(id) {
  const c = {};
  const open = () => go(`#/c/${id}`);
  c.cover = h("img", {class: "cover none", alt: "", onclick: open,
    onload: () => c.cover.classList.remove("none"), onerror: () => c.cover.removeAttribute("src")});
  c.cover.src = `/api/chapter/${id}/cover`;
  c.name = h("span", {class: "name"});
  c.badge = badge();
  c.chips = h("div", {class: "chips"});
  c.where = h("div", {class: "where"});
  c.meter = meter();
  c.bar = h("div", {class: "bar", hidden: true}, h("i"));
  c.detail = h("div", {class: "detail"});
  c.acts = actions(id, "acts");
  c.el = h("div", {class: "card"}, c.cover,
    h("div", {class: "body", onclick: open}, c.name, c.badge, c.chips, c.where, c.meter, c.bar, c.detail),
    c.acts.more, c.acts.el);
  return c;
}
function updateCard(card, c, s) {
  card.el.classList.toggle("current", c.id === s.current);
  set(card.name, c.label);
  card.badge.update(c.badge);
  const chips = c.chips.join("\u0001");
  if (card.chipsKey !== chips) {
    card.chipsKey = chips;
    card.chips.replaceChildren(...c.chips.map(t => h("span", {class: "chip", text: t})));
  }
  set(card.where, c.uploaded ? "" : `→ ${c.where}`);
  show(card.where, !c.uploaded);
  card.meter.update(c.counts, c.live);
  show(card.bar, c.bar);
  card.bar.className = c.live || c.state === "stopping" ? "bar" : "bar frozen";
  card.bar.firstChild.style.setProperty("--p", `${Math.round(c.frac * 100)}%`);
  set(card.detail, c.detail);
  show(card.detail, !!c.detail);
  card.acts.update(c);
}
function chapterMenu(id) {
  const c = chapter(id), s = app.state;
  if (!c) return;
  const i = s.chapters.indexOf(c), idle = c.state !== "running" && c.state !== "stopping";
  const done = c.state === "done" || c.state === "exists";
  menu(c.label, [
    ["pages", "Pages", () => go(`#/c/${id}`)],
    ["messages", "Messages", () => go(`#/c/${id}/messages`)],
    done && ["again", "Translate again", () => act(id, "again")],
    null,
    ["up", "Move up", () => act(id, "up"), {disabled: i === 0}],
    ["down", "Move down", () => act(id, "down"), {disabled: i === s.chapters.length - 1}],
    ["check", "Use the current settings", () => act(id, "apply"), {disabled: !idle}],
    null,
    ["clear", "Remove", () => removeChapter(id), {disabled: !idle, danger: true}],
  ].filter(x => x !== false));
}
async function removeChapter(id) {
  const c = chapter(id);
  if (!c) return;
  const lines = c.uploaded
    ? [`${c.label} was uploaded from a browser: its copy on the PC goes with it` + (c.there ? ", and so does its "
       + "translation. Download the translation first if you want to keep it." : ".")]
    : ["It leaves the list. No file is deleted."];
  if (await ask(`Remove ${c.label}?`, lines, "Remove", true)) {
    await act(id, "remove");
    if (app.route.id === id) swap("#/");
  }
}
async function clearFinished() {
  const done = app.state.chapters.filter(c => ["done", "exists", "refused"].includes(c.state));
  const up = done.filter(c => c.uploaded && c.there);
  const lines = [`${plural(done.length, "finished chapter")} ${done.length === 1 ? "leaves" : "leave"} the list.`];
  if (up.length) {
    lines.push(`${up.length === 1 ? "One was" : up.length + " were"} uploaded from a browser: `
      + `${up.length === 1 ? "its" : "their"} copy on the PC and ${up.length === 1 ? "its translation go" : "their translations go"} too. `
      + "Download what you want to keep first.");
  }
  if (await ask("Clear the finished chapters?", lines, "Clear", up.length > 0)) await api("POST", "/api/clear");
}

// --- the settings (for new chapters, and every chapter not started yet)
function buildSettings() {
  const st = {pending: {}, timer: null};
  const send = patch => {
    Object.assign(st.pending, patch);
    clearTimeout(st.timer);
    st.timer = setTimeout(() => {
      const p = st.pending;
      st.pending = {};
      api("POST", "/api/options", p).catch(tell);
    }, 350);
  };
  const tile = (mode, name, a, b) => h("button", {type: "button", class: "tile", onclick: () => send({mode})},
    h("b", {text: name}), h("span", {text: a}), h("span", {text: b}));
  const check = (key, text, hint, value) => {
    const box = h("input", {type: "checkbox", onchange: () => send({[key]: value ? value(box.checked) : box.checked})});
    return {box, el: h("label", {class: "check"}, box, h("span", null, text, hint && h("span", {class: "hint", text: hint})))};
  };
  const fast = tile("fast", "Fast", "~7 min / 50 pages", "Text on art: LaMa");
  const quality = tile("quality", "Quality", "15–25 min / 50 pages", "Text on art: FLUX.2");
  const flux3 = check("flux_steps", "Quicker: FLUX in 3 steps",
    "About a sixth quicker · a small drawing beside the text can smear", on => on ? 3 : 4);
  const toEnglish = button("", null, "English", () => send({lang: "en"}));
  const toTurkish = button("", null, "Türkçe", () => send({lang: "tr"}));
  const langHint = h("div", {class: "hint", text: "English text in the pages is translated too · the result is name.tr.cbz"});
  const online = button("", null, "DeepSeek · online", () => send({offline: false}));
  const offline_ = button("", null, "Hy-MT2 · offline", () => send({offline: true}));
  const keyok = h("div", {class: "box good", text: "✓ DeepSeek key found"});
  const nokey = h("div", {class: "box bad", text: "No DeepSeek key: add DEEPSEEK_API_KEY=… to the .env file in the "
    + "repository on the PC, or choose Hy-MT2."});
  const offhint = h("div", {class: "hint", text: "No internet needed; slower, and weaker on damaged text"});
  const think = check("think", "Thinking mode", "Repairs badly read text · about 5× slower");
  const about = h("input", {type: "text", placeholder: "Genre, who is who", maxLength: 500, enterKeyHint: "done",
    oninput: () => send({about: about.value})});
  const names = h("select", {onchange: () => send({names: names.value})});
  const editNames = iconButton("edit", "Change this glossary, or make one", () => openGlossary(names.value).catch(tell));
  const wrong = h("div", {class: "box bad", hidden: true});
  const priv = check("private", "Private", "Page names and text stay out of the logs");
  const discard = check("discard", "Delete the job when done", "Saves space; Translate again starts over");
  st.el = h("div", {class: "settings"},
    h("h2", {text: "Settings for new chapters"}), h("div", {class: "hint", text: "Also used by every chapter not started yet"}),
    h("h3", {text: "Mode"}), h("div", {class: "tiles"}, fast, quality), flux3.el,
    h("h3", {text: "Translate into"}), h("div", {class: "seg"}, toEnglish, toTurkish), langHint,
    h("h3", {text: "Translation"}), h("div", {class: "seg"}, online, offline_), keyok, nokey, offhint, think.el,
    h("h3", {text: "Series (optional)"}),
    h("label", {class: "field"}, "About the series", about),
    h("label", {class: "field"}, "Names glossary", h("div", {class: "names"}, names, editNames)), wrong,
    h("h3", {text: "Logs and disk"}), priv.el, discard.el,
    h("h3", {text: "This browser"}),
    button("btn", "out", "Sign out", doing(async () => {
      await api("POST", "/api/logout");
      signIn();
    })));
  st.update = s => {
    const o = {...s.options, ...st.pending};  // (what was just chosen shows at once, before the PC has answered)
    fast.setAttribute("aria-pressed", o.mode !== "quality");
    quality.setAttribute("aria-pressed", o.mode === "quality");
    flux3.box.checked = o.flux_steps === 3;
    flux3.box.disabled = o.mode !== "quality";
    flux3.el.classList.toggle("off", o.mode !== "quality");
    toEnglish.setAttribute("aria-pressed", o.lang !== "tr");
    toTurkish.setAttribute("aria-pressed", o.lang === "tr");
    show(langHint, o.lang === "tr");
    online.setAttribute("aria-pressed", !o.offline);
    offline_.setAttribute("aria-pressed", !!o.offline);
    show(keyok, !o.offline && s.key);
    show(nokey, !o.offline && !s.key);
    show(offhint, !!o.offline);
    think.box.checked = !!o.think;
    think.box.disabled = !!o.offline;
    think.el.classList.toggle("off", !!o.offline);
    if (document.activeElement !== about && !("about" in st.pending)) about.value = o.about;
    const list = [["", "None"]].concat(s.glossaries.map(g => [g.id, g.own ? g.name : `${g.name} (example)`]));
    if (o.names && !list.some(x => x[0] === o.names)) list.push([o.names, o.names]);
    const key = JSON.stringify(list);
    if (st.namesKey !== key) {
      st.namesKey = key;
      names.replaceChildren(...list.map(([value, text]) => h("option", {value, text})));
    }
    if (document.activeElement !== names) names.value = o.names;
    show(wrong, !!s.wrong);
    set(wrong, s.wrong || "");
    priv.box.checked = !!o.private;
    discard.box.checked = !!o.discard;
    set(discard.el.querySelector(".hint"), `Saves space; otherwise a finished job is kept ${s.keep_days} days, so `
      + "Translate again reuses the pages read and erased");
  };
  return st;
}
function openSettings() {
  // (a narrow window: the settings in a sheet; the same element as beside the list in a wide one)
  openSheet(sheet("Settings", ui.settings.el, button("btn filled", null, "Done", closeSheet)),
    () => ui.side.append(ui.settings.el));
}
async function openGlossary(id) {
  // a names glossary, made or changed here: source name → English name, one row each
  const g = id && /^(own|app)\//.test(id) ? await api("GET", `/api/glossary/${id.split("/").map(encodeURIComponent).join("/")}`)
    : {name: "", own: true, names: {}};
  const name = h("input", {type: "text", placeholder: "A name for it (the series)", value: g.own ? g.name : `${g.name} (mine)`,
    maxLength: 60});
  const rows = h("div", {class: "pairs"});
  const row = (a, b) => {
    const src = h("input", {type: "text", placeholder: "Source name", value: a, lang: "und"});
    const en = h("input", {type: "text", placeholder: "English", value: b});
    const del = iconButton("x", "Remove this name", () => [src, en, del].forEach(x => x.remove()), "iconbtn ghost");
    rows.append(src, en, del);
    return src;
  };
  Object.entries(g.names).forEach(([a, b]) => row(a, b));
  if (!Object.keys(g.names).length) row("", "");
  const file = h("input", {type: "file", accept: ".json,application/json", hidden: true, onchange: doing(async () => {
    let data;
    try {
      data = JSON.parse(await file.files[0].text());
    } catch (e) {
      throw new Error("That file isn't valid JSON");
    }
    if (!data || typeof data !== "object" || Array.isArray(data)) throw new Error('Not a JSON object {"source name": "English name"}');
    rows.replaceChildren();
    Object.entries(data).forEach(([a, b]) => row(String(a), String(b)));
    if (!name.value) name.value = file.files[0].name.replace(/\.json$/i, "");
  })});
  let mine = null;
  const save = doing(once(async () => {
    const names = {}, cells = [...rows.querySelectorAll("input")];
    for (let i = 0; i < cells.length; i += 2) {
      const a = cells[i].value.trim(), b = cells[i + 1].value.trim();
      if (a && b) names[a] = b;
      else if (a || b) throw new Error("Every name needs both its source and its English (or remove the row)");
    }
    if (!Object.keys(names).length) throw new Error("The glossary is empty");
    await api("POST", "/api/glossary", {name: name.value, names, use: true});
    await closeSheet(mine);
    toast("Saved; new chapters and the ones not started yet use it");
  }));
  const drop = doing(once(async () => {
    await api("DELETE", `/api/glossary/${id.split("/").map(encodeURIComponent).join("/")}`);
    await closeSheet(mine);
  }));
  mine = openSheet(sheet(g.name ? `Names: ${g.name}` : "A new names glossary", [
    h("p", {class: "hint", text: "Names as they are written in the chapter and the English they get, so they stay the "
      + "same in every chapter."}),
    h("label", {class: "field"}, h("span", {class: "small", text: "Name"}), name), h("div", {class: "hint", text: " "}),
    rows, h("div", {class: "row wrap"}, button("link", "plus", "Add a name", () => row("", "").focus()),
      button("link", "upload", "Load a JSON file", () => file.click()), file),
  ], [g.own && g.name && button("btn danger", null, "Delete", drop), button("btn", null, "Cancel", closeSheet),
    button("btn filled", null, g.own ? "Save" : "Save as mine", save)]));
}

// --- adding chapters: uploaded from this device, or from the PC's own folders
function openAdd() {
  const picker = (accept) => h("input", {type: "file", multiple: true, hidden: true, accept, onchange: doing(async e => {
    const files = [...e.target.files];
    e.target.value = "";
    await closeSheet();
    await chosen(files);
  })});
  const archives = picker(null), images = picker("image/*");
  const choice = (ic, title, text, onclick) => h("button", {type: "button", class: "choice", onclick}, icon(ic),
    h("div", null, h("b", {text: title}), h("span", {text: text})));
  openSheet(sheet("Add chapters", [
    choice("file-add", "CBZ or ZIP files", "From this device; each file is one chapter", () => archives.click()),
    choice("images", "Page images", "From this device; the images chosen together are one chapter", () => images.click()),
    app.state.browse && choice("pc", "From the PC", "Chapters in the PC's own folders; nothing is copied", doing(async () => {
      await closeSheet();
      await openBrowse();
    })),
    h("p", {class: "hint", text: "Uploads are kept on the PC until you remove the chapter from the list. They get the "
      + "settings as they are now."}), archives, images]));
}
async function chosen(files) {
  // what was chosen (or dropped): archives are a chapter each, the page images together one, with a name
  if (app.state && app.state.wrong) throw new Error(app.state.wrong);  // (said before anything is uploaded)
  const archives = files.filter(f => ARCHIVE.test(f.name)), pictures = files.filter(f => PICTURE.test(f.name));
  const other = files.length - archives.length - pictures.length;
  if (other) toast(`${plural(other, "file")} left out: not a CBZ/ZIP or a page image (jpg, png, webp, bmp)`, true);
  if (!archives.length && !pictures.length) return;
  const [archiveMb, pageMb] = app.state.limits;  // (the PC would refuse them: said before anything is sent)
  const big = archives.find(f => f.size > archiveMb * 1048576) || pictures.find(f => f.size > pageMb * 1048576);
  if (big) throw new Error(`${big.name}: over ${ARCHIVE.test(big.name) ? archiveMb : pageMb} MB`);
  pictures.sort((a, b) => a.name.localeCompare(b.name, undefined, {numeric: true, sensitivity: "base"}));
  let name = "";
  if (pictures.length) {
    const field = h("input", {type: "text", value: "Chapter", maxLength: 80, enterKeyHint: "go"});
    let ok = false;
    await new Promise(done => {
      const yes = () => {
        ok = true;
        closeSheet();
      };
      field.addEventListener("keydown", e => e.key === "Enter" && !e.isComposing && yes());
      openSheet(sheet(`${plural(pictures.length, "page")}: one chapter`, [
        h("label", {class: "field"}, h("span", {text: "The chapter's name"}), field),
        h("p", {class: "hint", text: "Its pages are put in the order of their file names."})],
        [button("btn", null, "Cancel", closeSheet), button("btn filled", "upload", "Upload", yes)]), done);
      field.select();
    });
    if (!ok) return;
    name = field.value.trim();
  }
  await upload(archives.concat(pictures), name);
}
async function upload(files, name) {
  if (app.upload) throw new Error("An upload is still running");
  const {batch} = await api("POST", "/api/batch");
  const up = app.upload = {files: files.map(file => ({file, sent: 0})), xhr: null, stopped: false};
  const total = files.reduce((n, f) => n + f.size, 0);
  const title = h("p"), bar = h("div", {class: "bar"}, h("i")), now = h("p", {class: "hint ell"});
  const draw = () => {
    const sent = up.files.reduce((n, f) => n + f.sent, 0), k = up.files.filter(f => f.done).length;
    set(title, `${Math.min(k + 1, files.length)} of ${plural(files.length, "file")} · ${megabytes(sent)} of ${megabytes(total)}`);
    bar.firstChild.style.setProperty("--p", `${total ? 100 * sent / total : 100}%`);
  };
  const cancel = () => {
    up.stopped = true;
    if (up.xhr) up.xhr.abort();
  };
  let open = true;
  const mine = openSheet(sheet("Uploading", [title, h("div", {class: "files"}, bar), now,
    h("p", {class: "hint", text: "Keep this page open until it is done."})],
    button("btn", null, "Cancel", cancel)), () => {
    if (open) {  // (closed by hand: that is a cancel; closed below, when all is sent, it is not)
      open = false;
      cancel();
    }
  }, true);
  draw();
  try {
    for (const item of up.files) {
      if (up.stopped) break;
      set(now, item.file.name);
      await new Promise((done, fail) => {
        const x = up.xhr = new XMLHttpRequest();
        x.open("POST", `/api/batch/${batch}/file?name=${encodeURIComponent(item.file.name)}`);
        x.setRequestHeader("X-S-Translator", "1");
        x.upload.onprogress = e => {
          item.sent = e.loaded;
          draw();
        };
        x.onload = () => {
          let data = null;
          try {
            data = JSON.parse(x.responseText);
          } catch (e) { /* (no JSON: the status says it) */ }
          if (x.status === 200) done();
          else fail(new Error((data && data.error) || `The PC answered ${x.status}`));
        };
        x.onerror = () => fail(new Error("The upload was cut off (the network, or the PC's disk is full)"));
        x.onabort = () => fail(new Quiet());
        x.send(item.file);
      });
      item.sent = item.file.size;
      item.done = true;
      draw();
    }
    if (up.stopped) throw new Quiet();
    app.upload = null;
    if (open) {
      open = false;
      await closeSheet(mine);
    }
    const r = await api("POST", `/api/batch/${batch}/add`, {name}, 120000);
    if (r.added) toast(`${plural(r.added, "chapter")} added` + (app.state.active ? "" : ": press Translate"));
  } catch (e) {
    app.upload = null;
    if (open) {
      open = false;
      await closeSheet(mine);
    }
    api("DELETE", `/api/batch/${batch}`).catch(() => {});
    if (up.stopped) toast("The upload was cancelled; nothing was added");
    else throw e;
  }
}
async function openBrowse() {
  // the PC's folders (the ones s-translator-web was started with): folders of pages and CBZ/ZIP files to tick
  const b = {picked: new Set(), data: null};
  const crumbs = h("div", {class: "crumbs"}), rows = h("div", {class: "rows"});
  let mine = null;
  const add = button("btn filled", null, "Add", doing(once(async () => {
    if (app.state.wrong) throw new Error(app.state.wrong);
    const r = await api("POST", "/api/add", {root: b.data.root, paths: [...b.picked]}, 120000);
    await closeSheet(mine);
    if (r.added) toast(`${plural(r.added, "chapter")} added` + (app.state.active ? "" : ": press Translate"));
  })));
  const draw = () => {
    const d = b.data;
    set(add, b.picked.size && d.path !== null ? `Add ${plural(b.picked.size, "chapter")}` : "Add");
    add.disabled = !b.picked.size || d.path === null;
    if (d.path === null) {
      crumbs.replaceChildren(h("span", {class: "muted", text: "Folders of the PC"}));
      rows.replaceChildren(...d.roots.map(r => h("div", {class: "rowitem"},
        h("button", {type: "button", class: "open", onclick: doing(() => load(r.root, ""))}, icon("folder"),
          h("span", {class: "grow ell", text: r.name}), icon("right")))));
      return;
    }
    const parts = d.path ? d.path.split("/") : [];
    crumbs.replaceChildren(...[
      !d.single && button("link", null, "PC", doing(() => load(null))),
      button("link", null, d.name, doing(() => load(d.root, ""))),
      ...parts.map((p, i) => [h("span", {class: "muted", text: "/"}),
        button("link", null, p, doing(() => load(d.root, parts.slice(0, i + 1).join("/"))))]).flat()].filter(Boolean));
    const rel = name => (d.path ? d.path + "/" : "") + name;
    const tick = (path) => {
      const box = h("input", {type: "checkbox", checked: b.picked.has(path), "aria-label": "Add this chapter", onchange: () => {
        if (box.checked) b.picked.add(path);
        else b.picked.delete(path);
        draw();
      }});
      return h("label", {class: "check"}, box);
    };
    const out = [];
    if (d.pages) {
      out.push(h("div", {class: "rowitem"}, tick(d.path), icon("images"),
        h("span", {class: "grow", text: `This folder's ${plural(d.pages, "page")}, as one chapter`})));
    }
    for (const f of d.dirs) {
      out.push(h("div", {class: "rowitem"}, f.pages ? tick(rel(f.name)) : null,
        h("button", {type: "button", class: "open", onclick: doing(() => load(d.root, rel(f.name)))}, icon("folder"),
          h("span", {class: "grow ell", text: f.name}),
          f.pages ? h("span", {class: "muted small", text: plural(f.pages, "page")}) : null, icon("right"))));
    }
    for (const f of d.files) {  // (the whole row ticks its box)
      const box = f.translation ? null : tick(rel(f.name)).firstChild;
      out.push(h(box ? "label" : "div", {class: box ? "rowitem check" : "rowitem"}, box, icon("file"),
        h("span", {class: "grow ell", text: f.name}),
        h("span", {class: "muted small", text: f.translation ? "a translation" : megabytes(f.size)})));
    }
    if (!out.length) out.push(h("div", {class: "placeholder", text: "No chapters here: no CBZ or ZIP files, no page images"}));
    rows.replaceChildren(...out);
  };
  const load = async (root, path) => {
    const q = root === null ? "" : `?root=${root}&path=${encodeURIComponent(path)}`;
    if (!b.data || b.data.root !== root) b.picked.clear();  // (what was ticked belongs to the folder it was ticked in)
    b.data = await api("GET", "/api/browse" + q);
    if (b.data.path === null && b.data.roots.length === 1) return load(b.data.roots[0].root, "");
    draw();
  };
  await load(null);
  mine = openSheet(sheet("From the PC", [crumbs, rows], [button("btn", null, "Cancel", closeSheet), add]));
}

// --- a screen over the list: a chapter (its pages, its messages) or the page viewer
const screens = document.getElementById("screens");
let screen = null;  // {name, id, el, render()}
function route() {
  const m = location.hash.replace(/^#\/?/, "").split("/");
  let r = {name: "list"};
  if (m[0] === "c" && /^[0-9a-f]+$/.test(m[1] || "")) {
    r = m[2] === "p" ? {name: "viewer", id: m[1], n: Math.max(1, parseInt(m[3], 10) || 1)}
      : {name: "chapter", id: m[1], tab: m[2] === "messages" ? "messages" : "pages"};
  }
  const before = app.route;
  app.route = r;
  if (r.id !== before.id) {
    app.pages = app.log = null;
  }
  if (!screen || screen.name !== r.name || screen.id !== r.id) {
    if (screen) {
      screen.el.remove();
      if (screen.close) screen.close();
    }
    screen = r.name === "chapter" ? chapterScreen(r.id) : r.name === "viewer" ? viewerScreen(r.id) : null;
    if (screen) screens.append(screen.el);
  }
  document.getElementById("app").inert = !!screen;
  if (screen) {
    renderScreen();
    loadChapter().catch(() => {});
  } else if (before.name !== "list") {
    poll();  // (back on the list: as it is now, at once)
  }
}
function renderScreen() {
  if (!screen || !app.state) return;
  if (!chapter(screen.id)) {  // (removed from the list, here or in another browser)
    swap("#/");
    return;
  }
  screen.render();
}
async function loadChapter() {
  const r = app.route;
  if (!r.id) return;
  const jobs = [api("GET", `/api/chapter/${r.id}/pages`).then(p => {
    if (app.route.id === p.id) app.pages = p;
  })];
  if (r.name === "chapter" && r.tab === "messages") {
    jobs.push(api("GET", `/api/chapter/${r.id}/log` + (app.fullLog ? "?full=1" : "")).then(l => {
      if (app.route.id === r.id) app.log = l;
    }, e => {
      app.fullLog = false;
      throw e;
    }));
  }
  await Promise.all(jobs);
  renderScreen();
}
function stamp(id, kind, pg, stage, w) {
  return `/api/chapter/${id}/${kind}/${pg.n}/${stage}?v=${pg.v[stage]}` + (w ? `&w=${w}` : "");
}
function newest(pg) {
  return [...STAGES].reverse().find(s => s in pg.v) || null;
}

function chapterScreen(id) {
  const s = {name: "chapter", id, tiles: [], followed: null, follow: true};
  const name = h("h2", {class: "ell"}), bdg = badge(), title = h("span", {class: "muted small grow"});
  const acts = actions(id, "row");
  const tabPages = h("button", {type: "button", class: "tab", onclick: () => swap(`#/c/${id}`)}, icon("pages"), "Pages");
  const tabLog = h("button", {type: "button", class: "tab", onclick: () => swap(`#/c/${id}/messages`)}, icon("messages"), "Messages");
  const follow = h("button", {type: "button", class: "tab", title: "Keep the page being worked on in view", onclick: () => {
    s.follow = !s.follow;
    s.render();
  }}, icon("follow"), "Follow");
  const full = button("link", null, "Full log", () => {
    app.fullLog = !app.fullLog;
    loadChapter().catch(tell);
  });
  const grid = h("div", {class: "pages"}), log = h("pre", {class: "log"}), none = h("div", {class: "placeholder"});
  const scroll = h("div", {class: "scroll"}, grid, log, none);
  s.el = h("section", {class: "screen"},
    h("header", null, iconButton("left", "Back to the list", () => back("#/"), "iconbtn ghost"),
      h("div", {class: "grow"}, h("div", {class: "row"}, name, bdg), h("div", {class: "muted small ell"}, title)),
      acts.el, acts.more),
    h("div", {class: "sub"}, h("div", {class: "tabs grow"}, tabPages, tabLog), follow, full), scroll);
  const tile = pg => {
    const img = h("img", {class: "thumb none", alt: "", loading: "lazy", onload: () => img.classList.remove("none"),
      onerror: () => {
        img.removeAttribute("src");
        t.src = null;  // (not readable yet: asked for again when the pages are next looked at)
      }});
    const num = h("b"), text = h("i");
    const t = {img, num, text, src: null, el: h("button", {type: "button", class: "page", onclick: () => go(`#/c/${id}/p/${pg.n}`)},
      img, h("span", null, num, text))};
    return t;
  };
  s.render = () => {
    const c = chapter(id), p = app.pages, r = app.route;
    set(name, c.label);
    bdg.update(c.badge);
    acts.update(c);
    set(title, c.detail || (p ? p.title : ""));
    const onPages = r.tab !== "messages";
    tabPages.setAttribute("aria-pressed", onPages);
    tabLog.setAttribute("aria-pressed", !onPages);
    show(follow, onPages && c.id === app.state.current);
    follow.setAttribute("aria-pressed", s.follow);
    show(full, !onPages && !!(app.log && app.log.full));
    set(full, app.fullLog ? "The messages" : "Full log");
    show(grid, onPages && !!(p && p.pages.length));
    show(log, !onPages && !!(app.log && app.log.lines.length));
    show(none, onPages ? !(p && p.pages.length) : !(app.log && app.log.lines.length));
    set(none, onPages ? (p ? "No pages found" : "Looking at the pages…")
      : (app.log ? "No messages yet: the command's messages appear here when the chapter runs" : "…"));
    if (!onPages) {
      const text = app.log ? app.log.lines.join("\n") : "";
      if (log.textContent !== text) {
        const atEnd = scroll.scrollHeight - scroll.scrollTop - scroll.clientHeight < 40;
        log.textContent = text;
        if (atEnd || !s.logSeen) scroll.scrollTop = scroll.scrollHeight;
        s.logSeen = true;
      }
      return;
    }
    if (!p) return;
    while (s.tiles.length > p.pages.length) s.tiles.pop().el.remove();
    let work = null;
    p.pages.forEach((pg, i) => {
      let t = s.tiles[i];
      if (!t) grid.append((s.tiles[i] = t = tile(pg)).el);
      const cls = "page " + pg.kind;
      if (t.el.className !== cls) t.el.className = cls;
      set(t.num, String(pg.n));
      set(t.text, pg.text);
      t.el.title = pg.name || `Page ${pg.n}`;
      const top = newest(pg), src = top ? stamp(id, "thumb", pg, top) : null;
      if (src && t.src !== src) t.img.src = t.src = src;
      if (pg.kind === "working" && work === null) work = i;
    });
    if (work !== null && work !== s.followed && s.follow && c.id === app.state.current) {
      s.tiles[work].el.scrollIntoView({block: "nearest", behavior: "smooth"});
    }
    s.followed = work;
  };
  return s;
}

// --- Edit text's drafts: English typed for a balloon and not lettered yet, kept in this browser
const drafts = stored("st-drafts") || {};  // {chapter id: {page number: {block key: {text, src, machine}}}}
function pageDrafts(id, n, make) {
  if (!drafts[id] && make) drafts[id] = {};
  if (drafts[id] && !drafts[id][n] && make) drafts[id][n] = {};
  return (drafts[id] && drafts[id][n]) || {};
}
function keepDrafts() {
  for (const id of Object.keys(drafts)) {
    for (const n of Object.keys(drafts[id])) if (!Object.keys(drafts[id][n]).length) delete drafts[id][n];
    if (!Object.keys(drafts[id]).length) delete drafts[id];
  }
  stored("st-drafts", drafts);
}
function pruneDrafts(ids) {
  let gone = false;
  for (const id of Object.keys(drafts)) {
    if (!ids.has(id)) {
      delete drafts[id];
      gone = true;
    }
  }
  if (gone) keepDrafts();
}

// --- the page viewer: one page at a time, large, in any version it has so far; Edit text
function viewerScreen(id) {
  const v = {name: "viewer", id, pinned: null, side: false, fit: true, edit: false, shown: null, loading: null,
    balloons: null, balloonsFor: null, sel: null, working: false, retry: 0, wait: 2500, said: "", boxes: []};
  const where = h("h2", {class: "where"}), what = h("div", {class: "muted small ell"});
  const prev = iconButton("left", "Previous page (←)", () => step(-1), "iconbtn ghost");
  const next = iconButton("right", "Next page (→)", () => step(1), "iconbtn ghost");
  const editB = h("button", {type: "button", class: "btn", onclick: () => toggleEdit()}, icon("edit"), "Edit text");
  const versions = {};
  const seg = h("div", {class: "seg"}, STAGES.map(s => versions[s] = button("", null, STAGE_TEXT[s], () => pin(s))));
  const sideB = h("button", {type: "button", class: "btn wide", title: "The original beside the version chosen (S)", onclick: () => {
    v.side = !v.side;
    render();
  }}, icon("side"), "Side by side");
  const fitB = h("button", {type: "button", class: "btn", title: "Fit the page in the window, or show it at full size (F)", onclick: () => {
    v.fit = !v.fit;
    v.shown = null;
    render();
  }}, icon("fit"), "Fit");
  const sheetsEl = h("div", {class: "sheets"}), wait = h("div", {class: "wait"});
  const stage = h("div", {class: "stage"}, sheetsEl, wait);
  const editor = h("div", {class: "editor", hidden: true});
  v.el = h("section", {class: "screen viewer"},
    h("header", null, iconButton("left", "Back to the pages", () => back(`#/c/${id}`), "iconbtn ghost"),
      h("div", {class: "grow"}, where, what), editB),
    h("div", {class: "vbody"}, stage, editor),
    h("footer", null, prev, seg, next, sideB, fitB));

  const page = () => {
    const p = app.pages;
    if (!p || !p.pages.length) return null;
    const n = Math.min(app.route.n, p.pages.length);
    return p.pages[n - 1];
  };
  function step(d) {
    const p = app.pages;
    if (!p) return;
    const n = Math.max(1, Math.min(p.pages.length, app.route.n + d));
    if (n !== app.route.n) swap(`#/c/${id}/p/${n}`);
  }
  function pin(stage_) {
    const pg = page();
    if (pg && stage_ in pg.v) {
      v.pinned = stage_;
      render();
    }
  }
  function compare() {  // between the original and the newest version
    const pg = page();
    if (!pg) return;
    const shown = v.pinned in pg.v ? v.pinned : newest(pg);
    pin(shown === "original" ? newest(pg) : "original");
  }
  function width(side) {  // the picture the server is asked for: as wide as it is drawn, in the screen's own pixels
    const need = Math.min(stage.clientWidth || window.innerWidth, 1600) * (window.devicePixelRatio || 1) / (side ? 2 : 1);
    return VIEW_WIDTHS.find(w => w >= need) || VIEW_WIDTHS[VIEW_WIDTHS.length - 1];
  }

  function render() {
    const pg = page(), p = app.pages;
    v.el.classList.toggle("editing", v.edit);
    if (!pg) {
      set(where, p ? "No pages yet" : "…");
      set(what, "");
      return;
    }
    if (app.route.n !== pg.n) {  // (past the last page)
      swap(`#/c/${id}/p/${pg.n}`);
      return;
    }
    const read = stored("st-read") || {};
    if (read[id] !== pg.n) {
      read[id] = pg.n;
      stored("st-read", read);
    }
    const editing = v.edit && pg.edit;
    let stage_ = editing ? "translated" : v.pinned in pg.v ? v.pinned : newest(pg);
    const side = v.side && !v.edit && window.innerWidth >= 720;
    if (side && stage_ === "original" && newest(pg) !== "original") stage_ = newest(pg);
    for (const s of STAGES) {
      versions[s].disabled = !(s in pg.v) || (side && s === "original") || editing;
      versions[s].setAttribute("aria-pressed", s === stage_);
    }
    set(where, `Page ${pg.n} of ${p.pages.length}`);
    set(what, [pg.name, pg.kind === "working" ? pg.text : ""].filter(Boolean).join(" · "));
    prev.disabled = pg.n <= 1;
    next.disabled = pg.n >= p.pages.length;
    sideB.setAttribute("aria-pressed", v.side);
    sideB.disabled = v.edit;
    fitB.setAttribute("aria-pressed", v.fit);
    editB.setAttribute("aria-pressed", v.edit);
    editB.classList.toggle("filled", v.edit);
    editB.title = pg.edit || v.edit ? "Change a balloon's English and letter the page again (E)"
      : p.why || "This page has no lettered version";
    const stages = side && stage_ !== "original" ? ["original", stage_] : [stage_];
    const kind = v.fit ? "view" : "full";
    const srcs = stages.map(s => stamp(id, kind, pg, s, v.fit ? width(stages.length > 1) : 0));
    picture(srcs.join(" "), srcs, pg);
    renderEdit(pg, p);
  }

  function picture(key, srcs, pg) {
    if (key === v.shown) {
      v.loading = null;  // (a picture still on its way is no longer wanted)
      sheetsEl.classList.remove("stale");
      set(wait, "");
      return layout();
    }
    if (key === v.loading) return;
    v.loading = key;
    const other = v.shownPage !== pg.n || !sheetsEl.childElementCount;  // another page: the one shown is dimmed
    sheetsEl.classList.toggle("stale", other);                           // until its own picture is there
    set(wait, other ? "Loading the page…" : "");
    Promise.all(srcs.map(src => {
      const im = new Image();
      im.alt = "";
      im.draggable = false;
      im.src = src;
      return im.decode().then(() => im, () => null);
    })).then(imgs => {
      if (v.loading !== key) return;
      v.loading = null;
      if (imgs.some(im => !im)) {  // (not readable yet: the next look at the pages asks again)
        if (other) set(wait, "This page can't be shown (yet)");
        return;
      }
      sheetsEl.classList.remove("stale");
      const turned = v.shownPage !== pg.n;
      v.shown = key;
      v.shownPage = pg.n;
      v.imgs = imgs;
      sheetsEl.replaceChildren(...imgs.map(im => h("div", {class: "sheetpage"}, im)));
      set(wait, "");
      layout();
      if (turned) stage.scrollTo(0, 0);
      drawBalloons();
      const p = app.pages, nxt = p && p.pages[pg.n];  // the next page's picture, fetched ahead
      if (nxt && v.fit) {
        const s = v.pinned in nxt.v ? v.pinned : newest(nxt);
        if (s) new Image().src = stamp(id, "view", nxt, s, width(false));
      }
    });
  }
  function layout() {
    // each page as large as the room allows (a tall strip: as wide, to be scrolled down), or at its full size
    if (!v.imgs) return;
    const pad = 8, gap = 8, n = v.imgs.length;
    const roomW = (stage.clientWidth - 2 * pad - gap * (n - 1)) / n, roomH = stage.clientHeight - 2 * pad;
    v.imgs.forEach((im, i) => {
      const w = im.naturalWidth, hh = im.naturalHeight;
      let k = 1;
      if (v.fit) k = hh / w > 2.4 ? Math.min(roomW / w, 2) : Math.min(roomW / w, roomH / hh, 2);
      const box = sheetsEl.children[i];
      box.style.width = `${Math.max(1, Math.round(w * k))}px`;
      box.style.height = `${Math.max(1, Math.round(hh * k))}px`;
    });
  }

  // Edit text: the lettered balloons outlined on the page; one picked shows its original text and its English
  function toggleEdit() {
    const pg = page(), p = app.pages;
    if (!v.edit && !(pg && pg.edit)) {
      toast((p && p.why) || "This page has no lettered version");
      return;
    }
    v.edit = !v.edit;
    v.balloons = v.balloonsFor = v.sel = null;
    v.said = "";
    v.shown = null;
    show(editor, v.edit);
    render();
  }
  function status(text) {
    v.said = text;
    drawEditor();
  }
  function renderEdit(pg, p) {
    show(editor, v.edit);
    if (!v.edit) return;
    if (!pg.edit) {  // (the chapter started again, or this page has nothing lettered)
      v.balloons = v.balloonsFor = v.sel = null;
      v.said = p.why || "This page has no lettered version";
      drawBalloons();
      drawEditor();
      return;
    }
    if (v.balloonsFor !== pg.n) {
      v.balloons = v.sel = null;
      v.balloonsFor = pg.n;
      v.said = "";  // (what was said was about the page before)
      v.retry = 0;
      v.wait = 2500;
      drawBalloons();
      drawEditor();
    }
    if (v.balloons === null && !v.working && Date.now() >= v.retry) loadBalloons(pg.n);
  }
  async function loadBalloons(n) {
    v.working = true;
    drawEditor();
    try {
      const r = await api("GET", `/api/chapter/${id}/balloons/${n}`);
      if (v.balloonsFor !== n) return;
      v.balloons = r.balloons;
      v.size = r.size;
      const d = pageDrafts(id, n), now = {};
      for (const b of r.balloons) for (const blk of b.blocks) now[blk.key] = blk;
      let gone = 0;
      for (const [k, x] of Object.entries(d)) {  // a draft whose block is gone, or was read or translated again
        if (!now[k] || now[k].src !== x.src || now[k].machine !== x.machine) {
          delete d[k];
          gone += 1;
        }
      }
      if (gone) keepDrafts();
      v.said = gone ? `${plural(gone, "change")} typed earlier on this page ${gone > 1 ? "were" : "was"} dropped: the `
        + "page was translated again since." : "";
    } catch (e) {
      if (v.balloonsFor === n && !(e instanceof Quiet)) {  // asked again after 5 s, then 10, 20... up to a minute
        v.wait = Math.min(60000, v.wait * 2);
        v.retry = Date.now() + v.wait;
        v.said = e.message;
      }
    } finally {
      v.working = false;
      drawBalloons();
      drawEditor();
    }
  }
  const outline = b => b.text_box || b.box;  // the English as the letterer set it (an older page: the source's box)
  function drawBalloons() {
    v.boxes.forEach(el => el.remove());
    v.boxes = [];
    const box = sheetsEl.lastElementChild;
    if (!v.edit || !v.balloons || !v.size || !box || v.balloonsFor !== v.shownPage) return;
    const [W, H] = v.size, d = pageDrafts(id, v.balloonsFor);
    const order = v.balloons.map((b, i) => i).sort((a, b) => {  // the smallest on top: it gets the tap
      const qa = outline(v.balloons[a]), qb = outline(v.balloons[b]);
      return (qb[2] - qb[0]) * (qb[3] - qb[1]) - (qa[2] - qa[0]) * (qa[3] - qa[1]);
    });
    for (const i of order) {
      const b = v.balloons[i], q = outline(b);
      const cls = ["balloon", b.blocks.some(x => x.fix != null) ? "fix" : b.tight || b.kind === "source-kept" ? "tight" : "",
        b.blocks.some(x => x.key in d) ? "draft" : "", i === v.sel ? "sel" : ""].join(" ");
      const el = h("button", {type: "button", class: cls, "aria-label": `Balloon ${i + 1}`, onclick: e => {
        e.stopPropagation();
        select(i);
      }});
      el.style.left = `calc(${100 * q[0] / W}% - 3px)`;
      el.style.top = `calc(${100 * q[1] / H}% - 3px)`;
      el.style.width = `calc(${100 * (q[2] - q[0]) / W}% + 6px)`;
      el.style.height = `calc(${100 * (q[3] - q[1]) / H}% + 6px)`;
      box.append(el);
      v.boxes[i] = el;
    }
  }
  function select(i, focus) {
    v.sel = i;
    drawBalloons();
    drawEditor();
    if (v.boxes[i]) v.boxes[i].scrollIntoView({block: "center", inline: "center", behavior: "smooth"});
    if (focus) {
      const t = editor.querySelector("textarea");
      if (t) t.focus({preventScroll: true});
    }
  }
  function stepBalloon(d) {
    if (!v.balloons || !v.balloons.length) return;
    const n = v.balloons.length;
    select(v.sel === null ? (d > 0 ? 0 : n - 1) : (v.sel + d + n) % n, true);
  }
  function drawEditor() {
    if (!v.edit) return;
    const b = v.balloons && v.sel !== null ? v.balloons[v.sel] : null;
    const d = pageDrafts(id, v.balloonsFor), n = Object.keys(d).length;
    const said = v.working && !v.balloons ? "Finding the balloons…" : v.said
      || (n ? `${plural(n, "balloon")} changed on this page: Letter again letters ${n > 1 ? "them all" : "it"}.` : "");
    const key = JSON.stringify([v.balloonsFor, v.sel, b && b.blocks.map(x => [x.key, x.fix]), !!v.balloons, !!b || n > 0]);
    if (v.editorKey !== key) {  // (built again only for another balloon: the English being typed keeps its place)
      v.editorKey = key;
      v.fields = [];
      const kids = [];
      if (!b) {
        kids.push(h("div", {class: "row"}, h("b", {class: "grow", text: "Edit text"})),
          h("p", {class: "hint", text: v.balloons && !v.balloons.length ? "This page has no lettered balloons."
            : "Tap a balloon on the page to change its English; change as many as you like, then Letter again letters "
            + "them all. Your English is kept as a fix: resuming and Translate again keep it."}));
      } else {
        kids.push(h("div", {class: "row"}, h("b", {class: "grow", text: `Balloon ${v.sel + 1} of ${v.balloons.length}`}),
          iconButton("up", "Previous balloon (Ctrl+↑)", () => stepBalloon(-1)),
          iconButton("down", "Next balloon (Ctrl+↓)", () => stepBalloon(1)),
          iconButton("x", "Close this balloon", () => {
            v.sel = null;
            drawBalloons();
            drawEditor();
          }, "iconbtn ghost")));
        for (const blk of b.blocks) {
          const base = blk.fix != null ? blk.fix : blk.machine;
          const area = h("textarea", {rows: 3, value: blk.key in d ? d[blk.key].text : base, enterKeyHint: "enter",
            "aria-label": "English", oninput: () => {
              const dd = pageDrafts(id, v.balloonsFor, true);
              if (area.value.trim() !== base.trim()) dd[blk.key] = {text: area.value, src: blk.src, machine: blk.machine};
              else delete dd[blk.key];
              keepDrafts();
              v.said = "";
              drawBalloons();
              drawEditor();
            }});
          v.fields.push([blk, area]);
          kids.push(h("div", {class: "src"}, h("h3", {text: "Original · as read"}), h("p", {text: blk.src || "(no text read)"}),
            blk.alt && blk.alt !== blk.src && h("div", {class: "hint", text: `Other reading: ${blk.alt}`})),
            h("h3", {text: "English"}), area,
            blk.fix != null && h("div", {class: "hint", text: `Machine translation: ${blk.machine}`}));
        }
        if (b.kind === "source-kept") {
          kids.push(h("div", {class: "box warn", text: "No English fitted this balloon, so its original text was put "
            + "back. A shorter line may fit."}));
        } else if (b.tight && b.size && b.page_size) {
          kids.push(h("div", {class: "box warn", text: `Tight: lettered at ${b.size} (the chapter's size is `
            + `${Math.round(b.page_size)}). A shorter line reads better.`}));
        }
      }
      v.statusEl = h("div", {class: "hint status"});
      v.goB = button("btn filled", null, "Letter again", doing(() => letterAgain(false)), {title: "Letter this page again "
        + "with the English you changed on it (Ctrl+Enter)"});
      v.undoB = button("btn", "undo", "Back to the machine translation", doing(() => letterAgain(true)), {title: "Drop "
        + "your fix for this balloon and letter the page again"});
      kids.push(v.statusEl, (b || n > 0) && h("div", {class: "row wrap"}, v.goB, b && v.undoB),
        v.balloons && v.balloons.length && h("div", {class: "key"},
          h("div", null, h("i", {class: "fix"}), "Your fix (kept through Resume and Translate again)"),
          h("div", null, h("i", {class: "draft"}), "Changed, not lettered yet"),
          h("div", null, h("i", {class: "tight"}), "Tight, or the original text kept")));
      editor.replaceChildren(...kids.filter(Boolean));
      layout();
    }
    set(v.statusEl, said);
    v.goB.disabled = v.working;
    v.undoB.disabled = v.working || !v.fields.some(([blk, area]) => blk.fix != null || area.value.trim() !== blk.machine.trim());
  }
  async function letterAgain(restore) {
    // letter the page again with every balloon changed on it (restore: only this balloon, back to the machine's
    // English; the page's other changes stay drafts)
    const n = v.balloonsFor, b = v.balloons && v.sel !== null ? v.balloons[v.sel] : null;
    if (!v.balloons || v.working || (restore && !b)) return;
    const d = pageDrafts(id, n, true), send = {set: {}, drop: []};
    let sent;
    if (restore) {
      sent = b.blocks.map(x => x.key);
      if (b.blocks.every(x => x.fix == null)) {  // only typed, never lettered: no lettering
        sent.forEach(k => delete d[k]);
        keepDrafts();
        v.editorKey = null;
        drawBalloons();
        status("Back to the machine translation (the page didn't change).");
        return;
      }
      send.drop = sent;
    } else {
      sent = Object.keys(d);
      if (!sent.length) return status("Nothing changed on this page.");
      const empty = sent.filter(k => !d[k].text.trim());
      if (empty.length) {
        const i = Math.max(0, v.balloons.findIndex(x => x.blocks.some(blk => empty.includes(blk.key))));
        select(i, true);
        return status(`Balloon ${i + 1} has no English: write it, or go back to the machine translation.`);
      }
      for (const k of sent) {
        if (d[k].text.trim() === d[k].machine.trim()) send.drop.push(k);
        else send.set[k] = {text: d[k].text.trim(), src: d[k].src};
      }
    }
    const was = {};
    sent.forEach(k => {
      was[k] = d[k] ? d[k].text : null;
    });
    v.working = true;
    status("Lettering the page again…");
    try {
      const r = await api("POST", `/api/chapter/${id}/letter/${n}`, send, 320000);
      sent.forEach(k => {  // what was lettered is no draft any more; what was typed on since still is
        if (d[k] && d[k].text === was[k]) delete d[k];
      });
      keepDrafts();
      if (v.balloonsFor === n) {
        v.balloons = r.balloons;
        v.size = r.size || v.size;
        if (v.sel !== null && v.sel >= r.balloons.length) v.sel = null;
        v.editorKey = null;
        const left = Object.keys(pageDrafts(id, n)).length;
        v.said = `Done: the page and ${app.pages ? app.pages.out : "the CBZ"} are updated.`
          + (left ? ` ${plural(left, "balloon")} still changed on this page, not lettered yet.` : "");
      }
      setTimeout(() => loadChapter().catch(() => {}), 700);  // (the page written again has settled by then)
    } catch (e) {
      if (!(e instanceof Quiet) && v.balloonsFor === n) v.said = e.message;
    } finally {
      v.working = false;
      drawBalloons();
      drawEditor();
    }
  }

  // taps and swipes on the page; keys
  let touch = null;
  stage.addEventListener("touchstart", e => {
    touch = e.touches.length === 1 ? {x: e.touches[0].clientX, y: e.touches[0].clientY, t: Date.now()} : null;
  }, {passive: true});
  stage.addEventListener("touchend", e => {
    if (!touch) return;
    const dx = e.changedTouches[0].clientX - touch.x, dy = e.changedTouches[0].clientY - touch.y;
    const zoomed = window.visualViewport && window.visualViewport.scale > 1.05;
    if (Math.abs(dx) > 60 && Math.abs(dx) > 2 * Math.abs(dy) && Date.now() - touch.t < 600 && !zoomed
        && stage.scrollWidth <= stage.clientWidth + 2) {
      step(dx < 0 ? 1 : -1);
    }
    touch = null;
  }, {passive: true});
  stage.addEventListener("click", e => {
    if (v.edit) {  // the middle of a balloon the English doesn't fill: the smallest whose original text holds the tap
      const box = sheetsEl.lastElementChild;
      if (!v.balloons || !v.size || !box) return;
      const r = box.getBoundingClientRect();
      const x = (e.clientX - r.left) / r.width * v.size[0], y = (e.clientY - r.top) / r.height * v.size[1];
      const hits = v.balloons.map((b, i) => [(b.box[2] - b.box[0]) * (b.box[3] - b.box[1]), i])
        .filter(([, i]) => {
          const q = v.balloons[i].box;
          return q[0] <= x && x <= q[2] && q[1] <= y && y <= q[3];
        }).sort((a, b) => a[0] - b[0]);
      if (hits.length) select(hits[0][1]);
      return;
    }
    const r = stage.getBoundingClientRect(), x = (e.clientX - r.left) / r.width;
    if (x < 0.28) step(-1);
    else if (x > 0.72) step(1);
    else v.el.classList.toggle("bare");  // (the middle: the page alone, or with its bars)
    layout();
  });
  const keys = e => {
    if (sheets.length || e.altKey || e.metaKey) return;
    const typing = /^(TEXTAREA|INPUT|SELECT)$/.test(document.activeElement && document.activeElement.tagName);
    if (v.edit && (e.ctrlKey && (e.key === "Enter" || e.key === "ArrowUp" || e.key === "ArrowDown"))) {
      e.preventDefault();
      if (e.key === "Enter") letterAgain(false).catch(tell);
      else stepBalloon(e.key === "ArrowUp" ? -1 : 1);
      return;
    }
    if (e.key === "Escape") {
      if (typing) document.activeElement.blur();
      else back(`#/c/${id}`);
      return;
    }
    if (typing || e.ctrlKey) return;
    const k = e.key.length === 1 ? e.key.toLowerCase() : e.key;
    const map = {ArrowLeft: () => step(-1), ArrowRight: () => step(1), PageUp: () => step(-1), PageDown: () => step(1),
      Home: () => step(-1e6), End: () => step(1e6), 1: () => pin("original"), 2: () => pin("erased"),
      3: () => pin("translated"), " ": compare, s: () => sideB.click(), f: () => fitB.click(), e: () => toggleEdit()};
    if (map[k]) {
      e.preventDefault();
      map[k]();
    }
  };
  document.addEventListener("keydown", keys);
  window.addEventListener("resize", render);
  v.close = () => {
    document.removeEventListener("keydown", keys);
    window.removeEventListener("resize", render);
  };
  v.render = render;
  return v;
}

// --- signing in: the access code, once per browser
function signIn() {
  if (app.signedOut) return;
  app.signedOut = true;
  const open = sheets.length;
  while (sheets.length) {  // open sheets go, each as if it had been closed (the settings back beside the list...)
    const s = sheets.pop();
    s.veil.remove();
    if (s.onclose) s.onclose();
  }
  if (open) history.go(-open);
  const code = h("input", {type: "text", autocomplete: "off", autocapitalize: "characters",
    placeholder: "XXXX-XXXX", maxLength: 9, "aria-label": "Access code", enterKeyHint: "go", oninput: () => {
      const t = code.value.toUpperCase().replace(/[^A-Z0-9]/g, "").slice(0, 8);
      code.value = t.length > 4 ? `${t.slice(0, 4)}-${t.slice(4)}` : t;
    }});
  const said = h("div", {class: "box bad", hidden: true});
  const go_ = h("button", {class: "btn filled big block", type: "submit", text: "Open"});
  const el = h("section", {class: "screen login"}, h("form", {onsubmit: e => {
    e.preventDefault();
    enter(code.value);
  }}, h("img", {src: "/static/icon.svg", alt: ""}), h("h1", {text: "s-translator"}),
    h("p", {class: "muted", text: "Type the access code shown on the PC, where s-translator-web was started."}),
    code, said, go_));
  async function enter(text) {
    go_.disabled = true;
    try {
      await api("POST", "/api/login", {code: text});
      el.remove();
      app.signedOut = false;
      app.login = null;
      poll();
    } catch (e) {
      show(said, true);
      set(said, e.message);
      code.select();
    } finally {
      go_.disabled = false;
    }
  }
  document.body.append(el);
  app.login = enter;
  code.focus();
}

// --- start
build();
if (window.visualViewport) {
  // a phone's keyboard covers the bottom of the window without resizing it: the screens follow what is left
  const fitView = () => {
    const vv = window.visualViewport, typing = vv.scale < 1.02 && vv.height < window.innerHeight - 80;
    for (const el of document.querySelectorAll(".screen, .veil")) {
      el.style.height = typing ? `${vv.height}px` : "";
      el.style.top = typing ? `${vv.offsetTop}px` : "";
      el.style.bottom = typing ? "auto" : "";
    }
    if (screen && screen.name === "viewer") screen.render();  // (the page fits the room that is left)
  };
  window.visualViewport.addEventListener("resize", fitView);
  window.visualViewport.addEventListener("scroll", fitView);
}
document.addEventListener("visibilitychange", () => !document.hidden && poll());
if (history.state && history.state.sheet) history.back();  // (reloaded with a sheet open: its entry leads nowhere)
const given = codeInAddress();
(given ? api("POST", "/api/login", {code: given}).catch(tell) : Promise.resolve()).then(poll);
})();
