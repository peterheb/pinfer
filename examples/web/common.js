/* What the chat (chat.html) and the OCR workspace (ocr.html) share, loaded
 * by each before its own script: the brand and the icons, the settings and
 * their drawer, the server and what it runs, Markdown and math as both draw
 * text, and the helpers for files and pictures.
 *
 * A page that loads it has the elements it names - brand, about, dot and
 * dot2 for the server's state, side and scrim, gear and the drawer with its
 * url, maxtok and theme rows - and defines served(), which probe() calls
 * with what it finds. The Makefile puts this file in place of the line that
 * loads it, so each page as served is one file. */
/* ---------------------------------------------------------------- BRAND -- */
const BRAND = {
  name: "p·infer",                 // "·" is rendered in the accent colour
  tagline: "Runs on whatever you have.",
  // a hint is the text it puts in the box, or [what it says, what it puts there]
  hints: ["Explain how a hash map works",
          ["Chocolate cookie recipe", "How do I make chocolate chip cookies?"],
          "Convert 34°C to F", "Summarize this in one line:\n"],
  about: "pinfer — a small inference engine for small models, on hardware without a real GPU.",
  // the mark, put on the page with the icons below: <use href="#logo"> wherever it appears
  mark: `
    <radialGradient id="pt-turn" cx=".46" cy=".4" r=".64"><stop offset=".6" stop-color="#5a2f12" stop-opacity="0"/><stop offset="1" stop-color="#5a2f12" stop-opacity=".42"/></radialGradient>
    <radialGradient id="pt-glow" cx=".34" cy=".24" r=".42"><stop offset="0" stop-color="#ffe4b5" stop-opacity=".6"/><stop offset="1" stop-color="#ffe4b5" stop-opacity="0"/></radialGradient>
    <linearGradient id="pt-skin" x2="0" y2="1"><stop offset="0" stop-color="#e0ab6d"/><stop offset=".5" stop-color="#c3864b"/><stop offset=".84" stop-color="#9c6033"/><stop offset="1" stop-color="#a3683a"/></linearGradient>
    <clipPath id="pt-body"><path d="M-1.1 33.4c-.2-3.8.8-7.5 2.1-10.5 1.3-3.1 3.1-5.8 5.6-7.7 2.4-1.9 5.7-3 9.1-3.9 3.4-.8 7.4-.9 11.2-1 3.7-.1 7.6.4 11.2.5 3.6.2 7.2-.4 10.5.2 3.2.5 6.5 1.4 9 3.1 2.6 1.8 4.9 4.5 6.3 7.4 1.4 2.8 2.1 6.5 2.1 9.8 0 3.2-.5 7-2.1 9.8-1.5 2.8-3.9 5.1-7 7-3 1.8-7.1 3.2-11.1 4.1-4.1 1-9 1.2-13.3 1.4-4.3.3-8.8.7-12.6.4-3.9-.3-7.6-.6-10.5-2.1s-5.3-3.6-7-6.6C.7 42.2-.9 37.1-1.1 33.4"/></clipPath>
    <symbol id="logo" viewBox="0 0 64 64">
      <g clip-path="url(#pt-body)" transform="rotate(-40 32 32)">
        <path fill="url(#pt-skin)" d="M-1.2 10.2h67.3v44H-1.2z"/>
        <path fill="url(#pt-turn)" d="M-1.2 10.2h67.3v44H-1.2z"/>
        <path fill="url(#pt-glow)" d="M-1.2 10.2h67.3v44H-1.2z"/>
        <g fill="#7e4a22">
          <ellipse cx="7.3" cy="37.6" opacity=".5" rx=".91" ry=".63" transform="rotate(20 7.3 37.6)"/><ellipse cx="14.3" cy="29.2" opacity=".45" rx=".77" ry=".56" transform="rotate(-30 14.3 29.2)"/>
          <ellipse cx="22" cy="46.7" opacity=".55" rx=".98" ry=".63" transform="rotate(10 22 46.7)"/><ellipse cx="32.5" cy="33.4" opacity=".45" rx=".7" ry=".52" transform="rotate(40 32.5 33.4)"/>
          <ellipse cx="40.2" cy="43.9" opacity=".5" rx=".84" ry=".56" transform="rotate(-15 40.2 43.9)"/><ellipse cx="45.1" cy="27.8" opacity=".45" rx=".77" ry=".56" transform="rotate(25 45.1 27.8)"/>
          <ellipse cx="50.7" cy="18" opacity=".4" rx=".7" ry=".49" transform="rotate(-10 50.7 18)"/><ellipse cx="59.7" cy="29.2" opacity=".5" rx=".84" ry=".59" transform="rotate(35 59.7 29.2)"/>
          <ellipse cx="58.3" cy="41.8" opacity=".5" rx=".7" ry=".52" transform="rotate(-25 58.3 41.8)"/><ellipse cx="12.9" cy="46.7" opacity=".45" rx=".63" ry=".49"/>
          <ellipse cx="29.7" cy="24.3" opacity=".35" rx=".63" ry=".49" transform="rotate(60 29.7 24.3)"/>
        </g>
        <path fill="none" stroke="#efc08a" stroke-linecap="round" stroke-opacity=".6" stroke-width=".78" d="M10.4 35.6q1.4.5 2.7-.5m24.2-12.5q1.2.9 2.5.4m12.9 15.5q1.4.3 2.4-.8m-28.8 6.7q1.1.8 2.3.2"/>
        <path fill="none" stroke="#5e3314" stroke-linecap="round" stroke-width="1.12" d="M9.6 34.7q1.7-1.6 3.9-.6m23.4-12.5q2-1.1 3.6.5m11.3 15.7q1.3-1.9 3.5-1.2m-29.4 6.8q1.8-1.2 3.3.3"/>
        <ellipse cx="18.5" cy="18" fill="#fff6e4" opacity=".55" rx="8.39" ry="2.31" transform="rotate(-4 18.5 18)"/>
      </g>
    </symbol>`
};
/* ------------------------------------------------------------ /BRAND -- */

const $ = id => document.getElementById(id);
const esc = s => s.replace(/[&<>"]/g, c => ({ "&": "&amp;", "<": "&lt;", ">": "&gt;", '"': "&quot;" }[c]));
const wordmark = () => esc(BRAND.name).replace("·", "<i>·</i>");
// the mark and the icons, once, for every <use href="#..."> on the page. The
// gear is Feather's "settings"; image, copy, check and download are
// Feather's too (MIT).
const ICONS = `
  <symbol id="i-plus" viewBox="0 0 24 24"><path d="M12 5v14M5 12h14" fill="none" stroke="currentColor" stroke-width="2" stroke-linecap="round"/></symbol>
  <symbol id="i-gear" viewBox="0 0 24 24"><g fill="none" stroke="currentColor" stroke-width="1.8" stroke-linecap="round" stroke-linejoin="round"><circle cx="12" cy="12" r="3"/><path d="M19.4 15a1.65 1.65 0 0 0 .33 1.82l.06.06a2 2 0 0 1 0 2.83 2 2 0 0 1-2.83 0l-.06-.06a1.65 1.65 0 0 0-1.82-.33 1.65 1.65 0 0 0-1 1.51V21a2 2 0 0 1-2 2 2 2 0 0 1-2-2v-.09A1.65 1.65 0 0 0 9 19.4a1.65 1.65 0 0 0-1.82.33l-.06.06a2 2 0 0 1-2.83 0 2 2 0 0 1 0-2.83l.06-.06a1.65 1.65 0 0 0 .33-1.82 1.65 1.65 0 0 0-1.51-1H3a2 2 0 0 1-2-2 2 2 0 0 1 2-2h.09A1.65 1.65 0 0 0 4.6 9a1.65 1.65 0 0 0-.33-1.82l-.06-.06a2 2 0 0 1 0-2.83 2 2 0 0 1 2.83 0l.06.06a1.65 1.65 0 0 0 1.82.33H9a1.65 1.65 0 0 0 1-1.51V3a2 2 0 0 1 2-2 2 2 0 0 1 2 2v.09a1.65 1.65 0 0 0 1 1.51 1.65 1.65 0 0 0 1.82-.33l.06-.06a2 2 0 0 1 2.83 0 2 2 0 0 1 0 2.83l-.06.06a1.65 1.65 0 0 0-.33 1.82V9a1.65 1.65 0 0 0 1.51 1H21a2 2 0 0 1 2 2 2 2 0 0 1-2 2h-.09a1.65 1.65 0 0 0-1.51 1z"/></g></symbol>
  <symbol id="i-menu" viewBox="0 0 24 24"><path d="M4 7h16M4 12h16M4 17h16" fill="none" stroke="currentColor" stroke-width="2" stroke-linecap="round"/></symbol>
  <symbol id="i-up" viewBox="0 0 24 24"><path d="M12 19V6m0 0-6 6m6-6 6 6" fill="none" stroke="currentColor" stroke-width="2.2" stroke-linecap="round" stroke-linejoin="round"/></symbol>
  <symbol id="i-stop" viewBox="0 0 24 24"><rect x="7" y="7" width="10" height="10" rx="2" fill="currentColor"/></symbol>
  <symbol id="i-x" viewBox="0 0 24 24"><path d="M6 6l12 12M18 6 6 18" fill="none" stroke="currentColor" stroke-width="2" stroke-linecap="round"/></symbol>
  <symbol id="i-image" viewBox="0 0 24 24"><g fill="none" stroke="currentColor" stroke-width="1.8" stroke-linecap="round" stroke-linejoin="round"><rect x="3" y="3" width="18" height="18" rx="2"/><circle cx="8.5" cy="8.5" r="1.5"/><path d="M21 15l-5-5L5 21"/></g></symbol>
  <symbol id="i-copy" viewBox="0 0 24 24"><g fill="none" stroke="currentColor" stroke-width="1.8" stroke-linecap="round" stroke-linejoin="round"><rect x="9" y="9" width="13" height="13" rx="2"/><path d="M5 15H4a2 2 0 0 1-2-2V4a2 2 0 0 1 2-2h9a2 2 0 0 1 2 2v1"/></g></symbol>
  <symbol id="i-check" viewBox="0 0 24 24"><path d="M20 6 9 17l-5-5" fill="none" stroke="currentColor" stroke-width="2" stroke-linecap="round" stroke-linejoin="round"/></symbol>
  <symbol id="i-down" viewBox="0 0 24 24"><g fill="none" stroke="currentColor" stroke-width="1.8" stroke-linecap="round" stroke-linejoin="round"><path d="M21 15v4a2 2 0 0 1-2 2H5a2 2 0 0 1-2-2v-4"/><path d="M7 10l5 5 5-5M12 15V3"/></g></symbol>
`;
document.body.insertAdjacentHTML("afterbegin", '<svg width="0" height="0" style="position:absolute" aria-hidden="true"><defs>' +
                                               BRAND.mark + ICONS + "</defs></svg>");
$("brand").innerHTML = wordmark();
$("about").textContent = BRAND.about;
document.title = BRAND.name;

/* ---------------------------------------------------------------- state -- */
const store = {
  get(k, d) { try { const v = localStorage.getItem("pinfer." + k); return v ? JSON.parse(v) : d; } catch { return d; } },
  set(k, v) { try { localStorage.setItem("pinfer." + k, JSON.stringify(v)); return true; } catch { return false; } }
};
// served by `pinfer serve` itself, the server is wherever the page came from
const here = /^https?:/.test(location.protocol) ? location.origin : "http://127.0.0.1:8000";
const settings = Object.assign({
  url: here, system: "", temp: null, maxtok: null, budget: null,
  json: false, level: "medium", theme: "", tables: "html"
}, store.get("settings", {}));
let model = null;                        // /v1/models's pinfer block, once fetched
let streaming = null;                    // AbortController while a reply, or a page's reading, is arriving
const saveSettings = () => store.set("settings", settings);

/* ------------------------------------------------------------- markdown -- */
// Enough of it for a chat reply and its reasoning: fences, headings, lists,
// quotes, tables (pipe and HTML), inline code/bold/italic/links. Text is
// escaped first, so the model can write anything it likes. A fence or an
// HTML table still open mid-stream renders as one.
function inline(s) {
  return s.replace(/`([^`]+)`/g, (_, c) => "<code>" + c + "</code>")
          .replace(/\*\*([^*]+)\*\*/g, "<b>$1</b>")
          .replace(/(^|[^*\w])\*([^*\s][^*]*?)\*(?!\w)/g, "$1<i>$2</i>")
          .replace(/\[([^\]]+)\]\((https?:\/\/[^)\s]+)\)/g, '<a href="$2" target="_blank" rel="noopener">$1</a>');
}
// A list, nested by indentation: an item indented past the one above it opens
// a list inside that item, as reasoning traces write their sub-steps
// ("1. **Plan:**" then "   *   a point"). Flattened, those sub-points became
// numbered items counting on from their parent. An ordered list keeps the
// number it starts at, as CommonMark does: a model's steps split by display
// math are three lists, 1. 2. 3., not 1. 1. 1. A change between bullets and
// numbers at one depth starts a new list, as CommonMark's does.
const LI = /^(\s*)([-*+]|\d+\.)\s+(.*)/;
const indent = ws => ws.replace(/\t/g, "    ").length;
function list(lines, i, base) {
  const first = lines[i].match(LI), ol = /\d/.test(first[2]), start = ol ? parseInt(first[2], 10) : 1;
  const items = [];
  while (i < lines.length) {
    const m = lines[i].match(LI);
    if (!m) break;
    const d = indent(m[1]);
    if (d < base) break;
    if (d > base && items.length) { const [sub, j] = list(lines, i, d); items[items.length - 1] += sub; i = j; continue; }
    if (items.length && /\d/.test(m[2]) !== ol) break;
    items.push(inline(m[3])); i++;
  }
  const tag = ol ? "ol" : "ul", open = ol && start !== 1 ? `<ol start="${start}">` : `<${tag}>`;
  return [open + items.map(x => "<li>" + x + "</li>").join("") + `</${tag}>`, i];
}
function md(src) {
  const lines = esc(src).split("\n"), out = [];
  let i = 0;
  const para = [];
  const flush = () => { if (para.length) { out.push("<p>" + inline(para.join("\n")) + "</p>"); para.length = 0; } };
  while (i < lines.length) {
    const l = lines[i];
    let m;
    if ((m = l.match(/^```(\w*)/))) {
      flush(); const buf = []; i++;
      while (i < lines.length && !lines[i].startsWith("```")) buf.push(lines[i++]);
      i++;
      out.push('<pre><code class="lang-' + m[1] + '">' + buf.join("\n") + "</code></pre>");
    } else if ((m = l.match(/^(#{1,6})\s+(.*)/))) {
      flush(); const n = Math.min(m[1].length, 3); out.push(`<h${n}>` + inline(m[2]) + `</h${n}>`); i++;
    } else if (LI.test(l)) {
      flush(); const [html, j] = list(lines, i, indent(l.match(LI)[1])); out.push(html); i = j;
    } else if (l.startsWith("&gt;")) {
      flush(); const q = [];
      while (i < lines.length && lines[i].startsWith("&gt;")) q.push(lines[i++].replace(/^&gt;\s?/, ""));
      out.push("<blockquote>" + md(q.map(x => x.replace(/&(amp|lt|gt|quot);/g, (_, e) => ({ amp: "&", lt: "<", gt: ">", quot: '"' }[e]))).join("\n")) + "</blockquote>");
    } else if (/^\|.*\|\s*$/.test(l) && i + 1 < lines.length && /^\|[\s:|-]+\|\s*$/.test(lines[i + 1])) {
      flush(); const cells = r => r.trim().replace(/^\||\|$/g, "").split("|").map(c => inline(c.trim()));
      let t = "<table><tr>" + cells(l).map(c => "<th>" + c + "</th>").join("") + "</tr>"; i += 2;
      while (i < lines.length && /^\|.*\|\s*$/.test(lines[i])) t += "<tr>" + cells(lines[i++]).map(c => "<td>" + c + "</td>").join("") + "</tr>";
      out.push(t + "</table>");
    } else if (/^\s*&lt;table(?:\s|&gt;)/i.test(l)) {
      // An HTML table in any of the shapes models write one: a row a line, as
      // the server writes an OTSL table (core/otsl.c); indented over many
      // lines (LightOnOCR-3); or all on one line (OvisOCR3). It runs to its
      // </table>, or to the end while it is still arriving, and whatever
      // follows that on its line is read as the next line.
      flush(); const t = [];
      let end = -1;
      while (i < lines.length && (end = lines[i].search(/&lt;\/table\s*&gt;/i)) < 0) t.push(lines[i++]);
      if (end >= 0) {
        const after = lines[i].slice(end).replace(/^&lt;\/table\s*&gt;/i, "");
        t.push(lines[i].slice(0, end));
        if (after.trim()) lines[i] = after; else i++;
      }
      out.push("<table>" + table(t.join("\n")) + "</table>");
    } else if (/^(\*\s*){3,}$|^(-\s*){3,}$/.test(l)) { flush(); out.push("<hr>"); i++; }
    else if (!l.trim()) { flush(); i++; }
    else { para.push(l); i++; }
  }
  flush();
  return out.join("");
}
// An HTML table's insides, escaped, with only its shape let back: the tags
// below, without any attribute but a span (a model's border, class and style
// go). Any other tag stays text, as does the cells' text, with the inline
// Markdown a pipe table's cells get; an entity in it reads as the character
// it names, whether the model wrote it (&dollar;, &#x27;) or the server did
// (the &amp; core/otsl.c escapes a cell's & to). A tag is a name, then a
// space, a / or its >, and no < before that >: so a < in a cell's text, as
// in a<b, stays text. A tag still being written, at the end of a table still
// arriving, is left out until whole. A formula in a cell is HTML as the rest
// of the cell is, so its placeholder is marked as a cell's (t), for rich() to
// read its entities too: the server writes a cell's \(p<0.05\) as
// \(p&lt;0.05\).
const TABLE_TAGS = /^(?:thead|tbody|tfoot|tr|th|td|br|sub|sup|b|strong|i|em)$/;
// an entity, escaped with the text it is in, let back to name its character
const entities = s => s.replace(/&amp;(#\d{1,7}|#x[0-9a-f]{1,6}|[a-z][a-z0-9]{1,31});/gi, "&$1;");
function table(s) {
  s = s.replace(/^\s*&lt;table(?:(?!&gt;)[^])*(?:&gt;|$)/i, "")        // its own opening tag
       .replace(/&lt;\/?[a-z][a-z0-9]*(?:(?!&gt;|&lt;)[^])*$/i, "");
  const text = t => entities(inline(t)).replace(/\uE000/g, "\uE000t");
  const spans = a => (a.match(/\b(?:col|row)span\s*=\s*(?:&quot;|')?\d+/gi) || [])
    .map(x => " " + x.toLowerCase().replace(/\s*=\s*(?:&quot;|')?/, '="') + '"').join("");
  let html = "", at = 0;
  for (const m of s.matchAll(/&lt;(\/?)([a-z][a-z0-9]*)(?=[\s/]|&gt;)((?:(?!&gt;|&lt;)[^])*?)\/?&gt;/gi)) {
    const tag = m[2].toLowerCase();
    html += text(s.slice(at, m.index)) + (TABLE_TAGS.test(tag) ? "<" + m[1] + tag + (m[1] ? "" : spans(m[3])) + ">" : m[0]);
    at = m.index + m[0].length;
  }
  return html + text(s.slice(at));
}


/* ----------------------------------------------------------------- math -- */
// KaTeX, if the CDN answered; otherwise each formula stays as the model wrote
// it, delimiters and all. Either way math comes out of the source before the
// markdown does, so a * or _ inside it is never read as emphasis: each span is
// replaced by a placeholder that escaping and markdown pass through untouched,
// then put back, rendered to HTML or escaped as written. formulas() finds the
// spans for both, so a page with no uplink shows as written the spans KaTeX
// would draw. While a reply streams, only spans that end before its last
// newline come out, so a line's math appears when the line is done and a
// half-written $ never flickers. Rendered spans are kept, since the reply is
// redrawn on every token.
const tex = new Map();                       // strict + displayMode + output + source -> HTML
// A span's body as KaTeX's HTML. What KaTeX cannot read it shows as written,
// in --fg-2; strict, it throws instead, and this is null.
function katexOf(src, display, output, strict = false) {
  const key = (strict ? "S" : "") + (display ? "D" : "i") + output + src;
  if (!tex.has(key)) {
    let html = null;
    try {
      html = katex.renderToString(
        // KaTeX has no @{..} column glue, and models write it; {r@{\quad}l} -> {rl}
        src.replace(/(\\begin\{array\}\{)([^}]*(?:@\{[^}]*\}[^}]*)+)\}/g,
                    (_, a, cols) => a + cols.replace(/@\{[^}]*\}/g, "") + "}"),
        { displayMode: display, throwOnError: strict, output,
          errorColor: getComputedStyle(document.documentElement).getPropertyValue("--fg-2").trim() });
    } catch (e) { if (!strict) throw e; }        // not strict, only a fault in KaTeX itself throws
    tex.set(key, html);
  }
  return tex.get(key);
}
// src with each math span up to `upto` swapped for \uE000n\uE001, and the
// spans: each as written, delimiters and all, its body and whether it is
// display math. Code (fences and `spans`) is left alone. $..$ follows pandoc's
// rule, so "$5 and $10" stays money: the opening $ has a non-space after it,
// and the next $ closes the span if it has a non-space before it and no digit
// after. If that $ cannot close, the opening one is text: a span that looked
// on for a later $ would hold that one bare, which KaTeX cannot read. So in
// "$5 for $x^*$" the formula is $x^*$, and in OvisOCR3's 1.4 $\pm$0.5 $^{*}$
// (olmOCR-bench multi_column 0b128dec) it is $^{*}$. A span is on one line and
// backtick, so "$5 and `$x$`" leaves the code span whole, and short of a
// table's cell or row tag, HTML's or OTSL's: on olmOCR-bench's invoice
// 78643402 (headers_footers), Xiaomi-OCR-0's $503,458.80 would close at the $
// of $ 2,497,995.60 two cells on, the tags between drawn as math, or offline
// shown as text.
const CELL = /^<(?:\/?(?:td|th|tr|thead|tbody|tfoot|table)[\s/>]|(?:fcel|ecel|lcel|ucel|xcel|nl|ched|rhed|srow)>)/i;
function formulas(src, upto) {
  const found = [];
  let out = "", i = 0;
  const put = (body, display, end) => {
    found.push({ src: src.slice(i, end), body, display });
    out += "\uE000" + (found.length - 1) + "\uE001"; i = end;
  };
  while (i < src.length) {
    const c = src[i];
    if (src.startsWith("```", i) && (i === 0 || src[i - 1] === "\n")) {
      const e = src.indexOf("\n```", i + 3), j = e < 0 ? src.length : e + 4;
      out += src.slice(i, j); i = j; continue;
    }
    if (c === "`") {
      const e = src.indexOf("`", i + 1);
      if (e > 0 && !src.slice(i, e).includes("\n")) { out += src.slice(i, e + 1); i = e + 1; continue; }
    }
    if (c === "\\" && src[i + 1] === "$") { out += "$"; i += 2; continue; }
    // a display block not yet closed while streaming stays as text to the
    // end, so no $ inside it renders as inline math in the meantime
    const block = (close, display) => {
      const e = src.indexOf(close, i + 2);
      if (e >= 0 && e + 2 <= upto && (display || !src.slice(i, e).includes("\n"))) { put(src.slice(i + 2, e), display, e + 2); return true; }
      if (!display) return false;
      const j = e >= 0 ? e + 2 : upto < src.length ? src.length : i + 2;
      out += src.slice(i, j); i = j; return true;
    };
    if (c === "\\" && src[i + 1] === "[" && block("\\]", true)) continue;
    if (c === "\\" && src[i + 1] === "(" && block("\\)", false)) continue;
    if (src.startsWith("$$", i) && block("$$", true)) continue;
    if (c === "$" && src[i + 1] && !/\s/.test(src[i + 1])) {
      let e = i + 1;
      while (e < src.length && src[e] !== "\n" && src[e] !== "`" && !(src[e] === "<" && CELL.test(src.slice(e, e + 8))) &&
             !(src[e] === "$" && src[e - 1] !== "\\")) e++;
      if (src[e] === "$" && !/\s/.test(src[e - 1]) && !/\d/.test(src[e + 1] || "") && e + 1 <= upto) {
        put(src.slice(i + 1, e), false, e + 1); continue;
      }
    }
    out += c; i++;
  }
  return { out, found };
}
// src as markdown, a reply's or its reasoning's, its math rendered or as
// written; `live` holds back whatever is after the last newline. A span in an
// HTML table's cell (t) reads its entities as the cell does, as written and
// for KaTeX, which is given the characters they name.
function rich(src, live, output = "htmlAndMathml") {
  src = src.replace(/[\uE000\uE001]/g, "");
  const { out, found } = formulas(src, live ? src.lastIndexOf("\n") + 1 : src.length);
  return md(out).replace(/\uE000(t?)(\d+)\uE001/g, (_, cell, n) => {
    const f = found[n];
    if (window.katex) return katexOf(cell ? chars(f.body) : f.body, f.display, output);
    return cell ? entities(esc(f.src)) : esc(f.src);
  });
}
// text with each entity read as the character it names, which the browser
// knows by name, asked of it one entity at a time
const named = document.createElement("textarea");
const chars = s => s.replace(/&(#\d{1,7}|#x[0-9a-f]{1,6}|[a-z][a-z0-9]{1,31});/gi, e => { named.innerHTML = e; return named.value; });

/* ---------------------------------------------------------------- files -- */
// A page a board serves over plain http on the LAN is not a secure context,
// and there the browser has no navigator.clipboard: the old way still works.
async function copyText(t) {
  try { await navigator.clipboard.writeText(t); return true; } catch {}
  const a = document.createElement("textarea");
  a.value = t; a.style.position = "fixed"; a.style.opacity = "0";
  document.body.appendChild(a); a.select();
  let ok = false;
  try { ok = document.execCommand("copy"); } catch {}
  a.remove();
  return ok;
}
// a file for the browser to save, made here: nothing is fetched
function download(text, name, type) {
  const a = document.createElement("a");
  a.href = URL.createObjectURL(new Blob([text], { type }));
  a.download = name;
  document.body.appendChild(a); a.click(); a.remove();
  setTimeout(() => URL.revokeObjectURL(a.href), 1000);
}
const safeName = (s, d) => s.replace(/[^\w\- ]+/g, "").trim().slice(0, 60) || d;

/* ------------------------------------------------------------- settings -- */
// The drawer's rows both pages have: the server, the length of a reply and
// the theme. A page wires its own rows, and its applySettings() puts them
// all in place, these with showCommon().
function showCommon() {
  $("url").value = settings.url; $("maxtok").value = settings.maxtok ?? ""; $("theme").value = settings.theme;
  document.documentElement.dataset.theme = settings.theme;
}
$("gear").onclick = () => { $("drawer").hidden = false; };
$("closeset").onclick = () => { $("drawer").hidden = true; };
$("drawer").addEventListener("click", e => { if (e.target === $("drawer")) $("drawer").hidden = true; });
$("url").onchange = () => { settings.url = $("url").value.trim(); seen = ""; saveSettings(); probe(); };
$("maxtok").onchange = () => { settings.maxtok = Number($("maxtok").value) || null; saveSettings(); };
$("theme").onchange = () => { settings.theme = $("theme").value; saveSettings(); showCommon(); };
// the side, a drawer on a narrow screen
const openSide = () => { $("side").classList.add("open"); $("scrim").hidden = false; };
const closeSide = () => { $("side").classList.remove("open"); $("scrim").hidden = true; };
$("scrim").onclick = closeSide;
document.addEventListener("keydown", e => { if (e.key === "Escape") { $("drawer").hidden = true; closeSide(); } });

/* ---------------------------------------------------------------- model -- */
// Asked at load, when the server setting changes, after a request fails, and
// every 10 s while the page is in view, so the dot follows a server that
// stops or restarts under an open page. The server answers one request at a
// time, so a question asked while someone else's reply is generating waits
// for it: one ask with no answer in 5 s is "busy or out of reach" (grey). A
// refused connection is "down" (red), and so is a second silent ask in a
// row, since some networks drop a connection to a closed port instead of
// refusing it (WSL2 does), and there silence is all a stopped server gives.
// What it finds goes to the page's served(id, host, down): the file's name,
// or "" with `down` the sentence for a server that is not there. A file that
// reads pages has the OCR workspace, any other the chat: ocrOf() is how both
// tell, so neither sends the other back.
const DOWN = "nothing answered at ";
let probing = false, seen = "", quiet = 0;    // seen: the /v1/models entry drawn; quiet: silent asks in a row
const ocrOf = m => m && m.ocr && typeof m.ocr === "object" ? m.ocr : null;
async function probe() {
  if (probing) return;
  probing = true;
  const dot = (c, title) => { for (const d of [$("dot"), $("dot2")]) { d.className = "dot " + c; d.title = title; } };
  const host = settings.url.replace(/^https?:\/\//, "");
  try {
    const r = await fetch(settings.url.replace(/\/+$/, "") + "/v1/models",
                          { signal: AbortSignal.timeout ? AbortSignal.timeout(5000) : undefined });
    const m = (await r.json()).data[0];
    quiet = 0;
    dot("ok", "the server is answering");
    if (JSON.stringify(m) === seen) return;     // nothing changed: leave the controls be
    seen = JSON.stringify(m);
    model = m.pinfer || { reasoning: "none" };
    served(m.id, host, "");
  } catch (e) {
    const silent = e.name === "TimeoutError";
    if (silent && ++quiet < 2) { dot("", "no answer in 5 s: busy with another reply, or out of reach"); return; }
    seen = ""; model = null;
    dot("err", "nothing is answering");
    served("", host, DOWN + settings.url + (silent ? " for 15 s: busy with another chat, or stopped"
                                                     : " — start one with: pinfer serve <model.pnf>"));
  } finally { probing = false; }
}
setInterval(() => { if (!document.hidden && !streaming) probe(); }, 10000);
document.addEventListener("visibilitychange", () => { if (!document.hidden && !streaming) probe(); });

/* ------------------------------------------------------------- pictures -- */
// A JPEG or PNG goes to the server as the file itself, when it is within
// what /v1/models says the engine reads (pinfer.vision.max_file_bytes and
// max_file_pixels): the engine turns it upright, lays any transparency on
// white and resizes it as Pillow does, byte for byte, so the model sees what
// it would under transformers, which a canvas's resize is not. Anything
// else the browser can show - WebP, GIF, HEIC, AVIF, a file over the caps -
// is decoded here, laid on white, resized by a canvas to what the encoder
// wants (both sides a multiple of `multiple`, the area between min_pixels
// and max_pixels), and sent as binary PPM written by hand. Nothing is
// fetched: a phone on a board's own network attaches a photo with nothing
// installed.

// The engine's own resize rule, which /v1/models names: Qwen2-VL's
// smart_resize (the nearest multiple on each side, then scaled into the
// budget keeping the aspect) or Gemma 4's aspect-ratio-preserving one
// (scaled to the budget's area, each side floored to a multiple). A size
// either returns is one the engine's resize maps to itself.
function fit(w, h, v) {
  const f = v.multiple;
  if (v.resize === "aspect_ratio_preserving") {
    const k = Math.sqrt(v.max_pixels / (w * h));
    let H = Math.floor(k * h / f) * f, W = Math.floor(k * w / f) * f;
    const most = v.max_pixels / f;            // a side of one cell, the other capped
    if (!H) { H = f; W = Math.min(Math.floor(w / h) * f, most); }
    else if (!W) { W = f; H = Math.min(Math.floor(h / w) * f, most); }
    return [Math.max(W, f), Math.max(H, f)];
  }
  // the nearest multiple, a side halfway between two going to the even one,
  // as Python's round() and the engine's (pn_round_half_even) do: 656 px is
  // 20 cells of 32 there, not 21, and a side under half a cell is none, so
  // the area is under min_pixels and scaled up
  const near = x => { const q = Math.floor(x / f), r = x - q * f; return (2 * r > f || 2 * r === f && q % 2 ? q + 1 : q) * f; };
  let W = near(w), H = near(h);
  if (W * H > v.max_pixels) {
    const b = Math.sqrt(w * h / v.max_pixels);
    W = Math.max(f, Math.floor(w / b / f) * f); H = Math.max(f, Math.floor(h / b / f) * f);
  } else if (W * H < v.min_pixels) {
    const b = Math.sqrt(v.min_pixels / (w * h));
    W = Math.ceil(w * b / f) * f; H = Math.ceil(h * b / f) * f;
  }
  return [W, H];
}
// The size the engine reads a picture at before fit()'s rule applies
// (core/resize.c, pn_image_read_size): its own, or where its long edge is
// under `edge`, enlarged toward it by `scale` at the most, the aspect kept
// and the short side to the nearest pixel. An OCR page task's edge and scale
// are the page_edge and page_scale /v1/models lists; anything else is read
// at its own size, edge and scale 0.
function readSize(w, h, edge, scale) {
  const long = Math.max(w, h), short = Math.min(w, h);
  if (!edge || !(scale >= 2) || !short || long >= edge) return [w, h];
  const L = Math.min(edge, long * scale), s = Math.round(short * L / long);
  return w >= h ? [L, s] : [s, L];
}
const loadImg = src => new Promise((ok, no) => {
  const i = new Image();
  i.onload = () => ok(i); i.onerror = () => no(new Error("this browser cannot read that picture"));
  i.src = src;
});
function canvasOf(img, w, h) {
  const c = document.createElement("canvas"); c.width = w; c.height = h;
  const g = c.getContext("2d");
  g.fillStyle = "#fff"; g.fillRect(0, 0, w, h);     // what shows through a transparent one
  g.imageSmoothingQuality = "high";
  g.drawImage(img, 0, 0, w, h);
  return c;
}
// the bytes decide, as they do for the engine: a file's name and type can lie
async function sniff(f) {
  const b = new Uint8Array(await f.slice(0, 8).arrayBuffer());
  if (b[0] === 0xff && b[1] === 0xd8 && b[2] === 0xff) return "image/jpeg";
  if (b[0] === 0x89 && b[1] === 0x50 && b[2] === 0x4e && b[3] === 0x47) return "image/png";
  return null;
}
function base64(bytes) {
  let bin = "";
  for (let i = 0; i < bytes.length; i += 0x8000) bin += String.fromCharCode.apply(null, bytes.subarray(i, i + 0x8000));
  return btoa(bin);
}
// whether a file goes to the server as it is: a JPEG or PNG within what the
// engine reads, as above
const sendsAsIs = (f, type, nw, nh, v) => !!type && f.size <= v.max_file_bytes && nw * nh <= v.max_file_pixels
                                          && Math.max(nw, nh) <= 65535;      // the engine's longest side
// a canvas as binary PPM, which the engine reads without a decoder
function toPPM(c) {
  const w = c.width, h = c.height, px = c.getContext("2d").getImageData(0, 0, w, h).data;
  const head = `P6\n${w} ${h}\n255\n`, out = new Uint8Array(head.length + w * h * 3);
  for (let i = 0; i < head.length; i++) out[i] = head.charCodeAt(i);
  for (let s = 0, d = head.length; s < px.length; s += 4) { out[d++] = px[s]; out[d++] = px[s + 1]; out[d++] = px[s + 2]; }
  return "data:image/x-portable-pixmap;base64," + base64(out);
}
