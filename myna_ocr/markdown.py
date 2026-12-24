"""Page HTML -> Markdown, standard library only (12-22, myna105).

The same conversion the benchmark runs apply to every engine's HTML (parsebench/_html_to_md_marks.py, which uses
BeautifulSoup), rewritten on html.parser so the package needs no new dependency:
  headings -> '#' ... '######', paragraphs -> blocks, lists -> '- ' / '1. ' items (one block each),
  tables kept as HTML (whitespace between tags removed), <pre> kept line by line, <s>/<del>/<strike> -> ~~x~~,
  <u>/<ins> -> <u>x</u> (literal), <img alt="a"> -> ![a](), blocks separated by one blank line."""
import html as _html
import re
from html.parser import HTMLParser

_BLOCK = {"p", "pre", "h1", "h2", "h3", "h4", "h5", "h6", "ul", "ol", "table", "li", "blockquote", "div",
          "section", "article", "figure", "figcaption", "body", "html"}
_VOID = {"area", "base", "br", "col", "embed", "hr", "img", "input", "link", "meta", "param", "source", "track", "wbr"}


class _El:
    __slots__ = ("name", "attrs", "children", "parent")

    def __init__(self, name, attrs, parent):
        self.name, self.attrs, self.children, self.parent = name, attrs, [], parent

    def text(self, sep: str = "") -> str:
        out = []
        def walk(e):
            for c in e.children:
                if isinstance(c, str):
                    out.append(c)
                else:
                    walk(c)
        walk(self)
        return sep.join(out)

    def html(self) -> str:
        a = "".join(f' {k}="{_html.escape(v or "", quote=True).replace("&#x27;", chr(39))}"' if v is not None else f" {k}"
                    for k, v in self.attrs)
        if self.name in _VOID:
            return f"<{self.name}{a}/>"
        inner = "".join(_html.escape(c, quote=False) if isinstance(c, str) else c.html() for c in self.children)
        return f"<{self.name}{a}>{inner}</{self.name}>"


class _Tree(HTMLParser):
    def __init__(self):
        super().__init__(convert_charrefs=True)
        self.root = _El("[document]", [], None); self.cur = self.root

    def handle_starttag(self, tag, attrs):
        e = _El(tag, attrs, self.cur); self.cur.children.append(e)
        if tag not in _VOID:
            self.cur = e

    def handle_startendtag(self, tag, attrs):
        self.cur.children.append(_El(tag, attrs, self.cur))

    def handle_endtag(self, tag):
        e = self.cur
        while e is not None and e.name != tag:
            e = e.parent
        if e is not None and e.parent is not None:   # close it (and anything left open inside it)
            self.cur = e.parent

    def handle_data(self, data):
        self.cur.children.append(data)


def _inline(el) -> str:
    return re.sub(r"\s+", " ", el.text(" ")).strip()


def _base(page_html: str) -> str:
    p = _Tree(); p.feed(page_html or ""); p.close()
    out: list[str] = []

    def emit(el):
        if isinstance(el, str):
            t = re.sub(r"\s+", " ", el).strip()
            if t:
                out.append(t)
            return
        name = el.name.lower()
        if name in ("h1", "h2", "h3", "h4", "h5", "h6"):
            t = _inline(el)
            if t:
                out.append("#" * int(name[1]) + " " + t)
        elif name == "table":
            out.append(re.sub(r">\s+<", "><", el.html()).strip())
        elif name in ("ul", "ol"):
            items = []
            for k, li in enumerate([c for c in el.children if not isinstance(c, str) and c.name == "li"]):
                t = _inline(li)
                if t:
                    items.append(("- " if name == "ul" else f"{k + 1}. ") + t)
            if items:
                out.append("\n\n".join(items))
        elif name == "pre":
            t = "\n".join(s.strip() for s in el.text().splitlines() if s.strip())
            if t:
                out.append(t)
        elif name in ("p", "li", "figcaption", "blockquote") or not any(
                not isinstance(c, str) and c.name.lower() in _BLOCK for c in el.children):
            t = _inline(el)
            if t:
                out.append(t)
        else:
            for c in el.children:
                emit(c)

    for c in p.root.children:
        emit(c)
    return "\n\n".join(out) + "\n"


_OPEN_S = re.compile(r"<(s|del|strike)\b[^>]*>", re.I)
_CLOSE_S = re.compile(r"</(s|del|strike)\s*>", re.I)
_OPEN_U = re.compile(r"<(u|ins)\b[^>]*>", re.I)
_CLOSE_U = re.compile(r"</(u|ins)\s*>", re.I)
_TABLE = re.compile(r"<table\b.*?</table\s*>", re.I | re.S)
_IMG = re.compile(r"<img\b[^>]*?\balt=\"([^\"]*)\"[^>]*>", re.I)


def _inline_marks(h: str) -> str:
    h = _OPEN_S.sub("~~", h); h = _CLOSE_S.sub("~~", h)
    h = _OPEN_U.sub("&lt;u&gt;", h)
    return _CLOSE_U.sub("&lt;/u&gt;", h)


def _img_md(m) -> str:
    a = _html.unescape(m.group(1)).replace("[", "(").replace("]", ")")
    return "<p>" + _html.escape("![" + a + "]()", quote=False) + "</p>"


def html_to_markdown(page_html: str) -> str:
    """Markdown for one page's HTML (Page.html)."""
    h = page_html or ""
    if "<img" in h:
        h = _IMG.sub(_img_md, h)
    if not re.search(r"<(s|del|strike|u|ins)\b", h, re.I):
        return _base(h)
    out, last = [], 0
    for m in _TABLE.finditer(h):
        out.append(_inline_marks(h[last:m.start()])); out.append(m.group(0)); last = m.end()
    out.append(_inline_marks(h[last:]))
    return _base("".join(out))
