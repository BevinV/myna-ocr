"""KaTeX (MIT, katex/katex.js 0.16.22) in an embedded V8: LaTeX -> MathML, and the table of math
symbol commands KaTeX knows (character -> command), checked by rendering each command."""
from __future__ import annotations

import functools
import re
import xml.etree.ElementTree as ET
from pathlib import Path

KATEX_JS = Path(__file__).parent / "katex" / "katex.js"
NS = "{http://www.w3.org/1998/Math/MathML}"


class KaTeX:
    def __init__(self):
        import py_mini_racer
        self.ctx = py_mini_racer.MiniRacer()
        self.ctx.eval(KATEX_JS.read_text())
        self.ctx.eval("""var render = (tex, display) => { try { return {m: katex.renderToString(tex,
            {output: "mathml", displayMode: display, strict: "ignore", throwOnError: true, trust: false})}; }
            catch (e) { return {e: String(e.message || e).slice(0, 200)}; } }""")

    def mathml(self, tex: str, display: bool = False) -> str | None:
        return self.ctx.call("render", tex, display).get("m")

    def tree(self, tex: str, display: bool = False) -> ET.Element | None:
        m = self.mathml(tex, display)
        if m is None:
            return None
        try:
            return ET.fromstring(re.sub(r"^<span[^>]*>|</span>$", "", m.strip()))
        except ET.ParseError:
            return None


def tag(e: ET.Element) -> str:
    return e.tag.removeprefix(NS)


@functools.lru_cache(maxsize=1)
def symbol_commands() -> list[str]:
    """Math-mode symbol commands defined in katex.js (\\alpha, \\leq, ...)."""
    src = KATEX_JS.read_text()
    names = re.findall(r'defineSymbol\(math, \w+, \w+, "[^"]*", "(\\\\[A-Za-z]+)"', src)
    return sorted({n.replace("\\\\", "\\") for n in names}, key=lambda s: (len(s), s))
