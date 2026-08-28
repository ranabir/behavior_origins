"""A small LaTeX → MathML converter for the essay's equations.

MathML rather than KaTeX or MathJax: it is rendered natively by every current browser, needs no
script, no CDN and no webfonts, and so keeps `site/` self-contained and readable offline. The
template stays in LaTeX source, which is what a reader of the repository wants to see; the build
step emits the markup.

Deliberately partial. It covers exactly the constructs the essay uses — subscripts, superscripts,
fractions, sums with limits, square roots, norms, expectations, operator names and the Greek and
relational symbols in the equations — and raises on anything else rather than silently emitting
something wrong. An equation that cannot be converted is a build failure, not a garbled formula.
"""
import re
from typing import List, Tuple

GREEK = {"alpha": "α", "beta": "β", "delta": "δ", "Delta": "Δ", "theta": "θ", "sigma": "σ",
         "Sigma": "Σ", "mu": "μ", "lambda": "λ", "epsilon": "ε", "phi": "φ", "pi": "π"}
REL = {"approx": "≈", "neq": "≠", "leq": "≤", "geq": "≥", "gg": "≫", "ll": "≪",
       "leftarrow": "←", "rightarrow": "→", "to": "→", "mapsto": "↦", "in": "∈",
       "times": "×", "cdot": "⋅", "pm": "±", "propto": "∝", "equiv": "≡",
       "top": "⊤", "langle": "⟨", "rangle": "⟩", "dots": "…", "ldots": "…",
       "notin": "∉", "subset": "⊂", "circ": "∘", "bullet": "•", "star": "⋆",
       "cup": "∪", "cap": "∩", "forall": "∀", "exists": "∃"}
# note: "sum" is deliberately NOT here -- it is a big operator taking under/over
# limits, and treating it as an operator name renders its index as a subscript.
OPS = {"log", "exp", "softmax", "mean", "max", "min", "cos", "sin", "argmax"}
# real widths: a single shared width makes side-by-side definitions run together
# ("E_wrong = M_N - M_W E_correct = ..."). Thin, medium, one em, two em.
SPACING = {",": "0.17em", ";": "0.28em", ":": "0.22em",
           "quad": "1em", "qquad": "2em", "!": None}


def _tok(s: str) -> List[str]:
    out, i = [], 0
    while i < len(s):
        c = s[i]
        if c == "\\":
            m = re.match(r"\\([A-Za-z]+|.)", s[i:])
            out.append(m.group(0)); i += m.end()
        elif c in "{}^_&":
            out.append(c); i += 1
        elif c.isspace():
            i += 1
        elif c.isdigit():
            m = re.match(r"\d+(\.\d+)?", s[i:]); out.append(m.group(0)); i += m.end()
        else:
            out.append(c); i += 1
    return out


def _esc(t: str) -> str:
    return t.replace("&", "&amp;").replace("<", "&lt;").replace(">", "&gt;")


def _group(toks: List[str], i: int) -> Tuple[str, int]:
    """One argument: either a braced group or a single token."""
    if i < len(toks) and toks[i] == "{":
        depth, j = 1, i + 1
        while j < len(toks) and depth:
            depth += (toks[j] == "{") - (toks[j] == "}")
            j += 1
        return _seq(toks[i + 1:j - 1]), j
    node, j = _atom(toks, i)
    return node, j


def _atom(toks: List[str], i: int) -> Tuple[str, int]:
    t = toks[i]
    if t.startswith("\\"):
        name = t[1:]
        if name in GREEK:
            return f"<mi>{GREEK[name]}</mi>", i + 1
        if name in REL:
            return f"<mo>{_esc(REL[name])}</mo>", i + 1
        if name in SPACING:
            w = SPACING[name]
            return (f'<mspace width="{w}"/>' if w else ""), i + 1
        if name in OPS:
            return f"<mo lspace='0' rspace='0.15em'>{name}</mo>", i + 1
        if name == "frac":
            n, i = _group(toks, i + 1); d, i = _group(toks, i)
            return f"<mfrac>{n}{d}</mfrac>", i
        if name == "sqrt":
            a, i = _group(toks, i + 1)
            return f"<msqrt>{a}</msqrt>", i
        if name in ("mathbb", "mathrm", "mathbf", "text", "operatorname"):
            a, i = _group(toks, i + 1)
            body = re.sub(r"<[^>]+>", "", a)
            style = ' mathvariant="double-struck"' if name == "mathbb" else ""
            tag = "mtext" if name in ("text",) else "mi"
            return f"<{tag}{style}>{_esc(body)}</{tag}>", i
        if name in ("left", "right", "big", "Big", "bigl", "bigr"):
            nxt = toks[i + 1] if i + 1 < len(toks) else ""
            if nxt in ("\\|", "\\lVert", "\\rVert"):
                return "<mo>‖</mo>", i + 2
            if nxt in ("(", ")", "[", "]", "|", "."):
                return ("" if nxt == "." else f"<mo>{_esc(nxt)}</mo>"), i + 2
            return "", i + 1
        if name == "sum":
            return "<mo movablelimits=\"false\">&#8721;</mo>", i + 1
        if name in ("|", "lVert", "rVert", "Vert"):
            return "<mo>‖</mo>", i + 1
        if name == "mid":
            return "<mo>∣</mo>", i + 1
        if name == "hat":
            a, i = _group(toks, i + 1)
            return f"<mover>{a}<mo>^</mo></mover>", i
        raise ValueError(f"unsupported LaTeX command: {t}")
    if t == "\\sum":
        return "<mo movablelimits=\"false\">&#8721;</mo>", i + 1
    if t == "^" or t == "_":
        raise ValueError("script with no base")
    if re.fullmatch(r"\d+(\.\d+)?", t):
        return f"<mn>{t}</mn>", i + 1
    if re.fullmatch(r"[A-Za-z]", t):
        return f"<mi>{t}</mi>", i + 1
    return f"<mo>{_esc(t)}</mo>", i + 1


def _seq(toks: List[str]) -> str:
    out, i = [], 0
    while i < len(toks):
        node, i = _atom(toks, i)
        # attach any scripts that follow
        sub = sup = None
        while i < len(toks) and toks[i] in ("_", "^"):
            kind = toks[i]
            arg, i = _group(toks, i + 1)
            if kind == "_":
                sub = arg
            else:
                sup = arg
        big = "&#8721;" in node                       # a sum takes limits under and over
        if sub is not None and sup is not None:
            node = f"<{'munderover' if big else 'msubsup'}>{node}{sub}{sup}</{'munderover' if big else 'msubsup'}>"
        elif sub is not None:
            node = f"<{'munder' if big else 'msub'}>{node}{sub}</{'munder' if big else 'msub'}>"
        elif sup is not None:
            node = f"<{'mover' if big else 'msup'}>{node}{sup}</{'mover' if big else 'msup'}>"
        out.append(node)
    return "".join(out)


def to_mathml(latex: str, display: bool = True) -> str:
    """Convert one LaTeX expression. Raises on anything the subset does not cover."""
    body = _seq(_tok(latex))
    d = ' display="block"' if display else ""
    return f'<math xmlns="http://www.w3.org/1998/Math/MathML"{d}><mrow>{body}</mrow></math>'
