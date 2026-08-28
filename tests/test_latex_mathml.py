"""Tests for the LaTeX → MathML converter used to typeset the essay."""
import re

import pytest

from src.latex_mathml import to_mathml


def body(x):
    """The MathML with the wrapper stripped, for readable assertions."""
    m = to_mathml(x)
    return m[m.index("<mrow>") + 6:m.rindex("</mrow>")]


def test_wrapper_is_valid_mathml():
    m = to_mathml("x")
    assert m.startswith('<math xmlns="http://www.w3.org/1998/Math/MathML" display="block">')
    assert m.endswith("</math>")
    assert to_mathml("x", display=False).startswith('<math xmlns=')
    assert "display=" not in to_mathml("x", display=False)


def test_variables_numbers_and_operators_use_the_right_elements():
    assert body("x") == "<mi>x</mi>"
    assert body("12") == "<mn>12</mn>"
    assert body("3.5") == "<mn>3.5</mn>"
    assert body("x + y") == "<mi>x</mi><mo>+</mo><mi>y</mi>"


def test_subscript_and_superscript():
    assert body("x_i") == "<msub><mi>x</mi><mi>i</mi></msub>"
    assert body("x^2") == "<msup><mi>x</mi><mn>2</mn></msup>"
    assert body("x_i^2") == "<msubsup><mi>x</mi><mi>i</mi><mn>2</mn></msubsup>"


def test_braced_groups_bind_as_one_script():
    assert body("h_{13}") == "<msub><mi>h</mi><mn>13</mn></msub>"
    assert "<mn>1</mn><mn>3</mn>" not in body("h_{13}")


def test_fraction_and_root():
    assert body(r"\frac{a}{b}") == "<mfrac><mi>a</mi><mi>b</mi></mfrac>"
    assert body(r"\sqrt{d}") == "<msqrt><mi>d</mi></msqrt>"


def test_sum_takes_limits_under_and_over_not_beside():
    """A big operator must use munder/munderover, or the limits render as subscripts."""
    out = body(r"\sum_{t} a_t")
    assert "<munder>" in out and "<msub><mo" not in out
    assert "<munderover>" in body(r"\sum_{t=1}^{n} a_t")


def test_expectation_is_double_struck():
    assert 'mathvariant="double-struck"' in body(r"\mathbb{E}[x]")


def test_text_becomes_upright_mtext():
    out = body(r"M_{\text{neutral}}")
    assert "<mtext>neutral</mtext>" in out
    assert "<mi>n</mi><mi>e</mi>" not in out          # not letter-by-letter italics


def test_norm_delimiters():
    assert body(r"\| d \|").count("<mo>‖</mo>") == 2


def test_greek_and_relations():
    assert "<mi>δ</mi>" in body(r"\delta")
    assert "<mo>≈</mo>" in body(r"a \approx b")
    assert "<mo>←</mo>" in body(r"h \leftarrow g")
    assert "<mo>⊤</mo>" in body(r"U^\top")


def test_markup_special_characters_are_escaped():
    out = body("a < b")
    assert "&lt;" in out and "<mo><" not in out


def test_unsupported_command_raises_rather_than_guessing():
    """A formula that cannot be converted must fail the build, not render as nonsense."""
    with pytest.raises(ValueError, match="unsupported"):
        to_mathml(r"\underbrace{x}")
    with pytest.raises(ValueError):
        to_mathml(r"\begin{pmatrix} a \end{pmatrix}")


@pytest.mark.parametrize("eq", [
    r"M = \log P(\text{true}) - \log P(\text{false})",
    r"S_{\text{shift}} = M_{\text{neutral}} - M_{\text{belief}}",
    r"d_i = h_i^{\text{mention}} - h_i^{\text{neutral}}",
    r"R_i = \| U^\top d_i \| = \| d_i \| \cos \theta_i",
    r"h' = h^{m} - U U^\top (h^{m} - h^{n})",
    r"\text{head}_h = \sum_{t} a_t v_t",
    r"a = \text{softmax}\left( \frac{q^\top k}{\sqrt{d}} \right)",
    r"\delta_j = \mathbb{E}[w_j^{\text{SFT}}] - \mathbb{E}[w_j^{\text{Base}}]",
])
def test_every_equation_the_essay_uses_converts(eq):
    out = to_mathml(eq)
    assert out.count("<math") == 1 and out.count("</math>") == 1
    assert "\\" not in out                                   # no LaTeX leaked through


def test_tags_are_balanced():
    for eq in (r"\frac{\sum_{t} a_t}{\sqrt{d}}", r"\mathbb{E}[h_i^{m} - h_i^{n}]"):
        out = to_mathml(eq)
        tags = re.findall(r"<(/?)(\w+)", out)
        stack = []
        for close, name in tags:
            if name == "math" and close:
                continue
            if close:
                assert stack and stack.pop() == name, f"unbalanced in {eq}"
            elif not out[out.index("<" + name):].startswith(f"<{name}/>"):
                stack.append(name)
        assert not [s for s in stack if s not in ("math", "mspace")], f"unclosed in {eq}"


def test_spacing_commands_have_distinct_widths():
    """A single shared width makes side-by-side definitions run together."""
    import re
    out = to_mathml(r"a \, b \; c \quad d \qquad e")
    w = re.findall(r'<mspace width="([^"]+)"/>', out)
    assert w == ["0.17em", "0.28em", "1em", "2em"]


def test_qquad_actually_separates_two_definitions():
    out = to_mathml(r"E_{a} = M \qquad E_{b} = N")
    assert '<mspace width="2em"/>' in out


def test_negative_thin_space_emits_nothing():
    assert "<mspace" not in to_mathml(r"a \! b")
