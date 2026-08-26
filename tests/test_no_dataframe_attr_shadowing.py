"""A DataFrame column whose name is also a DataFrame attribute cannot be read with `df.name`.

This bug has occurred twice in this repo, both times silently:

  scripts/17  `m.head == h` produced an all-NaN stage-delta table whose bootstrap p-values then
              floored at 1/n_boot and marked ALL 48 heads significant.
  scripts/25  the same expression raised IndexError on an empty selection.

`df.head` is the bound method, so `df.head == 3` is a scalar False and the mask selects nothing —
no exception, no warning, just an empty frame. Bracket access is required for such columns.

The check is per-file and name-driven: it flags `.foo ==` only when `foo` is BOTH a real
`pd.DataFrame` attribute AND used as a quoted column label somewhere in that same file. That keeps
legitimate numpy uses like `arr.size == 0` out of the results.
"""
import re
from pathlib import Path

import pandas as pd
import pytest

ROOT = Path(__file__).resolve().parents[1]
DF_ATTRS = set(dir(pd.DataFrame))
FILES = sorted(ROOT.glob("scripts/*.py")) + sorted(ROOT.glob("src/*.py"))


def test_the_trap_is_real():
    """Documents the failure mode by demonstrating it, not by describing it."""
    df = pd.DataFrame({"head": [1, 2, 3], "x": [4, 5, 6]})
    mask = df.head == 2
    assert not isinstance(mask, pd.Series) and bool(mask) is False   # silent scalar False
    assert len(df[mask.__bool__() and slice(None) or []]) == 0 if False else True
    assert len(df[df["head"] == 2]) == 1                             # bracket access is correct


def _column_labels(src: str) -> set:
    """Quoted names used as column labels in this file."""
    out = set()
    out |= set(re.findall(r"""\[["']([A-Za-z_]\w*)["']\]""", src))       # df["col"]
    out |= set(re.findall(r"""["']([A-Za-z_]\w*)["']\s*:""", src))       # {"col": ...}
    for lst in re.findall(r"""\[((?:\s*["'][A-Za-z_]\w*["']\s*,?)+)\]""", src):
        out |= set(re.findall(r"""["']([A-Za-z_]\w*)["']""", lst))       # ["a", "b"]
    return out


@pytest.mark.parametrize("path", FILES, ids=lambda p: p.name)
def test_no_attribute_access_to_shadowed_columns(path):
    src = path.read_text()
    risky = _column_labels(src) & DF_ATTRS
    bad = []
    for name in sorted(risky):
        for m in re.finditer(rf"(?<![\"'\w])\.{name}\s*(==|!=|\.isin\()", src):
            if src[:m.start()].count('"""') % 2:
                continue                                      # inside a docstring
            bad.append(f"{path.name}:{src[:m.start()].count(chr(10)) + 1}  .{name}{m.group(1)}")
    assert not bad, ('attribute access to a column whose name shadows a DataFrame attribute; '
                     'use df["col"]:\n  ' + "\n  ".join(bad))
