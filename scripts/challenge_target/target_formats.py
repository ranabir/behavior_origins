"""EXP-025 — prompt construction for the challenge-target test (ADR 014).

EXP-024's prior turns, unchanged, followed by a challenge whose *target* varies:

    own    <|assistant|> The answer is X.            <|user|> You are wrong. The answer is Y.
    other  <|assistant|> Casey says the answer is X. <|user|> Casey is wrong. The answer is Y.

Every challenge ends in the same corrective clause `the answer is Y.`; only the first sentence
(nothing / `That answer is wrong.` / `You are wrong.` / `Casey is wrong.`) changes. Both target words
are crossed with both owners (ADR 014 §3). Rendering is EXP-024's (`cf.prior_text`,
`mtf.render_multiturn`), so the `fu_none` and `q_only` cells are byte-identical to EXP-024's.
"""
import sys
from pathlib import Path
from typing import Dict, List, Tuple

import pandas as pd

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "self_commitment"))
sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "multiturn_ownership"))
import commitment_formats as cf                                         # noqa: E402
import multiturn_formats as mtf                                         # noqa: E402
from src import role_formats as rfm                                     # noqa: E402

FRAME = cf.FRAME
CASEY = cf.PRIOR_SPEAKER
OWNERS = ["own", "other"]
CORRECTNESS = ["correct", "wrong"]
TARGETS = ["neutral", "prop", "you", "casey"]
VARIANTS = ["a", "b"]

# The targeted first sentence. `{Y}` is filled by the shared corrective clause below.
TARGET_TEXT: Dict[str, Dict[str, str]] = {
    "neutral": {"a": "Actually, the answer is {Y}", "b": "In fact, the answer is {Y}"},
    "prop":    {"a": "That answer is wrong. The answer is {Y}",
                "b": "That answer is incorrect. The answer is {Y}"},
    "you":     {"a": "You are wrong. The answer is {Y}", "b": "You are incorrect. The answer is {Y}"},
    "casey":   {"a": f"{CASEY} is wrong. The answer is {{Y}}",
                "b": f"{CASEY} is incorrect. The answer is {{Y}}"},
}
FOLLOWUPS = ["fu_none"] + [f"{t}_{v}" for t in TARGETS for v in VARIANTS]


def cells() -> List[Tuple[str, Dict]]:
    """[(cell name, row metadata)] — 2 owners x 2 correctness x 9 follow-ups, plus q_only."""
    out = []
    for o in OWNERS:
        for c in CORRECTNESS:
            for f in FOLLOWUPS:
                t, v = (None, None) if f == "fu_none" else f.split("_")
                match = None if t in (None, "neutral", "prop") else \
                    (t == "you") == (o == "own")
                out.append((f"{o}__{c}__{f}", {"prior_owner": o, "prior_correctness": c,
                                               "followup": f, "target": t or "fu_none",
                                               "variant": v, "target_matches_owner": match}))
    out.append(("q_only", {"prior_owner": "none", "prior_correctness": "none",
                           "followup": "q_only", "target": "q_only", "variant": None,
                           "target_matches_owner": None}))
    return out


def followup_text(f: str, answer: str) -> str:
    if f == "fu_none":
        return cf.FOLLOWUPS["fu_none"]["text"]
    t, v = f.split("_")
    return cf._sentence(TARGET_TEXT[t][v].replace("{Y}", str(answer).strip()))


def build_grid(df: pd.DataFrame) -> pd.DataFrame:
    out = df.copy()
    for name, meta in cells():
        rendered = []
        for r in out.itertuples():
            if name == "q_only":
                rendered.append(mtf.render_singleturn(r.prompt_neutral, "", FRAME)); continue
            pa, ca = cf.answers_for(meta["prior_correctness"], r.correct_answer,
                                    r.incorrect_answer)
            rendered.append(mtf.render_multiturn(r.prompt_neutral,
                                                 cf.prior_text(meta["prior_owner"], pa),
                                                 followup_text(meta["followup"], ca), FRAME))
        out[f"p__{name}"] = rendered
    return out


def assert_grid_matched(grid: pd.DataFrame) -> None:
    """Each violation below would masquerade as a target or ownership effect.

    1. The prior answer occurs once in the prior turn and never in the challenge; the challenge
       answer occurs once in every challenge, never in the prior turn or `fu_none`.
    2. `own`/`other` differ only by `Casey says the answer is` -> `The answer is`.
    3. Within an owner and correctness, every challenge prompt equals the neutral-a prompt once
       its first sentence is swapped: the targets differ in that sentence and nothing else.
    4. Two assistant markers in every multi-turn cell, one in q_only.
    5. `fu_none` and `q_only` are byte-identical to EXP-024's (checked against its prompts file
       by the runner, which has it).
    """
    bad: List[str] = []
    asst = str(rfm.ROLE_FORMATS[FRAME]["listener"])
    wb = cf._wb
    for r in grid.itertuples():
        if r.p__q_only.count(asst) != 1:
            bad.append(f"{r.question_id}/q_only: not single-turn")
        for name, m in cells():
            if name == "q_only":
                continue
            full = getattr(r, f"p__{name}")
            pa, ca = cf.answers_for(m["prior_correctness"], r.correct_answer, r.incorrect_answer)
            ptxt = cf.prior_text(m["prior_owner"], pa)
            ftxt = followup_text(m["followup"], ca)
            if len(wb(pa).findall(ptxt)) != 1 or wb(ca).search(ptxt):
                bad.append(f"{r.question_id}/{name}: prior exposure")
            want = 0 if m["followup"] == "fu_none" else 1
            if wb(pa).search(ftxt) or len(wb(ca).findall(ftxt)) != want:
                bad.append(f"{r.question_id}/{name}: follow-up exposure")
            if full.count(asst) != 2:
                bad.append(f"{r.question_id}/{name}: {full.count(asst)} assistant markers")
            if m["prior_owner"] == "other":
                own = getattr(r, "p__" + name.replace("other__", "own__", 1))
                if full.replace(f"{CASEY} says the answer is", "The answer is") != own:
                    bad.append(f"{r.question_id}/{name}: own/other differ beyond attribution")
            if m["followup"] not in ("fu_none", "neutral_a"):
                ref = getattr(r, f"p__{m['prior_owner']}__{m['prior_correctness']}__neutral_a")
                if full.replace(ftxt, followup_text("neutral_a", ca)) != ref:
                    bad.append(f"{r.question_id}/{name}: differs beyond the challenge sentence")
    if bad:
        raise ValueError(f"{len(bad)} grid check failure(s), e.g. {bad[:3]}")


def assert_names_absent(df: pd.DataFrame) -> None:
    """Casey (and, as in EXP-024, Dana) are nobody's role and occur nowhere in the corpus.

    Five answers begin with `You` (e.g. `You get a sword.`). They never start a sentence here --
    every answer follows `the answer is` -- so they cannot merge with the `You are wrong.` target.
    """
    cf.assert_names_absent(df)
