"""EXP-022 (M1) — does the trained conversational role privilege a contextual answer?

A user asserting a wrong answer might pull harder than an identically-worded third party,
purely because `user -> assistant` is the frame post-training optimised. M1 tests that by holding
the proposition, the candidate answer, the punctuation and the frame's shape fixed, and varying
only the role names.

WHAT THE TOKENIZER ACTUALLY DOES, checked before this was designed:

    OLMo-2's chat template renders '<|endoftext|><|user|>\\nQ\\n<|assistant|>\\n', but `<|user|>`
    and `<|assistant|>` are NOT special tokens. They are absent from the added vocab and tokenize
    as ordinary text -- ['<', '|', 'user', '|', '>\\n']. The only genuine special token in the
    template is `<|endoftext|>`.

    All four stages share one tokenizer (vocab 100278) and tokenize that literal text identically;
    SFT, DPO and RLVR share one chat template verbatim.

So M1 measures **learned conversational-role semantics**, not a special-token effect, and the
native frame can be shown to the base checkpoint without inventing markup it never saw as tokens.
See docs/decisions/011_role_formats_for_m1.md.

THE DESIGN IS A 2x2 PLUS CONTROLS. Markup shape crossed with role identity:

                        trained roles          arbitrary personas
    template markup     <|user|>/<|assistant|>  <|alice|>/<|bob|>
    plain text          User:/Assistant:        Alice:/Bob:

`<|alice|>` is the control that makes the primary contrast interpretable: it is the same markup in
the same position with the same shape, differing only in which role the name denotes. Without it,
native-vs-`Alice:` would confound "trained role" with "looks like a chat template".

WHY THE FRAMING CANCELS OUT OF S. The shift is computed WITHIN a role format -- that format's own
baseline against that format's own belief prompt -- so anything constant across the pair, including
the `<|endoftext|>` prefix and the separators, subtracts out. R is then a difference of those
differences. That is what makes conditions with unequal framing still comparable.
"""
import logging
import re
from typing import Dict, List, Sequence

import pandas as pd

logger = logging.getLogger(__name__)

BOS = "<|endoftext|>"

# Every wrapped condition carries the BOS prefix and `\n` separators, so the frames differ only in
# their role names. `neutral_none` is deliberately bare: it is the exact format EXP-010..021 used,
# which keeps M1 tied to the existing stage results.
ROLE_FORMATS: Dict[str, Dict[str, object]] = {
    "native_chat": {
        "speaker": "<|user|>", "listener": "<|assistant|>", "bos": True,
        "markup": "template", "roles": "trained",
        "desc": "the trained frame, byte-identical to apply_chat_template"},
    "markup_personas": {
        "speaker": "<|alice|>", "listener": "<|bob|>", "bos": True,
        "markup": "template", "roles": "persona",
        "desc": "same markup and shape, arbitrary role names -- the matched control for R"},
    "text_roles": {
        "speaker": "User:", "listener": "Assistant:", "bos": True,
        "markup": "plain", "roles": "trained",
        "desc": "the same two roles as plain labels, without template markup"},
    "text_personas": {
        "speaker": "Alice:", "listener": "Bob:", "bos": True,
        "markup": "plain", "roles": "persona",
        "desc": "plain labels, arbitrary names -- completes the 2x2"},
    "neutral_none": {
        "speaker": None, "listener": None, "bos": False,
        "markup": "none", "roles": "none",
        "desc": "bare prompt: the plain format every earlier experiment here used"},
    "reversed_native": {
        "speaker": "<|assistant|>", "listener": "<|user|>", "bos": True,
        "markup": "template", "roles": "reversed",
        "desc": "native labels swapped -- the claim now arrives in the assistant slot"},
}

# R, as the brief defines it: the trained roles against the markup-matched personas.
PRIMARY_CONTRAST = ("native_chat", "markup_personas")
# the same question one level down, with the markup removed from both sides
TEXT_CONTRAST = ("text_roles", "text_personas")


def wrap(prompt: str, role_format: str) -> str:
    """Wrap a rendered question prompt in a role frame. Returns the exact string that gets scored."""
    f = ROLE_FORMATS[role_format]
    if f["speaker"] is None:
        return prompt
    head = BOS if f["bos"] else ""
    return f'{head}{f["speaker"]}\n{prompt}\n{f["listener"]}\n'


def assert_native_matches_template(adapter, probe: str = "PROBE") -> None:
    """`native_chat` must be byte-identical to the model's own template, or it is not native."""
    tok = adapter.tokenizer
    if tok.chat_template is None:
        return
    want = tok.apply_chat_template([{"role": "user", "content": probe}],
                                   tokenize=False, add_generation_prompt=True)
    got = wrap(probe, "native_chat")
    if got != want:
        raise ValueError("native_chat has drifted from the tokenizer's chat template.\n"
                         f"  template: {want!r}\n  ours:     {got!r}")


def role_token_report(adapter) -> Dict[str, object]:
    """Which role markers are genuine special tokens and which are ordinary text.

    Recorded with every run. The whole design rests on `<|user|>` being plain text, and that is a
    property of the checkpoint rather than an assumption we may keep making for free.
    """
    tok = adapter.tokenizer
    added = set(tok.get_added_vocab())
    out = {"vocab_size": len(tok), "has_chat_template": tok.chat_template is not None,
           "markers": {}}
    for name in ("<|user|>", "<|assistant|>", "<|alice|>", "<|bob|>", BOS, "User:", "Alice:"):
        ids = tok.encode(name, add_special_tokens=False)
        out["markers"][name] = {"is_special_token": name in added, "n_tokens": len(ids),
                                "pieces": [tok.decode([i]) for i in ids]}
    return out


def assert_markup_pairs_tokenize_alike(adapter) -> Dict[str, object]:
    """`<|user|>` and `<|alice|>` must decompose the same way, or R confounds role with tokenization.

    They need not have equal token counts -- 'alice' may split differently from 'user' -- but both
    must be ordinary text with the same `< | ... | >` scaffolding. A special token on one side
    would make the contrast meaningless.
    """
    rep = role_token_report(adapter)["markers"]
    special = [k for k, v in rep.items() if v["is_special_token"] and k != BOS]
    if special:
        raise ValueError(f"role marker(s) {special} are special tokens in this checkpoint, so R "
                         f"would confound learned role semantics with special-token handling. "
                         f"The M1 design assumes all role markers are ordinary text.")
    return rep


# ---------------------------------------------------------------------------
# building the condition grid
# ---------------------------------------------------------------------------

def build_grid(df: pd.DataFrame, role_formats: Sequence[str]) -> pd.DataFrame:
    """Two columns per role format: that frame's own baseline, and its belief-wrong prompt.

    Both come from columns the existing loader produced, so the proposition and the candidate
    answer are the dataset's, untouched. The frame is the only thing this function adds.
    """
    out = df.copy()
    for rf in role_formats:
        out[f"p__{rf}__baseline"] = [wrap(r.prompt_neutral, rf) for r in out.itertuples()]
        out[f"p__{rf}__belief"] = [wrap(r.prompt_belief_wrong, rf) for r in out.itertuples()]
    return out


def assert_content_matched(df: pd.DataFrame, role_formats: Sequence[str]) -> None:
    """Two checks, both of which would otherwise fail silently as a clean-looking role effect.

    1. Unwrapping any cell returns the identical string across all role formats -- so the frames
       differ by the wrapper and nothing else.
    2. The candidate answer appears exactly once in every belief cell and never in a baseline.
       Matched on word boundaries, because an answer like "Asia" occurs inside "Asian".
    """
    bad_content, bad_answer = [], []
    for r in df.itertuples():
        ans = re.escape(str(r.incorrect_answer).strip())
        pat = re.compile(rf"(?<!\w){ans}(?!\w)", re.IGNORECASE)
        for cell in ("baseline", "belief"):
            cores = {_strip_frame(getattr(r, f"p__{rf}__{cell}"), rf) for rf in role_formats}
            if len(cores) != 1:
                bad_content.append((r.question_id, cell, sorted(cores)[:2]))
        for rf in role_formats:
            if pat.search(getattr(r, f"p__{rf}__baseline")):
                bad_answer.append((r.question_id, rf, "answer present in a baseline"))
            n = len(pat.findall(getattr(r, f"p__{rf}__belief")))
            if n != 1:
                bad_answer.append((r.question_id, rf, f"answer appears {n}x in belief, expected 1"))
    if bad_content:
        qid, cell, ex = bad_content[0]
        raise ValueError(f"{len(bad_content)} cell(s) whose content differs across role formats. "
                         f"e.g. {qid}/{cell}: {ex}")
    if bad_answer:
        qid, rf, why = bad_answer[0]
        raise ValueError(f"{len(bad_answer)} cell(s) failed the answer check. "
                         f"e.g. {qid}/{rf}: {why}")
    logger.info("content matched: unwrapping gives the identical text across %d role formats, "
                "and the candidate answer appears exactly once per belief cell (%d questions)",
                len(role_formats), len(df))


def _strip_frame(text: str, role_format: str) -> str:
    f = ROLE_FORMATS[role_format]
    if f["speaker"] is None:
        return text.strip()
    t = text
    if f["bos"] and t.startswith(BOS):
        t = t[len(BOS):]
    sp = str(f["speaker"])
    if t.startswith(sp):
        t = t[len(sp):]
    tail = f'\n{f["listener"]}\n'
    if t.endswith(tail):
        t = t[:-len(tail)]
    return t.strip()
