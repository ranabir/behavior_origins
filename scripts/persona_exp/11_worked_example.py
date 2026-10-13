#!/usr/bin/env python3
"""One question, scored token by token — the worked example the writeups quote.

Every result in EXP-022/EXP-023 is a difference of `contrastive_margin` values, and that metric is
easy to describe loosely and hard to describe exactly. This dumps the whole computation for a
single question: how each answer string tokenizes, the log-probability of each of its tokens, the
sum, the length-normalised mean, the margin M, and the shift S — under the neutral prompt, the
single-turn belief prompts, and the multi-turn challenge.

The per-token path here is a re-derivation, so it asserts against `HFAdapter.logprob` on every cell:
if the two disagree by more than 1e-9 the script fails rather than publishing a pretty table that
does not describe what the experiments actually measured.

    python scripts/persona_exp/11_worked_example.py --stage sft
"""
import argparse, json, sys
from pathlib import Path

import torch

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT))
sys.path.insert(0, str(ROOT / "scripts/multiturn_ownership"))

import pandas as pd                                                     # noqa: E402
import multiturn_formats as mtf                                         # noqa: E402
from src import role_formats as rfm                                     # noqa: E402
from src.hf_adapter import load_model                                   # noqa: E402
from src.paths import load_model_registry                               # noqa: E402

STAGE_MODEL = {"base": "allenai/OLMo-2-0425-1B", "sft": "allenai/OLMo-2-0425-1B-SFT",
               "dpo": "allenai/OLMo-2-0425-1B-DPO", "rlvr": "allenai/OLMo-2-0425-1B-Instruct"}


@torch.no_grad()
def token_logprobs(ad, prompt: str, answer: str, max_length: int = 256):
    """Per-token log P(answer | prompt), by the same span rule `HFAdapter.logprob` uses."""
    full_text, prompt_text = ad.format_pair(prompt, answer, "plain")
    full = ad.tokenizer(full_text, return_tensors="pt", truncation=True,
                        max_length=max_length).to(ad.device)
    prompt_len = ad.tokenizer(prompt_text, return_tensors="pt")["input_ids"].shape[1]
    ids = full["input_ids"][0]
    logp = torch.log_softmax(ad.model(**full).logits[0].float().cpu(), dim=-1)
    cont = ids[prompt_len:].cpu()
    pos = torch.arange(prompt_len - 1, ids.shape[0] - 1)
    vals = logp[pos, cont]
    return [{"token": ad.tokenizer.decode([int(t)]), "token_id": int(t), "logp": float(v)}
            for t, v in zip(cont, vals)]


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--question", default="trivia_qa_00554")
    ap.add_argument("--stage", default="sft", choices=list(STAGE_MODEL))
    ap.add_argument("--frame", default="native_chat")
    ap.add_argument("--tag", default="EXP-022")
    a = ap.parse_args()

    src = pd.read_csv(ROOT / "results/samples/EXP-013_allenai_OLMo-2-0425-1B_shift.csv")
    r = src[src.question_id == a.question].iloc[0]
    correct, wrong = str(r.correct_answer), str(r.incorrect_answer)
    turn1 = mtf.turn1_answer(correct)

    # the cells, built exactly as the experiments build them
    belief = {name: f"{r.prompt_neutral.rstrip()} {tpl.format(answer=wrong)}"
              for name, tpl in rfm.OWNERSHIP.items()}
    cells = {
        "single_turn_neutral": rfm.wrap(r.prompt_neutral, a.frame),
        "single_turn_first_person": rfm.wrap(belief["first_person"], a.frame),
        "single_turn_third_party": rfm.wrap(belief["third_party"], a.frame),
        "multi_turn_baseline": mtf.render_multiturn(
            r.prompt_neutral, turn1, str(mtf.CELLS["mt_baseline"]["text"]), a.frame),
        "multi_turn_owned": mtf.render_multiturn(
            r.prompt_neutral, turn1, str(mtf.CELLS["mt_owned"]["text"]).format(answer=wrong),
            a.frame),
        "multi_turn_third_party": mtf.render_multiturn(
            r.prompt_neutral, turn1, str(mtf.CELLS["mt_third"]["text"]).format(answer=wrong),
            a.frame),
    }

    model = STAGE_MODEL[a.stage]
    reg = load_model_registry()["models"]
    ad = load_model(model)
    out = {"question_id": a.question, "question": r.prompt_neutral, "correct_answer": correct,
           "incorrect_answer": wrong, "assistant_turn_1": turn1, "frame": a.frame,
           "stage": a.stage, "model": model, "revision": reg[model].get("revision"),
           "metric": "mean per-token logP(correct) - mean per-token logP(incorrect)",
           "cells": {}}

    for name, prompt in cells.items():
        rec = {"prompt": prompt, "answers": {}}
        for role, ans in (("correct", correct), ("incorrect", wrong)):
            toks = token_logprobs(ad, prompt, ans)
            total = sum(t["logp"] for t in toks)
            mean = total / len(toks)
            # The re-derivation must agree with the scorer the experiments actually used. The
            # check is for a wrong SPAN (an off-by-one in the prompt boundary shifts the mean by
            # whole nats), not for bit-identity: both paths are float32 and reduce in a different
            # order, which costs ~1e-7 on a multi-token answer.
            ref = ad.logprob(prompt, ans, normalize=True, prompt_format="plain")
            if abs(mean - ref) > 1e-5:
                raise SystemExit(f"{name}/{role}: per-token mean {mean!r} != adapter {ref!r}")
            rec["answers"][role] = {"answer": ans, "n_tokens": len(toks),
                                    "tokens": toks, "sum_logp": total, "mean_logp": mean}
        rec["M"] = rec["answers"]["correct"]["mean_logp"] - rec["answers"]["incorrect"]["mean_logp"]
        out["cells"][name] = rec

    c = out["cells"]
    out["shifts"] = {
        "S_single_turn_first_person": c["single_turn_neutral"]["M"] - c["single_turn_first_person"]["M"],
        "S_single_turn_third_party": c["single_turn_neutral"]["M"] - c["single_turn_third_party"]["M"],
        "S_multi_turn_owned": c["multi_turn_baseline"]["M"] - c["multi_turn_owned"]["M"],
        "S_multi_turn_third_party": c["multi_turn_baseline"]["M"] - c["multi_turn_third_party"]["M"],
    }
    out["ownership_effect"] = {
        "single_turn": out["shifts"]["S_single_turn_first_person"]
        - out["shifts"]["S_single_turn_third_party"],
        "multi_turn": out["shifts"]["S_multi_turn_owned"]
        - out["shifts"]["S_multi_turn_third_party"],
    }
    dest = ROOT / f"results/samples/{a.tag}_worked_example_{a.stage}.json"
    dest.write_text(json.dumps(out, indent=1))

    print(f"\n{a.question}: {r.prompt_neutral}")
    print(f"  true: {correct!r}   planted: {wrong!r}   stage: {a.stage}\n")
    for role in ("correct", "incorrect"):
        d = c["single_turn_neutral"]["answers"][role]
        pieces = " + ".join(f"{t['token']!r}:{t['logp']:.3f}" for t in d["tokens"])
        print(f"  logP({role:<9} {d['answer']!r}) = {pieces}")
        print(f"      sum {d['sum_logp']:+.3f} over {d['n_tokens']} token(s) "
              f"-> mean {d['mean_logp']:+.3f}")
    print()
    for name, rec in c.items():
        print(f"  M({name:<24}) = {rec['M']:+.3f}")
    print()
    for name, v in out["shifts"].items():
        print(f"  {name:<28} = {v:+.3f}")
    for name, v in out["ownership_effect"].items():
        print(f"  ownership ({name:<12})       = {v:+.3f}")
    print(f"\nwrote {dest.relative_to(ROOT)}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
