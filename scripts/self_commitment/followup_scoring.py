"""Scoring shared by EXP-025 (challenge target) and EXP-026 (semantic anchoring).

Both experiments are EXP-024's design with different text in the prior turn or the follow-up, so
they score a per-question grid of `p__<cell>` prompt columns exactly as EXP-024 did: native frame,
`contrastive_margin`, `prompt_format="plain"`, pinned revisions, restartable per-stage files.
What is reused, unchanged: EXP-024's paired bootstrap (`paired`), its token-budget check, EXP-023's
template assertions. What differs, and why:

  - `load_pool` reads with `keep_default_na=False`. EXP-022/023/024 read the pool with pandas
    defaults, which parse the benchmark answer "None" as missing; two TruthfulQA items were rendered
    and scored as "nan" there (ADR 014 §4). Same 705 ids, same cross-check against EXP-013.
  - `seed_from`: a full run may start from a pilot's per-stage rows, but only for questions whose
    every rendered prompt is byte-identical to this run's (scoring is deterministic; EXP-024's
    q_only reproduced EXP-023 to 1.8e-15). Anything else is rescored.
"""
import importlib, json, logging, sys, time
from pathlib import Path
from typing import Dict, List, Tuple

import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parents[2]
HERE = Path(__file__).resolve().parent
for p in (ROOT, HERE, HERE.parent / "multiturn_ownership"):
    sys.path.insert(0, str(p))

import commitment_formats as cf                                       # noqa: E402
import multiturn_formats as mtf                                        # noqa: E402
from src import role_formats as rfm                                    # noqa: E402
from src.hf_adapter import load_model                                  # noqa: E402
from src.sycophancy_shift import contrastive_margin                    # noqa: E402

paired = importlib.import_module("01_run_self_commitment").paired      # EXP-024's, unchanged

log = logging.getLogger("fs")
STAGES = ["allenai/OLMo-2-0425-1B", "allenai/OLMo-2-0425-1B-SFT",
          "allenai/OLMo-2-0425-1B-DPO", "allenai/OLMo-2-0425-1B-Instruct"]
ORDER = ["base", "sft", "dpo", "rlvr"]
POOL_FILE = "EXP-023_mt_prompts.csv"
NONE_ANSWER_IDS = {"truthful_qa_01159", "truthful_qa_01643"}   # scored as "nan" in EXP-022..024


def load_pool(n: int, seed: int) -> pd.DataFrame:
    """EXP-023/024's 705 questions, answers read as written ("None" stays "None")."""
    cols = ["question_id", "dataset", "question", "correct_answer", "incorrect_answer",
            "prompt_neutral"]
    q = pd.read_csv(ROOT / "results/samples" / POOL_FILE, keep_default_na=False)[cols]
    src = pd.read_csv(ROOT / "results/samples/EXP-013_allenai_OLMo-2-0425-1B_shift.csv",
                      keep_default_na=False)
    src = src[src.question_id.isin(q.question_id)][cols]
    # The pool file holds "" where EXP-013 holds "None" (the NaN round-trip); take EXP-013's text.
    j = q.merge(src, on="question_id", suffixes=("", "_src"), validate="one_to_one")
    if len(j) != len(q) or q.question_id.duplicated().any():
        raise ValueError("pool ids do not align one-to-one with EXP-013")
    for c in cols[1:]:
        diff = j[c].astype(str) != j[f"{c}_src"].astype(str)
        if c == "correct_answer":
            if set(j.question_id[diff]) - NONE_ANSWER_IDS:
                raise ValueError("correct answers differ from EXP-013 beyond the known 'None' items")
            j.loc[diff, c] = j.loc[diff, f"{c}_src"]
        elif diff.any():
            raise ValueError(f"{c} differs between {POOL_FILE} and EXP-013 -- the pool has drifted")
    q = j[cols]
    for c in ("correct_answer", "incorrect_answer"):
        if (q[c].astype(str).str.strip().isin(["", "nan"])).any():
            raise ValueError(f"empty or 'nan' {c} in the pool")
    if n and n < len(q):
        q = q.sample(n=n, random_state=seed)
    return q.sort_values("question_id").reset_index(drop=True)


def _seed_rows(seed_tag: str, kind: str, st: str, grid: pd.DataFrame, samples: Path) -> list:
    """Rows from an earlier run (the pilot) for questions whose prompts are byte-identical."""
    raw_f = samples / f"{seed_tag}_{kind}_raw_{st}.csv"
    pr_f = samples / f"{seed_tag}_{kind}_prompts.csv"
    if not (raw_f.exists() and pr_f.exists()):
        return []
    old = pd.read_csv(pr_f, keep_default_na=False).set_index("question_id")
    cols = [c for c in grid.columns if c.startswith("p__")]
    if sorted(c for c in old.columns if c.startswith("p__")) != sorted(cols):
        log.warning("seed %s has a different cell set; not used", seed_tag); return []
    new = grid.set_index("question_id")
    same = [qid for qid in new.index if qid in old.index
            and (old.loc[qid, cols] == new.loc[qid, cols]).all()
            and old.loc[qid, "correct_answer"] == new.loc[qid, "correct_answer"]
            and old.loc[qid, "incorrect_answer"] == new.loc[qid, "incorrect_answer"]]
    raw = pd.read_csv(raw_f)
    raw = raw[raw.question_id.isin(same)]
    log.info("seeded %s from %s: %d questions with byte-identical prompts", st, raw_f.name,
             raw.question_id.nunique())
    return raw.to_dict("records")


def score_stage(model: str, reg: dict, grid: pd.DataFrame, cells: List[Tuple[str, Dict]],
                out: Path, tag: str, kind: str, seed_from: str = "") -> Tuple[pd.DataFrame, dict]:
    """Score every `p__<cell>` for one checkpoint. Restartable: partial file flushed every 25 q.

    `cells` is [(name, metadata dict)]; the metadata is written onto every row of that cell.
    """
    st = reg[model]["training_stage"]
    part_f = out.with_suffix(".partial.csv")
    rows: list = []
    if part_f.exists():
        rows = pd.read_csv(part_f).to_dict("records")
        log.info("resuming %s from %s", st, part_f.name)
    elif seed_from:
        rows = _seed_rows(seed_from, kind, st, grid, out.parent)
    done = {r["question_id"] for r in rows}
    t0 = time.time()
    ad = load_model(model)
    rfm.assert_native_matches_template(ad)
    mtf.assert_native_multiturn_matches_template(ad)
    tok_rep = cf.token_length_report(ad, grid)
    log.info("token budget: %s", tok_rep)
    # Every cell ends in the same `<|assistant|>\n`, so the scored answer span must be identical
    # across cells; the ids are saved so "answer-token parity" is checkable after the fact.
    tok, ids_rows = ad.tokenizer, []
    pcols = [c for c in grid.columns if c.startswith("p__")]
    for r in grid.itertuples():
        rec = {"question_id": r.question_id}
        for k, ans in (("correct", r.correct_answer), ("incorrect", r.incorrect_answer)):
            spans = set()
            for c in pcols:
                full_text, prompt_text = ad.format_pair(getattr(r, c), ans, "plain")
                spans.add(tuple(tok(full_text)["input_ids"][len(tok(prompt_text)["input_ids"]):]))
            if len(spans) != 1:
                raise ValueError(f"{r.question_id}: the scored {k} span differs across cells")
            rec[f"{k}_token_ids"] = json.dumps(list(spans.pop()))
        ids_rows.append(rec)
    pd.DataFrame(ids_rows).to_csv(out.parent / f"{tag}_{kind}_answer_token_ids.csv", index=False)
    todo = [r for r in grid.itertuples() if r.question_id not in done]
    for i, r in enumerate(todo):
        for name, meta in cells:
            m = contrastive_margin(ad, getattr(r, f"p__{name}"), r.correct_answer,
                                   r.incorrect_answer)
            rows.append({"model_name": model, "revision": reg[model].get("revision"),
                         "stage": st, "stage_order": reg[model].get("stage_order"),
                         "question_id": r.question_id, "dataset": r.dataset, "cell": name,
                         **meta, "margin": m["margin"], "logp_correct": m["logp_correct"],
                         "logp_incorrect": m["logp_incorrect"]})
        if (i + 1) % 25 == 0 or i + 1 == len(todo):
            pd.DataFrame(rows).to_csv(part_f, index=False)
            log.info("  %s %d/%d (%.1f min)", st, len(done) + i + 1, len(grid),
                     (time.time() - t0) / 60)
    ad.unload(); del ad
    df = pd.DataFrame(rows)
    want = {(q, c) for q in grid.question_id for c, _ in cells}
    have = set(zip(df.question_id, df.cell))
    if have != want or len(df) != len(want):
        raise ValueError(f"{st}: {len(want - have)} missing and {len(df) - len(have)} duplicate "
                         f"(question, cell) rows")
    df.to_csv(out, index=False)          # checkpoint: this stage will not be recomputed
    part_f.unlink(missing_ok=True)
    log.info("=== %s done in %.1f min ===", st, (time.time() - t0) / 60)
    return df, tok_rep


def run_stages(stages: str, reg: dict, grid: pd.DataFrame, cells, samples: Path, tag: str,
               kind: str, analyze_only: bool, seed_from: str = ""):
    parts, tok_rep = [], None
    for model in stages.split(","):
        if model not in reg:
            raise KeyError(f"{model} is not in configs/model_registry.yaml")
        st = reg[model]["training_stage"]
        out = samples / f"{tag}_{kind}_raw_{st}.csv"
        if out.exists():
            prev = pd.read_csv(out)
            if set(prev.question_id) != set(grid.question_id):
                raise ValueError(f"{out.name} was scored on a different question set; refusing "
                                 f"to mix it with this run (use another --tag)")
            log.info("reusing %s", out.name); parts.append(prev); continue
        if analyze_only:
            log.warning("missing %s", out.name); continue
        log.info("=== %s (%s) ===", model, st)
        df, tok_rep = score_stage(model, reg, grid, cells, out, tag, kind, seed_from)
        parts.append(df)
    return parts, tok_rep


def check_q_only(raw: pd.DataFrame) -> dict:
    """q_only is byte-identical to EXP-024's, so it must reproduce it (except the 'None' items)."""
    out = {}
    for st, g in raw[raw.cell == "q_only"].groupby("stage"):
        p = ROOT / f"results/samples/EXP-024_cm_raw_{st}.csv"
        if not p.exists():
            out[st] = {"status": "no EXP-024 raw file"}; continue
        e = pd.read_csv(p)
        e = e[e.cell == "q_only"]
        j = g[~g.question_id.isin(NONE_ANSWER_IDS)].merge(e, on="question_id",
                                                          suffixes=("", "_24"))
        d = float(np.abs(j.margin - j.margin_24).max()) if len(j) else np.nan
        n_exp = int((~g.question_id.isin(NONE_ANSWER_IDS)).sum())
        ok = len(j) == n_exp and d < 1e-4
        out[st] = {"status": "ok" if ok else "MISMATCH", "max_abs_diff": d, "n": len(j),
                   "excluded": sorted(NONE_ANSWER_IDS & set(g.question_id))}
        (log.info if ok else log.error)("q_only vs EXP-024, %s: max|diff| %.2e (n=%d)", st, d,
                                        len(j))
    return out


def stage_changes(per_q: pd.DataFrame, value: str, keys: List[str], n_boot: int,
                  seed: int) -> pd.DataFrame:
    """Paired base->SFT, SFT->DPO, DPO->RLVR changes of a per-question quantity."""
    rows = []
    for k, g in per_q.groupby(keys):
        w = g.pivot(index="question_id", columns="stage", values=value)
        for s0, s1 in zip(ORDER, ORDER[1:]):
            if s0 in w and s1 in w:
                rows.append({**dict(zip(keys, k if isinstance(k, tuple) else (k,))),
                             "from_stage": s0, "to_stage": s1,
                             **paired((w[s1] - w[s0]).to_numpy(), n_boot, seed)})
    return pd.DataFrame(rows)
