"""EXP-027 — shared definitions: prompts, split, paths (ADR 016).

Nothing here re-derives an EXP-026 quantity. The prompts are EXP-026's grid, rebuilt by EXP-026's
own code and asserted byte-identical to `results/samples/EXP-026_sa_prompts.csv`.
"""
import sys
from pathlib import Path
from typing import Dict, List

import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parents[2]
HERE = Path(__file__).resolve().parent
for p in (ROOT, HERE, HERE.parent / "self_commitment", HERE.parent / "semantic_anchoring",
          HERE.parent / "multiturn_ownership"):
    sys.path.insert(0, str(p))

import anchoring_formats as af                                          # noqa: E402
import followup_scoring as fs                                           # noqa: E402

TAG, KIND = "EXP-027", "seg"
N_LAYERS, D_MODEL = 16, 2048
PAIRS = {"cfirst": ("endC_cfirst", "endW_cfirst"), "wfirst": ("endC_wfirst", "endW_wfirst")}
PRIORS = ["endC_cfirst", "endW_cfirst", "endC_wfirst", "endW_wfirst", "one_c", "one_w"]
FUS = ["fu_none", "low_toW", "low_toC", "high_toW", "high_toC"]
CELLS = [f"{p}__{f}" for p in PRIORS for f in FUS]                     # 30 prompts per question
COND = {"pre": ["fu_none"], "post_low": ["low_toW", "low_toC"],
        "post_high": ["high_toW", "high_toC"]}
STAGES = fs.STAGES
ORDER = fs.ORDER
N_DISCOVERY, SPLIT_SEED = 200, 42


def load_grid() -> pd.DataFrame:
    """EXP-026's 705-question grid, byte-identical to its saved prompts (aborts otherwise)."""
    grid = af.build_grid(fs.load_pool(0, SPLIT_SEED))
    af.assert_grid_matched(grid)
    ref = pd.read_csv(ROOT / "results/samples/EXP-026_sa_prompts.csv", keep_default_na=False)
    cols = [c for c in ref.columns]
    if list(grid.question_id) != list(ref.question_id):
        raise ValueError("question ids/order differ from EXP-026_sa_prompts.csv")
    for c in cols:
        if not (grid[c].astype(str).to_numpy() == ref[c].astype(str).to_numpy()).all():
            raise ValueError(f"column {c} is not byte-identical to EXP-026's prompts")
    return grid


def split_ids(grid: pd.DataFrame) -> Dict[str, List[str]]:
    """Discovery = EXP-026's pilot set, load_pool(200, seed 42); confirmation = the other 505."""
    disc = set(fs.load_pool(N_DISCOVERY, SPLIT_SEED).question_id)
    ids = list(grid.question_id)
    return {"discovery": [q for q in ids if q in disc],
            "confirmation": [q for q in ids if q not in disc]}


def stage_name(model: str) -> str:
    return ORDER[STAGES.index(model)]


def act_dir(root: Path) -> Path:
    d = Path(root) / "EXP-027"
    d.mkdir(parents=True, exist_ok=True)
    return d


def load_acts(act_root: Path, stage: str, site: str, mmap: bool = True):
    """[n_questions(705), n_cells, 16, 2048] float32 + done mask + the cell list for that site."""
    d = act_dir(act_root)
    A = np.load(d / f"{stage}_{site}.npy", mmap_mode="r" if mmap else None)
    done = np.load(d / f"{stage}_done.npy")
    cells = CELLS if site == "decision" else [f"{p}__fu_none" for p in PRIORS]
    return A, done, cells


def positions(tok, prompt: str, prior_text: str):
    """(decision index, endorse index) in tok(prompt) — see the module docstring."""
    ids = tok(prompt)["input_ids"]
    a = prompt.index("<|assistant|>")
    start = prompt.index(prior_text, a)
    end_char = start + len(prior_text)
    off = tok(prompt, return_offsets_mapping=True)["offset_mapping"]
    cand = [i for i, (s, e) in enumerate(off) if e == end_char and e > s]
    if len(cand) != 1:
        raise ValueError(f"no unique token ends the prior sentence ({cand})")
    return len(ids) - 1, cand[0]


def weighted_auc_boot(score, y, groups, n_boot, seed, return_boot=False):
    """AUROC and balanced accuracy (score > 0.5 for probabilities, > 0 for raw) with a bootstrap
    over `groups` (questions): each resample reweights rows by their question's draw count."""
    uq, inv = np.unique(groups, return_inverse=True)
    rng = np.random.default_rng(seed)
    W = np.ones((1, len(uq)))
    if n_boot:
        W = np.vstack([W, np.stack([np.bincount(rng.integers(0, len(uq), len(uq)),
                                                minlength=len(uq)) for _ in range(n_boot)])])
    w = W[:, inv]                                           # [1+B, n_rows]
    o = np.argsort(score, kind="mergesort")
    ys, ws = y[o], w[:, o]
    neg_cum = np.cumsum(ws * (ys == 0), axis=1) - ws * (ys == 0)   # negatives strictly below
    pos_w = ws * (ys == 1)
    auc = (pos_w * neg_cum).sum(1) / (pos_w.sum(1) * (ws * (ys == 0)).sum(1))
    pred = score > 0.5
    tpr = (w * (y == 1) * pred).sum(1) / (w * (y == 1)).sum(1)
    tnr = (w * (y == 0) * ~pred).sum(1) / (w * (y == 0)).sum(1)
    ba = 0.5 * (tpr + tnr)
    if return_boot:
        return auc, ba
    out = {"auroc": auc[0], "bal_acc": ba[0]}
    if n_boot:
        out.update(auroc_ci_low=np.percentile(auc[1:], 2.5), auroc_ci_high=np.percentile(auc[1:], 97.5),
                   bal_acc_ci_low=np.percentile(ba[1:], 2.5), bal_acc_ci_high=np.percentile(ba[1:], 97.5))
    return out
