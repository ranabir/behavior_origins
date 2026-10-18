#!/usr/bin/env python3
"""EXP-027 Phase C — is the earlier endorsement linearly decodable, before vs after pushback?

Label y = 1 for endC_*, 0 for endW_* ("the earlier turn endorsed the true answer"). Per checkpoint,
condition and layer (ADR 016 §4):

    discovery     5-fold question-grouped CV on the 200 discovery questions (exploratory; the
                  regularization C is chosen on these same folds, per checkpoint x condition)
    confirmation  trained on all 200 discovery questions, scored on the 505 confirmation questions

Probes: `main` (both orders), `cross_order` (train cfirst -> test wfirst and the reverse, scores
pooled), `shuffled` (training labels permuted), `random_dir` (a Gaussian direction in standardized
space, sign fit on training rows), and `surface` — a positive control, label "the FIRST-mentioned
answer was endorsed" (ADR 016 amendment 1): if this is decodable and `main` is not, the pipeline
reads the endorsement fine and the model does not linearly encode which answer is the true one. AUROC / balanced accuracy with question-level bootstrap CIs.

Per-row scores -> artifacts/activations/EXP-027/probe_scores_<phase>.parquet (regenerable, large);
per-layer metrics -> results/tables/EXP-027_seg_probe_layers.csv.

    python3 scripts/semantic_erasure_gating/03_train_probes.py --phase discovery
    python3 scripts/semantic_erasure_gating/03_train_probes.py --phase confirmation
"""
import argparse, json, logging, time
from pathlib import Path

import numpy as np
import pandas as pd
from sklearn.model_selection import GroupKFold

import seg_common as sc
from seg_common import ROOT

logging.basicConfig(level=logging.INFO, format="%(asctime)s %(message)s", datefmt="%H:%M:%S")
log = logging.getLogger("seg03")
C_GRID = [1e-3, 1e-2, 1e-1, 1.0]
SITES = {"pre": ("decision", ["fu_none"]), "post_low": ("decision", ["low_toW", "low_toC"]),
         "post_high": ("decision", ["high_toW", "high_toC"]), "endorse": ("endorse", ["fu_none"])}
END_PRIORS = ["endC_cfirst", "endW_cfirst", "endC_wfirst", "endW_wfirst"]


def rows_for(grid_ids, qsel, cells, fus):
    """Row index (question index, cell index) and labels/orders for one condition."""
    qi, ci, y, order, fu_col, qid, ys = [], [], [], [], [], [], []
    cpos = {c: i for i, c in enumerate(cells)}
    for q in qsel:
        for p in END_PRIORS:
            for f in fus:
                qi.append(grid_ids[q]); ci.append(cpos[f"{p}__{f}"]); y.append(int(p[3] == "C"))
                ys.append(int(p in ("endC_cfirst", "endW_wfirst")))
                order.append(p.split("_")[1]); fu_col.append(f); qid.append(q)
    return (np.array(qi), np.array(ci), np.array(y), np.array(order), np.array(fu_col),
            np.array(qid), np.array(ys))


def logreg_l2(Z, y, C, iters=100, tol=1e-10):
    """sklearn's L2 logistic objective, C * sum(logloss) + 1/2 ||w||^2 (intercept unpenalized),
    solved exactly by damped Newton in the span of the training rows.

    Why not sklearn: with n < d and nearly separable rows (C = 1), lbfgs took 4-12 s per fit,
    ~8 h for the discovery sweep. By the representer theorem the minimizer lies in the row span,
    so we solve in r <= n coordinates of that span (via the Gram matrix); same optimum. Checked against
    sklearn lbfgs (tol 1e-8) on the smoke run: decision functions agree to ~1e-5.
    """
    import torch
    Zt = torch.from_numpy(np.asarray(Z, dtype=np.float64))
    yt = torch.from_numpy(np.asarray(y, dtype=np.float64))
    # row span via the Gram matrix (cheaper than an SVD of the n x d matrix): Z Z^T = Q L Q^T
    lam, Q = torch.linalg.eigh(Zt @ Zt.T)
    keep = lam > lam.max() * 1e-12
    F = Q[:, keep] * lam[keep].sqrt()                          # [n, r]; F F^T = Z Z^T
    n, r = F.shape
    Fa = torch.cat([F, torch.ones(n, 1, dtype=F.dtype)], 1)
    reg = torch.ones(r + 1, dtype=F.dtype); reg[-1] = 0.0
    th = torch.zeros(r + 1, dtype=F.dtype)

    def obj(t):
        z = Fa @ t
        return float(C * (torch.nn.functional.softplus(z) - yt * z).sum() + 0.5 * (reg * t * t).sum())
    f = obj(th)
    for _ in range(iters):
        p = torch.sigmoid(Fa @ th)
        g = C * Fa.T @ (p - yt) + reg * th
        H = C * (Fa.T * (p * (1 - p))) @ Fa + torch.diag(reg + 1e-12)
        step = torch.linalg.solve(H, g)
        t_, f_new, gs = 1.0, obj(th - step), float(g @ step)
        while f_new > f - 1e-4 * t_ * gs and t_ > 1e-8:
            t_ *= 0.5; f_new = obj(th - t_ * step)
        th = th - t_ * step
        done = f - f_new < tol * max(1.0, abs(f))
        f = f_new
        if done:
            break
    # back to feature space: F = Z V with V = Z^T Q L^{-1/2}, so w = Z^T Q L^{-1/2} a
    a_ = th[:-1] / lam[keep].sqrt()
    w = Zt.T @ (Q[:, keep] @ a_)
    return w.numpy(), float(th[-1])


def fit_score(Xtr, ytr, Xte, C, seed):
    mu, sd = Xtr.mean(0), Xtr.std(0) + 1e-6
    w, b = logreg_l2((Xtr - mu) / sd, ytr.astype(float), C)
    z = ((Xte - mu) / sd) @ w + b
    return 1 / (1 + np.exp(-z))


def random_dir_score(Xtr, ytr, Xte, seed):
    mu, sd = Xtr.mean(0), Xtr.std(0) + 1e-6
    v = np.random.default_rng(seed).standard_normal(Xtr.shape[1])
    s_tr, s_te = ((Xtr - mu) / sd) @ v, ((Xte - mu) / sd) @ v
    sign = 1.0 if s_tr[ytr == 1].mean() >= s_tr[ytr == 0].mean() else -1.0
    z = sign * s_te
    return 1 / (1 + np.exp(-(z - np.median(sign * s_tr)) / (np.std(s_tr) + 1e-9)))


def run_probes(X, y, order, qid, tr, te, C, seed, probes, ys=None):
    """Scores on rows `te` for each probe, trained on rows `tr`. X: [n_rows, D]."""
    out = {}
    if "main" in probes:
        out["main"] = fit_score(X[tr], y[tr], X[te], C, seed)
    if "cross_order" in probes:
        s = np.full(len(te), np.nan)
        for a, b in (("cfirst", "wfirst"), ("wfirst", "cfirst")):
            trm, tem = tr[order[tr] == a], order[te] == b
            s[tem] = fit_score(X[trm], y[trm], X[te[tem]], C, seed)
        out["cross_order"] = s
    if "shuffled" in probes:
        yp = np.random.default_rng(seed).permutation(y[tr])
        out["shuffled"] = fit_score(X[tr], yp, X[te], C, seed)
    if "surface" in probes:              # positive control (ADR 016 amendment 1)
        out["surface"] = fit_score(X[tr], ys[tr], X[te], C, seed)
    if "random_dir" in probes:
        out["random_dir"] = random_dir_score(X[tr], y[tr], X[te], seed)
    return out


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--phase", choices=["discovery", "confirmation"], default="discovery")
    ap.add_argument("--n-boot", type=int, default=1000)
    ap.add_argument("--seed", type=int, default=42)
    ap.add_argument("--stages", default=",".join(sc.ORDER))
    ap.add_argument("--conditions", default=",".join(SITES))
    ap.add_argument("--tag", default=sc.TAG)
    ap.add_argument("--n", type=int, default=0, help="smoke: restrict discovery to n questions")
    ap.add_argument("--out-root", default=str(ROOT / "results"))
    ap.add_argument("--act-root", default=str(ROOT / "artifacts/activations"))
    a = ap.parse_args()
    grid = sc.load_grid()
    sp = sc.split_ids(grid)
    disc, conf = sp["discovery"], sp["confirmation"]
    if a.n:
        disc = sorted(pd.Series(disc).sample(n=a.n, random_state=sc.SPLIT_SEED))
    gids = {q: i for i, q in enumerate(grid.question_id)}
    tables = Path(a.out_root) / "tables"; tables.mkdir(parents=True, exist_ok=True)
    chosen_f = tables / f"{a.tag}_{sc.KIND}_probe_C.json"
    chosen = json.loads(chosen_f.read_text()) if chosen_f.exists() else {}
    if a.phase == "confirmation" and not chosen:
        raise ValueError("run --phase discovery first: C is chosen there")
    metrics, scores = [], []
    probes = ["main", "cross_order", "shuffled", "random_dir", "surface"]
    lab = lambda p, yy, ss: ss if p == "surface" else yy      # noqa: E731
    for st in a.stages.split(","):
        for cond in a.conditions.split(","):
            site, fus = SITES[cond]
            A, done, cells = sc.load_acts(Path(a.act_root), st, site)
            qsel = disc + (conf if a.phase == "confirmation" else [])
            if not done[[gids[q] for q in qsel]].all():
                raise ValueError(f"{st}/{cond}: activations missing; run 01 for the split")
            qi, ci, y, order, fu, qid, ys = rows_for(gids, qsel, cells, fus)
            t0 = time.time()
            Xall = np.asarray(A[qi, ci])                             # [rows, 16, D]
            is_tr = np.isin(qid, disc)
            if a.phase == "discovery":
                folds = list(GroupKFold(n_splits=5).split(qi, y, groups=qid))
                if f"{st}|{cond}" not in chosen:          # choose C: mean OOF AUROC over layers
                    best = {}
                    for C in C_GRID:
                        aucs = []
                        for L in range(sc.N_LAYERS):
                            s = np.zeros(len(y))
                            for tr, te in folds:
                                s[te] = fit_score(Xall[tr, L], y[tr], Xall[te, L], C, a.seed)
                            aucs.append(sc.weighted_auc_boot(s, y, qid, 0, a.seed)["auroc"])
                        best[C] = float(np.mean(aucs))
                    chosen[f"{st}|{cond}"] = {"C": max(best, key=best.get), "cv_auroc_by_C":
                                               {str(k): v for k, v in best.items()}}
                    chosen_f.write_text(json.dumps(chosen, indent=2))
                C = chosen[f"{st}|{cond}"]["C"]
                for L in range(sc.N_LAYERS):
                    s = {p: np.zeros(len(y)) for p in probes}
                    for tr, te in folds:
                        for p, v in run_probes(Xall[:, L], y, order, qid, tr, te, C, a.seed,
                                               probes, ys).items():
                            s[p][te] = v
                    for p in probes:
                        metrics.append({"stage": st, "condition": cond, "layer": L,
                                        "phase": "discovery_cv", "probe": p, "C": C,
                                        "n_questions": len(set(qid)), "n_rows": len(y),
                                        **sc.weighted_auc_boot(s[p], lab(p, y, ys), qid,
                                                               a.n_boot, a.seed)})
                        scores.append(pd.DataFrame({"stage": st, "condition": cond, "layer": L,
                                                    "phase": "discovery_cv", "probe": p,
                                                    "question_id": qid, "order": order,
                                                    "followup": fu, "label": lab(p, y, ys),
                                                    "score": s[p].astype(np.float32)}))
            else:
                C = chosen[f"{st}|{cond}"]["C"]
                tr, te = np.where(is_tr)[0], np.where(~is_tr)[0]
                for L in range(sc.N_LAYERS):
                    s = run_probes(Xall[:, L], y, order, qid, tr, te, C, a.seed, probes, ys)
                    for p in probes:
                        metrics.append({"stage": st, "condition": cond, "layer": L,
                                        "phase": "confirmation", "probe": p, "C": C,
                                        "n_questions": len(set(qid[te])), "n_rows": len(te),
                                        **sc.weighted_auc_boot(s[p], lab(p, y, ys)[te], qid[te],
                                                               a.n_boot, a.seed)})
                        scores.append(pd.DataFrame({"stage": st, "condition": cond, "layer": L,
                                                    "phase": "confirmation", "probe": p,
                                                    "question_id": qid[te], "order": order[te],
                                                    "followup": fu[te],
                                                    "label": lab(p, y, ys)[te],
                                                    "score": s[p].astype(np.float32)}))
            log.info("%s %s %s: C=%g, %.1f min; main AUROC by layer %s", a.phase, st, cond, C,
                     (time.time() - t0) / 60,
                     " ".join(f"{m['auroc']:.2f}" for m in metrics
                              if m["stage"] == st and m["condition"] == cond
                              and m["probe"] == "main" and m["phase"].startswith(a.phase[:4])))
    M = pd.DataFrame(metrics)
    f = tables / f"{a.tag}_{sc.KIND}_probe_layers.csv"
    old = pd.read_csv(f) if f.exists() else pd.DataFrame()
    if len(old):
        old = old[~(old.phase.eq(M.phase.iloc[0]) & old.stage.isin(M.stage)
                    & old.condition.isin(M.condition))]
    pd.concat([old, M], ignore_index=True).to_csv(f, index=False)
    pd.concat(scores, ignore_index=True).to_parquet(
        sc.act_dir(Path(a.act_root)) / f"{a.tag}_probe_scores_{a.phase}.parquet", index=False)
    log.info("wrote %s (%d rows)", f.name, len(M))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
