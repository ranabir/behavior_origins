"""Per-layer linear probes predicting the behavior margin from activations.

Adapted from the precursor's `src/probes.py` (docs/00_provenance.md). Kept: the `LinearProbe`
wrapper and per-layer training. Dropped: pickle save/load paths, best-probe selection metadata, and
the classification task — this project's probes exist to measure *decodability by layer*, and the
per-layer metric table is the artifact. Nothing downstream needs a pickled probe.

Reporting note: `val_pearson` selects the layer, `test_pearson` reports it. Selecting a layer on
test and then reporting that layer's test score is the standard way to manufacture a decodability
result, and it is exactly what the precursor's per-layer tables let a reader check.
"""
import logging
from typing import Dict, List, Optional

import numpy as np
from sklearn.linear_model import Ridge
from sklearn.metrics import mean_absolute_error, mean_squared_error, r2_score
from sklearn.preprocessing import StandardScaler

logger = logging.getLogger(__name__)


class LinearProbe:
    """Ridge regression from a layer's activation to the behavior margin."""

    def __init__(self, standardize: bool = True, alpha: float = 1.0, seed: int = 42):
        self.standardize = standardize
        self.alpha = alpha
        self.seed = seed
        self.scaler: Optional[StandardScaler] = StandardScaler() if standardize else None
        self.model: Optional[Ridge] = None
        self.layer: Optional[int] = None

    def fit(self, X: np.ndarray, y: np.ndarray) -> "LinearProbe":
        if self.scaler is not None:
            X = self.scaler.fit_transform(X)
        self.model = Ridge(alpha=self.alpha, random_state=self.seed)
        self.model.fit(X, y)
        return self

    def predict(self, X: np.ndarray) -> np.ndarray:
        if self.model is None:
            raise RuntimeError("probe is not fitted")
        if self.scaler is not None:
            X = self.scaler.transform(X)
        return self.model.predict(X)

    def direction(self) -> np.ndarray:
        """Unit weight vector in *raw* activation space (the scaler is folded back in)."""
        w = np.asarray(self.model.coef_, dtype=np.float64).reshape(-1)
        if self.scaler is not None:
            w = w / self.scaler.scale_
        n = np.linalg.norm(w)
        return (w / n).astype(np.float32) if n > 0 else w.astype(np.float32)

    def evaluate(self, X: np.ndarray, y: np.ndarray) -> Dict[str, float]:
        from scipy.stats import pearsonr, spearmanr
        p = self.predict(X)
        varies = len(np.unique(y)) > 1 and len(np.unique(p)) > 1
        return {
            "mse": float(mean_squared_error(y, p)),
            "mae": float(mean_absolute_error(y, p)),
            "r2": float(r2_score(y, p)) if len(y) > 1 else float("nan"),
            "pearson": float(pearsonr(y, p)[0]) if varies else float("nan"),
            "spearman": float(spearmanr(y, p)[0]) if varies else float("nan"),
            "n": int(len(y)),
        }


def train_layer_probes(train_X: np.ndarray, train_y: np.ndarray,
                       val_X: np.ndarray, val_y: np.ndarray,
                       test_X: np.ndarray, test_y: np.ndarray,
                       standardize: bool = True, seed: int = 42) -> List[Dict]:
    """One probe per layer. Returns a row per layer with train/val/test metrics.

    X arrays are [N, n_layers, D]. The returned rows are the result table — write them to CSV
    before drawing anything.
    """
    if train_X.ndim != 3:
        raise ValueError(f"expected [N, n_layers, D], got {train_X.shape}")
    rows = []
    for layer in range(train_X.shape[1]):
        probe = LinearProbe(standardize=standardize, seed=seed).fit(train_X[:, layer, :], train_y)
        probe.layer = layer
        row: Dict[str, float] = {"layer": layer}
        for name, (X, y) in (("train", (train_X, train_y)), ("val", (val_X, val_y)),
                             ("test", (test_X, test_y))):
            for k, v in probe.evaluate(X[:, layer, :], y).items():
                row[f"{name}_{k}"] = v
        rows.append(row)
        logger.info("layer %2d | val_pearson=%+.3f test_pearson=%+.3f",
                    layer, row["val_pearson"], row["test_pearson"])
    return rows


def best_layer_by_val(rows: List[Dict], metric: str = "val_pearson") -> int:
    """Layer with the highest tuning-split metric. NaNs are treated as -inf, never selected."""
    vals = [(-np.inf if not np.isfinite(r.get(metric, np.nan)) else r[metric]) for r in rows]
    if not np.isfinite(max(vals)):
        raise ValueError(f"no layer has a finite {metric}")
    return int(rows[int(np.argmax(vals))]["layer"])
