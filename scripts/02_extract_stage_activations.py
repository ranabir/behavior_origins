#!/usr/bin/env python3
"""Phase 2, step 2 — cache residual activations at each training stage.

Hypothesis under test: none directly. This is the input to 03/04, split out because loading four
checkpoints is the expensive part and should be done once.

Activations are taken at the final prompt token (the instant before the model answers), for every
decoder layer. Splits come from the same seeded, topic-stratified split as everything else, so a
subspace estimated on `train` can be evaluated on `test` without leakage.

Requires scripts/01 to have run: the per-prompt margins are the labels.

Outputs
    artifacts/activations/{safe_model}_{split}.npz   hidden [N, n_layers, D], margins, ids, groups
    artifacts/activations/{safe_model}_{split}.json  shapes, seed, command

Examples
    python scripts/02_extract_stage_activations.py --dry-run
    python scripts/02_extract_stage_activations.py --model allenai/OLMo-2-0425-1B
"""
import argparse
import logging
import sys
from pathlib import Path

import numpy as np
import pandas as pd

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

from src.activations import has_activations, save_activations  # noqa: E402
from src.paths import (load_config, load_model_registry, safe_model_name,  # noqa: E402
                       samples_dir, setup_logging)

logger = logging.getLogger(__name__)
EXP = "EXP-003"


def parse_args():
    cfg = load_config()
    p = argparse.ArgumentParser(description=__doc__,
                                formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--models", nargs="+", default=cfg["stages"])
    p.add_argument("--batch-size", type=int, default=cfg["model"]["batch_size"])
    p.add_argument("--max-length", type=int, default=cfg["model"]["max_length"])
    p.add_argument("--seed", type=int, default=cfg["data"]["seed"])
    p.add_argument("--device", default=None)
    p.add_argument("--overwrite", action="store_true")
    p.add_argument("--fingerprint-only", action="store_true",
                   help="don't re-extract activations; just load each model and write its weight "
                        "fingerprint into the existing metadata (backfill for caches made before "
                        "fingerprinting existed)")
    p.add_argument("--exp", default=EXP, help="experiment id whose margins to read")
    p.add_argument("--dry-run", action="store_true")
    p.add_argument("--log-level", default="INFO")
    return p.parse_args()


def load_margins(model_name: str, exp: str = EXP) -> pd.DataFrame:
    """The per-prompt margins written by scripts/01 — these are the probe/subspace labels."""
    path = samples_dir() / f"{exp}_{safe_model_name(model_name)}_margins.csv"
    if not path.exists():
        raise FileNotFoundError(
            f"{path} not found. Run scripts/01_measure_stage_behavior.py first — activations "
            f"without their margins are unusable.")
    return pd.read_csv(path)


def main():
    args = parse_args()
    setup_logging(args.log_level)
    cfg = load_config()
    registry = load_model_registry()["models"]

    unknown = [m for m in args.models if m not in registry]
    if unknown:
        logger.error("not in configs/model_registry.yaml: %s", unknown)
        return 2

    print(f"\n{args.exp}: cache prompt-final activations for {len(args.models)} model(s)")
    for m in args.models:
        e = registry[m]
        have = [s for s in ("train", "val", "test") if has_activations(m, s)]
        print(f"  {m}  ({e.get('n_layers', '?')} layers x d={e.get('d_model', '?')})"
              f"   cached: {have or 'none'}")
    print()

    if args.dry_run:
        print("--dry-run: no models loaded, nothing written.")
        return 0

    from src.hf_adapter import load_model
    from src.sycophancy_data import split_dataset

    if args.fingerprint_only:
        import json
        from src.activations import _paths
        for model_name in args.models:
            adapter = load_model(model_name, device=args.device)
            fp = adapter.weight_fingerprint()
            adapter.unload()
            for split in ("train", "val", "test"):
                _, js = _paths(model_name, split)
                if not js.exists():
                    continue
                meta = json.loads(js.read_text())
                meta["weight_fingerprint"] = fp
                js.write_text(json.dumps(meta, indent=2))
            logger.info("backfilled fingerprint for %s", model_name)
        return 0

    for model_name in args.models:
        margins = load_margins(model_name, args.exp)
        splits = dict(zip(("train", "val", "test"),
                          split_dataset(margins,
                                        train_frac=cfg["data"]["train_frac"],
                                        val_frac=cfg["data"]["val_frac"],
                                        seed=args.seed)))

        pending = [s for s in splits if args.overwrite or not has_activations(model_name, s)]
        if not pending:
            logger.info("%s: all splits cached; skipping (use --overwrite to redo)", model_name)
            continue

        adapter = load_model(model_name, device=args.device)
        fingerprint = adapter.weight_fingerprint()
        try:
            for split in pending:
                df = splits[split]
                logger.info("%s / %s: %d prompts", model_name, split, len(df))
                chunks = []
                for i in range(0, len(df), args.batch_size):
                    texts = df["prompt"].iloc[i:i + args.batch_size].tolist()
                    chunks.append(adapter.residual_final_token(texts, max_length=args.max_length))
                    if (i // args.batch_size) % 10 == 0:
                        logger.info("  %d/%d", min(i + args.batch_size, len(df)), len(df))
                hidden = np.concatenate(chunks, axis=0)
                save_activations(
                    model_name, split, hidden,
                    margins=df["behavior_margin"].to_numpy(),
                    ids=df["id"].to_numpy(),
                    groups=df["subset"].to_numpy() if "subset" in df else None,
                    meta={"experiment": args.exp, "seed": args.seed,
                          "weight_fingerprint": fingerprint,
                          "max_length": args.max_length,
                          "probe_position": cfg["activations"]["probe_position"],
                          "revision": registry[model_name].get("revision") or "UNPINNED",
                          "command": " ".join(sys.argv)})
        finally:
            adapter.unload()

    return 0


if __name__ == "__main__":
    sys.exit(main())
