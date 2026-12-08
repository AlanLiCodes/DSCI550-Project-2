#!/usr/bin/env python
"""Quick demo: load a saved model, score it on held-out mixtures, predict the test windows.

Needs a run made with ``--save-model`` (see README, "Demo"). No retraining, no mixture
building, no training archive: it only reads model.pkl, eval_model.pkl, holdout.npz
and the test CSV, so it finishes in seconds.

    python scripts/demo.py                                  # outputs/v6 + data/Test.csv
    python scripts/demo.py --model-dir outputs/v6 --test data/Test.csv --top 10
"""

from __future__ import annotations

import argparse
import sys
import time
from pathlib import Path

import numpy as np
import pandas as pd

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))

from vesselnoise import config  # noqa: E402
from vesselnoise.bundle import ModelBundle  # noqa: E402
from vesselnoise.data import load_test  # noqa: E402


def rule(title):
    print(f"\n=== {title} " + "=" * max(0, 66 - len(title)))


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--model-dir", default="outputs/v6", help="output folder of a run made with --save-model")
    ap.add_argument("--test", default="data/Test.csv", help="test windows to predict (same format as Test.csv)")
    ap.add_argument("--out", help="where to write the predictions (default: <model-dir>/demo_submission.csv)")
    ap.add_argument("--top", type=int, default=5, help="show the N windows with the highest predicted share")
    args = ap.parse_args()
    d = Path(args.model_dir)
    t_all = time.perf_counter()

    missing = [f for f in ("model.pkl", "eval_model.pkl", "holdout.npz") if not (d / f).exists()]
    if missing:
        sys.exit(f"{d} has no {', '.join(missing)}. Re-run scripts/run_pipeline.py with --save-model (README, 'Demo').")

    # ---- 1. score: train-split model on held-out days and vessels --------------
    rule("1. Score on held-out mixtures (days and vessels never seen in training)")
    t0 = time.perf_counter()
    ev = ModelBundle.load(d / "eval_model.pkl")  # trained on the train split only, so this score is fair
    h = np.load(d / "holdout.npz", allow_pickle=True)
    X, y, station = h["X"], h["y"], h["station"]
    meta = pd.DataFrame({"station": station, "day": pd.to_datetime(h["day"])})
    p = ev.predict(X, meta)
    rmse = float(np.sqrt(np.mean((p - y) ** 2)))
    const = float(np.sqrt(np.mean((y.mean() - y) ** 2)))  # baseline: always predict the mean share
    print(f"model: {ev.name} ({ev.info.get('trained_on')}), {len(y):,} held-out windows, {time.perf_counter() - t0:.1f}s")
    print(f"  score (1 - RMSE)   {1 - rmse:.4f}")
    print(f"  RMSE               {rmse:.4f}")
    print(f"  bias (pred - true) {np.mean(p - y):+.4f}")
    print(f"  constant baseline  {1 - const:.4f}   (always predict the mean share)")
    site = (pd.DataFrame({"site": station, "err2": (p - y) ** 2})
            .groupby("site")["err2"].agg(n="size", score=lambda e: 1 - np.sqrt(e.mean()))
            .sort_values("score"))
    print("\n  by site (hardest first):")
    print("  " + site.round(4).to_string().replace("\n", "\n  "))

    # ---- 2. predict the competition test windows -------------------------------
    rule("2. Predict the test windows")
    t0 = time.perf_counter()
    model = ModelBundle.load(d / "model.pkl")  # the submission model (all non-buffer days)
    X_test, meta_test, id_col = load_test(args.test)
    share = model.predict(X_test, meta_test)
    secs = time.perf_counter() - t0
    sub = pd.DataFrame({id_col: meta_test["window_id"].to_numpy(),
                        config.TARGET_SHARE: share, config.TARGET_SCORE: share})
    assert sub[id_col].is_unique and np.isfinite(share).all() and ((share >= 0) & (share <= 1)).all()
    out = Path(args.out) if args.out else d / "demo_submission.csv"
    sub.to_csv(out, index=False)
    print(f"model: {model.name} ({model.info.get('trained_on')}), {len(sub):,} windows from {args.test}, {secs:.1f}s")
    print(f"  missing cells      {np.isnan(X_test).mean():.1%}")
    print(f"  predicted share    mean {share.mean():.3f}, median {np.median(share):.3f}, "
          f"> 0.2 in {(share > 0.2).mean():.0%} of windows")
    print(f"  wrote              {out}")
    top = sub.nlargest(args.top, config.TARGET_SHARE)[[id_col, config.TARGET_SHARE]]
    print(f"\n  top {args.top} windows (most likely to contain an added vessel):")
    print("  " + top.round(3).to_string(index=False).replace("\n", "\n  "))

    saved = d / "submission.csv"
    if saved.exists():
        old = pd.read_csv(saved, dtype={id_col: str}).merge(sub, on=id_col, suffixes=("_saved", ""))
        if len(old) == len(sub):
            diff = np.abs(old[config.TARGET_SHARE + "_saved"] - old[config.TARGET_SHARE]).max()
            print(f"\n  check vs the pipeline's submission.csv: max difference {diff:.2e}")

    print(f"\n[done] {time.perf_counter() - t_all:.1f}s")


if __name__ == "__main__":
    main()
