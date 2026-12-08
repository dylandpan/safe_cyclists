"""Train the gradient-boosted distance regressor on KITTI and compare it with pinhole.

Usage:  python scripts/train_distance.py --csv data/kitti_distance.csv
Outputs:
    models/distance_gbr.joblib
    outputs/distance_eval.csv   absolute relative error by range bin (0-20, 20-50, 50+ m)
    outputs/distance_eval.png   error-by-range plot
"""
from __future__ import annotations

import argparse
import sys
from pathlib import Path

import numpy as np
import pandas as pd

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))
from cyclevision.config import CLASS_HEIGHT_M, MODELS_DIR, ROOT  # noqa: E402
from cyclevision.distance import KITTI_CAM_HEIGHT_M, make_features  # noqa: E402

BINS = [(0, 20), (20, 50), (50, 1000)]


def features(df: pd.DataFrame) -> np.ndarray:
    """Regressor features for a KITTI dataframe (same function as at inference, KITTI camera height)."""
    out = []
    for (f, cx, cy), g in df.groupby(["f", "cx", "cy"], sort=False):
        X = make_features(g[["x1", "y1", "x2", "y2"]].values, list(g["cls"]), f, cx, cy, KITTI_CAM_HEIGHT_M)
        out.append(pd.DataFrame(X, index=g.index))
    return pd.concat(out).loc[df.index].values


def pinhole(df: pd.DataFrame) -> np.ndarray:
    """Pinhole distance for every row of a KITTI dataframe."""
    H = df["cls"].map(CLASS_HEIGHT_M).values
    return df["f"].values * H / (df["y2"] - df["y1"]).values


def table(df, preds: dict) -> pd.DataFrame:
    """Mean absolute relative error per distance bin (0-20, 20-50, 50+ m and all) for each method."""
    rows = []
    for name, p in preds.items():
        are = np.abs(p - df["dist"].values) / df["dist"].values
        r = {"method": name, "all": are.mean(), "n": len(df)}
        within50 = df["dist"].values < 50
        r["<50m"] = are[within50].mean()
        for lo, hi in BINS:
            m = (df["dist"].values >= lo) & (df["dist"].values < hi)
            r[f"{lo}-{hi if hi < 1000 else '+'}m"] = are[m].mean() if m.any() else np.nan
        rows.append(r)
    return pd.DataFrame(rows)


def main():
    """Train the full and size-only regressors, compare them with pinhole on the test split, and save models + table."""
    ap = argparse.ArgumentParser()
    ap.add_argument("--csv", default="data/kitti_distance.csv")
    a = ap.parse_args()
    from sklearn.ensemble import GradientBoostingRegressor
    import joblib

    df = pd.read_csv(a.csv)
    tr, va, te = (df[df.split == s] for s in ("train", "val", "test"))
    Xtr, Xva, Xte = features(tr), features(va), features(te)

    best, best_err = None, 1e9
    for depth in (3, 4, 5):
        for n in (300, 600):
            m = GradientBoostingRegressor(n_estimators=n, max_depth=depth, learning_rate=0.05,
                                          subsample=0.8, random_state=0)
            m.fit(Xtr, np.log(tr["dist"].values))
            err = np.mean(np.abs(np.exp(m.predict(Xva)) - va["dist"].values) / va["dist"].values)
            print(f"depth={depth} n={n}: val abs-rel-err {err:.3f}")
            if err < best_err:
                best, best_err = m, err
    # size-only variant (no ground-contact feature): more robust to camera height errors
    m_size = GradientBoostingRegressor(n_estimators=best.n_estimators, max_depth=best.max_depth,
                                       learning_rate=0.05, subsample=0.8, random_state=0)
    keep = [0, 1, 2, 4, 5, 6]
    m_size.fit(Xtr[:, keep], np.log(tr["dist"].values))

    preds = {"pinhole (baseline)": pinhole(te),
             "GBR size-only": np.exp(m_size.predict(Xte[:, keep])),
             "GBR full": np.exp(best.predict(Xte))}
    tab = table(te, preds)
    print("\nKITTI test absolute relative error:")
    print(tab.to_string(index=False, float_format=lambda x: f"{x:.3f}"))
    out = ROOT / "outputs"
    out.mkdir(exist_ok=True)
    tab.to_csv(out / "distance_eval.csv", index=False)
    DISTANCE_MODEL.parent.mkdir(exist_ok=True)
    joblib.dump(best, MODELS_DIR / "distance_gbr.joblib")
    joblib.dump(m_size, MODELS_DIR / "distance_gbr_size.joblib")  # default used by the pipeline
    print(f"saved {MODELS_DIR}/distance_gbr.joblib (full) and distance_gbr_size.joblib (size-only)")

    try:
        import matplotlib
        matplotlib.use("Agg")
        import matplotlib.pyplot as plt
        fig, ax = plt.subplots(1, 2, figsize=(11, 4))
        cols = [c for c in tab.columns if c.endswith("m") and "-" in c]
        x = np.arange(len(cols))
        for i, (_, r) in enumerate(tab.iterrows()):
            ax[0].bar(x + i * 0.27, [r[c] for c in cols], 0.27, label=r["method"])
        ax[0].set_xticks(x + 0.27, cols)
        ax[0].set_ylabel("mean abs. relative error")
        ax[0].axhline(0.15, ls="--", c="grey", lw=1)
        ax[0].legend()
        ax[0].set_title("KITTI test: error by range")
        ax[1].scatter(te["dist"], preds["pinhole (baseline)"], s=3, alpha=0.3, label="pinhole")
        ax[1].scatter(te["dist"], preds["GBR full"], s=3, alpha=0.3, label="GBR")
        ax[1].plot([0, 80], [0, 80], "k--", lw=1)
        ax[1].set_xlabel("true distance (m)")
        ax[1].set_ylabel("predicted (m)")
        ax[1].legend()
        fig.tight_layout()
        fig.savefig(out / "distance_eval.png", dpi=130)
        print(f"saved {out/'distance_eval.png'}")
    except ImportError:
        pass


if __name__ == "__main__":
    main()
