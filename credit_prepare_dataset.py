"""
data/prepare_dataset.py
-----------------------
Two modes:
  1. REAL      : Downloads the Home Credit Default Risk dataset from Kaggle.
                 307,511 loan applications with 122 features.
  2. SYNTHETIC : Generates a realistic synthetic credit dataset that mirrors
                 Home Credit structure. Use this to test the full pipeline.

Usage
-----
  # Synthetic (instant, no login needed)
  python data/prepare_dataset.py --mode synthetic --n_samples 10000 --out_dir data/processed

  # Real Home Credit (requires Kaggle API key)
  python data/prepare_dataset.py --mode real --kaggle_dir /path/to/kaggle/download --out_dir data/processed
"""

import argparse
import json
from pathlib import Path

import numpy as np
import pandas as pd
from sklearn.model_selection import train_test_split


# ─────────────────────────────────────────────────────────────────────────────
# Synthetic data generator
# ─────────────────────────────────────────────────────────────────────────────

def generate_synthetic_dataset(n_samples: int = 10000, seed: int = 42) -> pd.DataFrame:
    """
    Generate a synthetic credit application dataset with realistic distributions.

    Key features mirror Home Credit's structure:
    - EXT_SOURCE_1/2/3 : external credit scores (most predictive features)
    - DAYS_EMPLOYED     : days of employment (negative = currently employed)
    - AMT_CREDIT        : loan amount
    - AMT_INCOME_TOTAL  : annual income
    - CODE_GENDER       : gender (for fairness evaluation)
    - TARGET            : 1 = default, 0 = repaid (imbalanced: ~8% positive)
    """
    rng = np.random.default_rng(seed)
    n   = n_samples

    # ── External credit scores (most predictive) ─────────────────────────
    ext1 = rng.beta(2, 5, n).astype(np.float32)
    ext2 = rng.beta(2, 4, n).astype(np.float32)
    ext3 = rng.beta(3, 5, n).astype(np.float32)

    # ── Demographics ──────────────────────────────────────────────────────
    gender       = rng.choice(["M", "F"], n, p=[0.34, 0.66])
    age_days     = -rng.integers(7300, 25550, n)        # negative = older
    children     = rng.choice([0,1,2,3], n, p=[0.50,0.25,0.18,0.07])

    # ── Financial features ────────────────────────────────────────────────
    income       = rng.lognormal(11.0, 0.5, n).astype(np.float32)
    credit_amt   = income * rng.uniform(0.3, 4.0, n).astype(np.float32)
    annuity      = credit_amt / rng.integers(12, 60, n)
    goods_price  = credit_amt * rng.uniform(0.8, 1.05, n)

    # ── Employment ────────────────────────────────────────────────────────
    employed_mask   = rng.random(n) > 0.05
    days_employed   = np.where(
        employed_mask,
        -rng.integers(30, 10000, n),
        365243   # sentinel for unemployed
    ).astype(np.float32)

    # ── Credit history ────────────────────────────────────────────────────
    days_registration  = -rng.integers(0, 15000, n).astype(np.float32)
    days_id_publish    = -rng.integers(0, 10000, n).astype(np.float32)
    own_car_age        = np.where(rng.random(n) > 0.6, rng.integers(0,30,n), np.nan).astype(np.float32)
    obs_30_cnt         = rng.integers(0, 30, n).astype(np.float32)
    def_30_cnt         = rng.integers(0, 5, n).astype(np.float32)
    def_60_cnt         = (def_30_cnt * rng.uniform(0, 0.5, n)).astype(np.float32)

    # ── Loan application ──────────────────────────────────────────────────
    hour_appr  = rng.integers(7, 22, n)
    loan_type  = rng.choice(["Cash loans", "Revolving loans"], n, p=[0.90, 0.10])
    education  = rng.choice(
        ["Secondary / secondary special", "Higher education",
         "Incomplete higher", "Lower secondary", "Academic degree"],
        n, p=[0.71, 0.18, 0.08, 0.02, 0.01]
    )
    family_status = rng.choice(
        ["Married", "Single / not married", "Civil marriage",
         "Separated", "Widow"],
        n, p=[0.64, 0.15, 0.09, 0.08, 0.04]
    )

    # ── Target (default) ─────────────────────────────────────────────────
    # Logistic model: defaults correlated with low credit scores, low income,
    # high credit-to-income ratio, unemployment
    log_odds = (
        -2.5
        - 3.0 * ext2
        - 2.5 * ext3
        - 1.5 * ext1
        + 1.2 * (credit_amt / (income + 1e-8))
        + 0.8 * (days_employed == 365243).astype(float)
        + 0.4 * (def_30_cnt > 0).astype(float)
        + rng.normal(0, 0.5, n)
    )
    prob    = 1 / (1 + np.exp(-log_odds))
    target  = (rng.random(n) < prob).astype(np.int8)

    df = pd.DataFrame({
        "SK_ID_CURR":          np.arange(100001, 100001 + n),
        "TARGET":              target,
        "CODE_GENDER":         gender,
        "FLAG_OWN_CAR":        rng.choice(["Y","N"], n, p=[0.34,0.66]),
        "FLAG_OWN_REALTY":     rng.choice(["Y","N"], n, p=[0.69,0.31]),
        "CNT_CHILDREN":        children,
        "AMT_INCOME_TOTAL":    income,
        "AMT_CREDIT":          credit_amt,
        "AMT_ANNUITY":         annuity,
        "AMT_GOODS_PRICE":     goods_price,
        "NAME_CONTRACT_TYPE":  loan_type,
        "NAME_EDUCATION_TYPE": education,
        "NAME_FAMILY_STATUS":  family_status,
        "DAYS_BIRTH":          age_days,
        "DAYS_EMPLOYED":       days_employed,
        "DAYS_REGISTRATION":   days_registration,
        "DAYS_ID_PUBLISH":     days_id_publish,
        "OWN_CAR_AGE":         own_car_age,
        "HOUR_APPR_PROCESS_START": hour_appr,
        "OBS_30_CNT_SOCIAL_CIRCLE":  obs_30_cnt,
        "DEF_30_CNT_SOCIAL_CIRCLE":  def_30_cnt,
        "DEF_60_CNT_SOCIAL_CIRCLE":  def_60_cnt,
        "EXT_SOURCE_1":        ext1,
        "EXT_SOURCE_2":        ext2,
        "EXT_SOURCE_3":        ext3,
    })

    default_rate = target.mean()
    print(f"[SYNTHETIC] {n:,} samples | default rate: {default_rate:.1%} "
          f"| gender split: M={( gender=='M').mean():.1%} F={(gender=='F').mean():.1%}")
    return df


def engineer_features(df: pd.DataFrame) -> pd.DataFrame:
    """Add derived features used in the XGBoost model."""
    df = df.copy()

    # Credit-to-income ratio
    df["CREDIT_INCOME_RATIO"]  = df["AMT_CREDIT"] / (df["AMT_INCOME_TOTAL"] + 1)
    df["ANNUITY_INCOME_RATIO"] = df["AMT_ANNUITY"] / (df["AMT_INCOME_TOTAL"] + 1)
    df["CREDIT_TERM"]          = df["AMT_ANNUITY"] / (df["AMT_CREDIT"] + 1)

    # Age in years
    df["AGE_YEARS"] = -df["DAYS_BIRTH"] / 365

    # Employment ratio  (0 if unemployed sentinel)
    df["EMPLOYED_YEARS"] = np.where(
        df["DAYS_EMPLOYED"] == 365243, 0,
        -df["DAYS_EMPLOYED"] / 365
    )
    df["EMPLOYED_TO_AGE"] = df["EMPLOYED_YEARS"] / (df["AGE_YEARS"] + 1)

    # EXT_SOURCE mean and min
    ext_cols = [c for c in ["EXT_SOURCE_1","EXT_SOURCE_2","EXT_SOURCE_3"]
                if c in df.columns]
    df["EXT_SOURCE_MEAN"] = df[ext_cols].mean(axis=1)
    df["EXT_SOURCE_MIN"]  = df[ext_cols].min(axis=1)
    df["EXT_SOURCE_PROD"] = df[ext_cols].prod(axis=1)

    # Encode categoricals
    for col in ["CODE_GENDER","FLAG_OWN_CAR","FLAG_OWN_REALTY",
                "NAME_CONTRACT_TYPE","NAME_EDUCATION_TYPE","NAME_FAMILY_STATUS"]:
        if col in df.columns:
            df[col] = df[col].astype("category").cat.codes

    return df


def save_processed(out_dir: Path, n_samples: int = 10000, seed: int = 42):
    raw_df = generate_synthetic_dataset(n_samples, seed)
    df     = engineer_features(raw_df)

    X = df.drop(columns=["SK_ID_CURR","TARGET"])
    y = df["TARGET"]
    gender = raw_df["CODE_GENDER"]   # keep for fairness evaluation

    X_tr, X_te, y_tr, y_te, g_tr, g_te = train_test_split(
        X, y, gender, test_size=0.20, random_state=seed, stratify=y)
    X_tr, X_va, y_tr, y_va, g_tr, g_va = train_test_split(
        X_tr, y_tr, g_tr, test_size=0.15, random_state=seed, stratify=y_tr)

    out_dir.mkdir(parents=True, exist_ok=True)
    X_tr.to_parquet(out_dir / "X_train.parquet");  y_tr.to_frame().to_parquet(out_dir / "y_train.parquet")
    X_va.to_parquet(out_dir / "X_val.parquet");    y_va.to_frame().to_parquet(out_dir / "y_val.parquet")
    X_te.to_parquet(out_dir / "X_test.parquet");   y_te.to_frame().to_parquet(out_dir / "y_test.parquet")
    g_te.to_frame().to_parquet(out_dir / "gender_test.parquet")

    meta = {
        "n_train": len(X_tr), "n_val": len(X_va), "n_test": len(X_te),
        "n_features": len(X.columns),
        "default_rate": float(y.mean()),
        "features": list(X.columns),
    }
    with open(out_dir / "metadata.json", "w") as f:
        json.dump(meta, f, indent=2)

    print(f"Saved → {out_dir}")
    print(f"  Train: {len(X_tr):,} | Val: {len(X_va):,} | Test: {len(X_te):,}")
    print(f"  Features: {len(X.columns)} | Default rate: {y.mean():.1%}")


def load_real_homecredit(kaggle_dir: Path, out_dir: Path):
    """Load real Home Credit CSV files and process them."""
    app = pd.read_csv(kaggle_dir / "application_train.csv")
    print(f"Loaded {len(app):,} real applications")
    df = engineer_features(app)
    X  = df.drop(columns=["SK_ID_CURR","TARGET"], errors="ignore")
    y  = df["TARGET"]
    gender = app["CODE_GENDER"]

    X_tr, X_te, y_tr, y_te, g_tr, g_te = train_test_split(
        X, y, gender, test_size=0.20, random_state=42, stratify=y)
    X_tr, X_va, y_tr, y_va, g_tr, g_va = train_test_split(
        X_tr, y_tr, g_tr, test_size=0.15, random_state=42, stratify=y_tr)

    out_dir.mkdir(parents=True, exist_ok=True)
    for name, data in [("X_train", X_tr), ("y_train", y_tr.to_frame()),
                       ("X_val",   X_va), ("y_val",   y_va.to_frame()),
                       ("X_test",  X_te), ("y_test",  y_te.to_frame())]:
        data.to_parquet(out_dir / f"{name}.parquet")
    g_te.to_frame().to_parquet(out_dir / "gender_test.parquet")
    print(f"Real data processed → {out_dir}")


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--mode",      choices=["synthetic","real"], default="synthetic")
    parser.add_argument("--out_dir",   default="data/processed")
    parser.add_argument("--n_samples", type=int, default=10000)
    parser.add_argument("--kaggle_dir",default=None)
    parser.add_argument("--seed",      type=int, default=42)
    args = parser.parse_args()

    out_dir = Path(args.out_dir)
    if args.mode == "synthetic":
        save_processed(out_dir, args.n_samples, args.seed)
    else:
        if not args.kaggle_dir:
            raise ValueError("--kaggle_dir required for real mode")
        load_real_homecredit(Path(args.kaggle_dir), out_dir)
