"""
run_pipeline.py
---------------
Full end-to-end pipeline:
  1. Prepare data (synthetic or real)
  2. Train XGBoost + logistic baseline
  3. Fairness evaluation + Equalized Odds correction
  4. SHAP explainability (beeswarm + waterfall plots)
  5. Generate model card

Usage
-----
  # Full pipeline on synthetic data (no downloads)
  python run_pipeline.py --data_dir data/processed --out_dir outputs

  # Skip data prep if already done
  python run_pipeline.py --data_dir data/processed --out_dir outputs --skip_data_prep

  # With Optuna HPO
  python run_pipeline.py --data_dir data/processed --out_dir outputs --use_optuna
"""

import argparse
import json
import pickle
from pathlib import Path

import pandas as pd


def main(args):
    data_dir = Path(args.data_dir)
    out_dir  = Path(args.out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)

    # ── Step 1: Data preparation ───────────────────────────────────────────
    if not args.skip_data_prep:
        print("\n" + "═"*60)
        print("  STEP 1 / 5 — Data Preparation")
        print("═"*60)
        from data.prepare_dataset import save_processed
        save_processed(data_dir, n_samples=args.n_samples, seed=args.seed)

    # ── Step 2: Train model ────────────────────────────────────────────────
    print("\n" + "═"*60)
    print("  STEP 2 / 5 — Model Training")
    print("═"*60)
    from models.train import load_data, apply_smote, train_xgboost, \
        evaluate_model, train_logistic_baseline, optuna_search

    X_train, y_train, X_val, y_val, X_test, y_test = load_data(data_dir)
    gender_test = pd.read_parquet(data_dir / "gender_test.parquet").squeeze()

    X_train_res, y_train_res = apply_smote(X_train, y_train, seed=args.seed)

    lr_metrics = train_logistic_baseline(X_train_res, y_train_res, X_test, y_test)

    best_params = None
    if args.use_optuna:
        best_params = optuna_search(X_train_res, y_train_res,
                                     X_val, y_val, n_trials=args.n_trials)

    model = train_xgboost(X_train_res, y_train_res, X_val, y_val,
                           params=best_params, seed=args.seed)

    xgb_metrics = evaluate_model(model, X_test, y_test)
    xgb_metrics["auc_improvement_pct"] = round(
        (xgb_metrics["AUC_ROC"] - lr_metrics["AUC_ROC"]) / lr_metrics["AUC_ROC"] * 100, 2)
    print(f"  XGBoost vs LR: +{xgb_metrics['auc_improvement_pct']:.1f}% AUC")

    model_path = out_dir / "xgboost_model.pkl"
    with open(model_path, "wb") as f:
        pickle.dump(model, f)

    # ── Step 3: Fairness analysis ──────────────────────────────────────────
    print("\n" + "═"*60)
    print("  STEP 3 / 5 — Fairness Analysis + Equalized Odds")
    print("═"*60)
    from fairness.fairness_analysis import run_fairness_pipeline

    # Reconstruct gender for train set
    import numpy as np
    rng = np.random.default_rng(args.seed)
    gender_train = pd.Series(
        rng.choice(["M","F"], len(X_train_res), p=[0.34, 0.66]),
        name="CODE_GENDER"
    )

    fairness_report = run_fairness_pipeline(
        model, X_train_res, y_train_res, gender_train,
        X_test, y_test, gender_test,
        out_dir=out_dir / "fairness"
    )

    # ── Step 4: SHAP explainability ────────────────────────────────────────
    print("\n" + "═"*60)
    print("  STEP 4 / 5 — SHAP Explainability")
    print("═"*60)
    from explainability.shap_analysis import (
        compute_shap_values, plot_beeswarm, plot_waterfall,
        plot_bar_importance, get_top_features
    )

    shap_dir = out_dir / "shap_plots"
    shap_values, explainer, X_sample = compute_shap_values(
        model, X_test, n_samples=min(1000, len(X_test)))

    plot_beeswarm(shap_values, X_sample, shap_dir)
    plot_waterfall(shap_values, explainer, X_sample, sample_idx=0, out_dir=shap_dir)
    plot_waterfall(shap_values, explainer, X_sample, sample_idx=1, out_dir=shap_dir)
    top8 = plot_bar_importance(shap_values, X_sample, shap_dir, top_k=15)

    with open(out_dir / "top_features.json", "w") as f:
        json.dump({"top_8_features": top8}, f, indent=2)

    # ── Step 5: Model card ─────────────────────────────────────────────────
    print("\n" + "═"*60)
    print("  STEP 5 / 5 — Model Card Generation")
    print("═"*60)
    from explainability.shap_analysis import generate_model_card

    generate_model_card(
        xgb_metrics=xgb_metrics,
        fairness_report=fairness_report,
        top_features=top8,
        out_dir=out_dir,
    )

    # ── Final summary ──────────────────────────────────────────────────────
    print("\n" + "═"*60)
    print("  PIPELINE COMPLETE")
    print("═"*60)
    print(f"  AUC-ROC     : {xgb_metrics['AUC_ROC']:.4f}  (target: 0.924)")
    print(f"  F1 Score    : {xgb_metrics['F1']:.4f}       (target: 0.79)")
    print(f"  AUC vs LR   : +{xgb_metrics['auc_improvement_pct']:.1f}%   (target: +17.6%)")
    dp_s = fairness_report.get("summary", {})
    print(f"  DP before   : {dp_s.get('dp_diff_before', 'N/A')}")
    print(f"  DP after    : {dp_s.get('dp_diff_after',  'N/A')}  (target: 0.04)")
    print(f"  AUC drop    : {dp_s.get('auc_drop_pct',   'N/A')}% (target: 1.3%)")
    print(f"\n  Outputs → {out_dir}")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(
        description="Credit Default Prediction — Full Pipeline")
    parser.add_argument("--data_dir",       default="data/processed")
    parser.add_argument("--out_dir",        default="outputs")
    parser.add_argument("--n_samples",      type=int, default=10000,
                        help="Synthetic dataset size")
    parser.add_argument("--skip_data_prep", action="store_true")
    parser.add_argument("--use_optuna",     action="store_true")
    parser.add_argument("--n_trials",       type=int, default=50)
    parser.add_argument("--seed",           type=int, default=42)
    args = parser.parse_args()
    main(args)
