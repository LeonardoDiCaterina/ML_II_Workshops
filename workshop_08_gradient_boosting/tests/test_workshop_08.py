"""
Autograding test suite for Workshop 08: Gradient Boosting & Tree Ensembles.

Concept-first verification (100 Points across 6 Tests):
  - Test 1 (15 pts): Chronological early stopping & regularized GBDT.
  - Test 2 (20 pts): Tree extrapolation convex-hull bound & differencing + inversion fix on RSAFS.
  - Test 3 (20 pts): Two-stage Ridge + GBDT hybrid trained strictly on OOF residuals.
  - Test 4 (20 pts): Controlled 39-origin ALFRED showdown vs. retained L07 Ridge + sub-period & DM audit.
  - Test 5 (15 pts): Global cross-learning vs. Local starvation on a short seasonal panel.
  - Test 6 (10 pts): Substantive answers to the 3 verbatim Lesson 08 syllabus practical questions.
"""

import json
import os
from pathlib import Path

import numpy as np
import pandas as pd
import pytest

from nb_loader import load_submission

module = load_submission()

load_w08_datasets = getattr(module, "load_w08_datasets", None)
simulate_short_panel = getattr(module, "simulate_short_panel", None)
fit_regularized_gbdt = getattr(module, "fit_regularized_gbdt", None)
forecast_raw_vs_differenced_tree = getattr(module, "forecast_raw_vs_differenced_tree", None)
fit_predict_oof_hybrid = getattr(module, "fit_predict_oof_hybrid", None)
run_gbdt_vs_ridge_alfred_audit = getattr(module, "run_gbdt_vs_ridge_alfred_audit", None)
compare_local_vs_global_panel = getattr(module, "compare_local_vs_global_panel", None)


def test_01_chronological_early_stopping_gbdt():
    """Test 1 (15 pts): Regularized GBDT with chronological early stopping."""
    assert callable(fit_regularized_gbdt), "fit_regularized_gbdt() not implemented"

    rng = np.random.default_rng(42)
    n = 150
    dates = pd.date_range("2010-01-01", periods=n, freq="MS")
    X = pd.DataFrame(
        {
            "lag1": rng.normal(0, 1, n),
            "lag2": rng.normal(0, 1, n),
            "noise1": rng.normal(0, 1, n),
            "noise2": rng.normal(0, 1, n),
        },
        index=dates,
    )
    y = pd.Series(np.where(X["lag1"] > 0.2, 1.5, -1.0) + 0.4 * X["lag2"] + rng.normal(0, 0.8, n), index=dates)

    res = fit_regularized_gbdt(X, y, val_fraction=0.2, max_iter=150, random_state=42)
    for key in ("estimator", "best_iter", "best_val_rmse", "train_mse_curve", "val_mse_curve"):
        assert key in res, f"Missing key '{key}' in fit_regularized_gbdt() output"

    assert 1 <= res["best_iter"] <= 150
    assert len(res["val_mse_curve"]) == 150
    assert res["estimator"].n_estimators == res["best_iter"], "Final estimator must use n_estimators=best_iter"
    assert res["best_val_rmse"] > 0 and np.isfinite(res["best_val_rmse"])
    # Training MSE should decrease over boosting iterations
    assert res["train_mse_curve"][-1] < res["train_mse_curve"][0]


def test_02_tree_extrapolation_bound_and_differencing_fix():
    """Test 2 (20 pts): Convex-hull ceiling theorem on US RSAFS and differencing + inversion fix."""
    assert callable(load_w08_datasets), "Helper load_w08_datasets() missing"
    assert callable(forecast_raw_vs_differenced_tree), "forecast_raw_vs_differenced_tree() not implemented"

    data = load_w08_datasets()
    res = forecast_raw_vs_differenced_tree(data["rsafs"], train_end="2019-12-01", random_state=42)

    for key in ("y_train_max", "y_test", "pred_raw", "pred_diff_level", "rmse_raw", "rmse_diff"):
        assert key in res, f"Missing key '{key}' in forecast_raw_vs_differenced_tree() output"

    # Theorem Proof: Raw tree predictions CANNOT exceed the training maximum!
    assert float(res["pred_raw"].max()) <= res["y_train_max"] + 1e-6, (
        "Raw tree predictions must obey the convex-hull bound <= max(y_train)!"
    )
    # Fix Proof: Differenced + inverted predictions MUST break through the ceiling and slash RMSE!
    assert float(res["pred_diff_level"].max()) > res["y_train_max"] + 50.0, (
        "Differenced + inverted tree forecasts should track RSAFS well above the 2019 ceiling!"
    )
    assert res["rmse_diff"] < 0.5 * res["rmse_raw"], (
        f"Expected differencing fix to cut RSAFS RMSE by >50% (raw={res['rmse_raw']:.2f}, diff={res['rmse_diff']:.2f})"
    )


def test_03_oof_hybrid_residual_discipline():
    """Test 3 (20 pts): Two-stage Ridge + GBDT hybrid trained strictly on OOF Stage-1 residuals."""
    assert callable(fit_predict_oof_hybrid), "fit_predict_oof_hybrid() not implemented"

    rng = np.random.default_rng(99)
    n = 160
    t = np.arange(n, dtype=float)
    x1 = rng.normal(0, 1, n)
    # Linear trend + nonlinear threshold shock
    y = pd.Series(0.5 * t + np.where(x1 > 0.5, 4.0, -2.0) + rng.normal(0, 0.5, n))
    X = pd.DataFrame({"t": t, "x1": x1, "x2": rng.normal(0, 1, n)})

    X_tr, y_tr = X.iloc[:-20], y.iloc[:-20]
    X_te, y_te = X.iloc[-20:], y.iloc[-20:]

    res = fit_predict_oof_hybrid(X_tr, y_tr, X_te, n_splits=4, random_state=42)
    for key in ("pred_stage1", "pred_residual", "pred_hybrid", "oof_residuals"):
        assert key in res, f"Missing key '{key}' in fit_predict_oof_hybrid() output"

    # OOF discipline check: TimeSeriesSplit never produces OOF predictions for the initial fold
    assert 0 < len(res["oof_residuals"]) < len(X_tr), (
        "oof_residuals should come from chronological TimeSeriesSplit folds (fewer rows than len(X_train))."
    )
    # Exact additive hybrid decomposition check
    np.testing.assert_allclose(
        res["pred_hybrid"],
        res["pred_stage1"] + res["pred_residual"],
        rtol=1e-6,
        atol=1e-6,
    )
    rmse_s1 = float(np.sqrt(np.mean((y_te.values - res["pred_stage1"]) ** 2)))
    rmse_hyb = float(np.sqrt(np.mean((y_te.values - res["pred_hybrid"]) ** 2)))
    assert rmse_hyb < rmse_s1, f"Hybrid ({rmse_hyb:.3f}) should beat pure Stage-1 Ridge ({rmse_s1:.3f}) on trend+nonlinear DGP."


def test_04_alfred_39_origin_gbdt_vs_ridge_audit():
    """Test 4 (20 pts): Apples-to-apples 39-origin ALFRED audit vs. retained Workshop 07 Ridge."""
    assert callable(run_gbdt_vs_ridge_alfred_audit), "run_gbdt_vs_ridge_alfred_audit() not implemented"

    data = load_w08_datasets()
    audit = run_gbdt_vs_ridge_alfred_audit(data, data["w07_benchmark"], random_state=42)

    assert "predictions" in audit and "metrics" in audit
    preds = audit["predictions"]
    assert len(preds) == len(data["w07_benchmark"]), "Must evaluate on all 39 retained W07 origins"
    for col in ("origin", "target_date", "y_true", "pred_ar2_rt", "pred_ridge_rt", "pred_gbdt_rt", "pred_hybrid_rt"):
        assert col in preds.columns, f"Missing column '{col}'"
    assert preds[["pred_gbdt_rt", "pred_hybrid_rt"]].isna().sum().sum() == 0

    m = audit["metrics"]
    for block in ("full_sample", "calm_ex_2020", "shock_2020"):
        assert block in m, f"Missing '{block}' metrics block"
        for model_k in ("ar2_rt", "ridge_rt", "gbdt_rt", "hybrid_rt"):
            assert m[block][model_k]["rmse"] > 0 and m[block][model_k]["mae"] > 0

    assert 0.0 <= m["dm_pvalue_gbdt_vs_ridge"] <= 1.0
    # Bounded GBDT leaves should beat linear Ridge during the 2020 shock and full sample
    assert m["shock_2020"]["gbdt_rt"]["rmse"] < m["shock_2020"]["ridge_rt"]["rmse"], (
        "Expected bounded GBDT to beat linear Ridge during the 2020 COVID shock."
    )


def test_05_global_vs_local_short_panel():
    """Test 5 (15 pts): Global cross-learning beats Local starvation on a short seasonal panel."""
    assert callable(simulate_short_panel), "Helper simulate_short_panel() missing"
    assert callable(compare_local_vs_global_panel), "compare_local_vs_global_panel() not implemented"

    panel = simulate_short_panel(n_series=20, n_train=24, n_test=12, seed=42)
    res = compare_local_vs_global_panel(panel, random_state=42)

    for key in ("local_rmse", "global_rmse", "improvement_pct", "local_preds", "global_preds"):
        assert key in res, f"Missing key '{key}'"
    assert res["global_rmse"] < res["local_rmse"], (
        f"Expected Global GBDT ({res['global_rmse']:.3f}) to beat Local GBDTs ({res['local_rmse']:.3f}) on short panel!"
    )
    assert res["improvement_pct"] > 5.0, "Expected >5% RMSE improvement from Global cross-learning."


def test_06_answers_to_practical_questions():
    """Test 6 (10 pts): Substantive answers to the 3 verbatim Lesson 08 practical questions."""
    workshop_dir = Path(__file__).resolve().parent.parent
    target = os.environ.get("AUTOGRADE_TARGET", "auto").lower()
    if target in ("instructor", "solution"):
        nb_path = workshop_dir / "instructor" / "workshop_08_solution.ipynb"
    else:
        nb_path = workshop_dir / "student" / "workshop_08.ipynb"

    assert nb_path.exists(), f"Notebook not found at {nb_path}"
    nb = json.loads(nb_path.read_text(encoding="utf-8"))
    md_text = "\n\n".join(
        "".join(c.get("source", []))
        for c in nb.get("cells", [])
        if c.get("cell_type") == "markdown"
    ).lower()

    assert "[write your response here" not in md_text, "Replace placeholder prompts with your written answers."
    assert any(k in md_text for k in ("learning_rate", "max_leaf_nodes", "num_leaves", "early stopping")), (
        "Q1 answer should discuss key GBDT/LightGBM regularization hyperparameters and early stopping."
    )
    assert any(k in md_text for k in ("differenc", "invert", "ceiling", "extrapolat")), (
        "Q2 answer should explain the tree extrapolation ceiling, differencing/detrending, and forecast inversion."
    )
    assert any(k in md_text for k in ("out-of-fold", "oof", "residual", "hybrid")), (
        "Q3 answer should explain out-of-fold residuals in two-stage hybrids and fair walk-forward evaluation."
    )
