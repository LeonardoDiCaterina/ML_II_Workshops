"""
Autograding test suite for Workshop 07: Real-Time Data, As-Of Features & Time-Aware Ridge Benchmark.

Concept-first verification (100 Points across 6 Tests):
  - Test 1 (15 pts): Real-time admissibility (v <= T, t < T) + future-vintage mutation proof.
  - Test 2 (15 pts): Causal lag/rolling features + future-row perturbation proof.
  - Test 3 (15 pts): Ragged-edge rolling distortion proof on real ALFRED COVID-era origins.
  - Test 4 (20 pts): Time-aware Pipeline(StandardScaler, Ridge) + 1000x scale-invariance proof.
  - Test 5 (25 pts): Controlled 39-origin vintage vs. revised audit + coefficient shift comparison.
  - Test 6 (10 pts): Comprehensive answers to the 3 verbatim Lesson 07 practical questions.
"""

import json
import os
from pathlib import Path

import numpy as np
import pandas as pd
import pytest

from nb_loader import load_submission

module = load_submission()

load_alfred_vintages = getattr(module, "load_alfred_vintages", None)
slice_asof_vintage = getattr(module, "slice_asof_vintage", None)
build_causal_features = getattr(module, "build_causal_features", None)
measure_ragged_edge_distortion = getattr(module, "measure_ragged_edge_distortion", None)
fit_time_aware_ridge = getattr(module, "fit_time_aware_ridge", None)
run_vintage_vs_revised_audit = getattr(module, "run_vintage_vs_revised_audit", None)


def test_01_asof_admissibility_and_revision_leakage():
    """Test 1 (15 pts): Real-time admissibility (v <= T, t < T) and zero future-vintage leakage."""
    assert callable(load_alfred_vintages), "Helper load_alfred_vintages() missing"
    assert callable(slice_asof_vintage), "slice_asof_vintage() not implemented"

    vintages = load_alfred_vintages()
    ip_df = vintages["indpro"]
    origin = "2020-04-01"

    asof_clean = slice_asof_vintage(ip_df, origin)
    assert isinstance(asof_clean, pd.Series), "slice_asof_vintage() must return a pd.Series"
    assert isinstance(asof_clean.index, pd.DatetimeIndex), "Index must be a DatetimeIndex"
    assert asof_clean.index.is_monotonic_increasing, "Index must be sorted chronologically"
    assert asof_clean.index.max() < pd.Timestamp(origin), "Contemporaneous/future observation leaked (t >= T)!"
    assert asof_clean.isna().sum() == 0, "Returned Series must not contain NaNs"

    # Conceptual Proof: Corrupting ALL vintages after origin must leave output bit-for-bit identical!
    corrupted = ip_df.copy()
    corrupted.loc[corrupted["vintage_date"] > pd.Timestamp(origin), "value"] += 9999.0
    asof_corrupted = slice_asof_vintage(corrupted, origin)
    pd.testing.assert_series_equal(
        asof_clean,
        asof_corrupted,
        check_names=False,
        obj="Data leakage detected! Future revisions (v > origin) affected slice_asof_vintage().",
    )

    with pytest.raises(ValueError):
        slice_asof_vintage(ip_df, "1990-01-01")


def test_02_causal_features_and_future_perturbation():
    """Test 2 (15 pts): Causal lag/rolling features and zero future-row perturbation leakage."""
    assert callable(build_causal_features), "build_causal_features() not implemented"

    dates = pd.date_range("2010-01-01", periods=60, freq="MS")
    rng = np.random.default_rng(7)
    growth_df = pd.DataFrame(
        {
            "ip_g": rng.normal(0.2, 1.0, 60),
            "pay_g": rng.normal(0.15, 0.4, 60),
            "cpi_g": rng.normal(0.25, 0.3, 60),
        },
        index=dates,
    )

    X_clean = build_causal_features(growth_df)
    expected_cols = {
        "ip_g_lag1", "ip_g_lag2", "ip_g_roll3",
        "pay_g_lag1", "pay_g_lag2", "pay_g_roll3",
        "cpi_g_lag1", "cpi_g_lag2", "cpi_g_roll3",
    }
    assert expected_cols.issubset(set(X_clean.columns)), f"Missing columns: {expected_cols - set(X_clean.columns)}"
    assert X_clean.isna().sum().sum() == 0, "Feature matrix must not contain NaNs"

    # Exact manual math check at a single interior timestamp
    t_check = dates[10]
    assert np.isclose(X_clean.loc[t_check, "ip_g_lag1"], growth_df.loc[dates[9], "ip_g"])
    assert np.isclose(X_clean.loc[t_check, "ip_g_lag2"], growth_df.loc[dates[8], "ip_g"])
    assert np.isclose(X_clean.loc[t_check, "ip_g_roll3"], growth_df.loc[dates[7:10], "ip_g"].mean())

    # Conceptual Proof: Corrupting the final 5 rows must leave ALL earlier feature rows unchanged!
    perturbed = growth_df.copy()
    perturbed.iloc[-5:] += 1e6
    X_pert = build_causal_features(perturbed)
    cutoff = dates[-5]
    pd.testing.assert_frame_equal(
        X_clean.loc[:cutoff - pd.DateOffset(months=0)].iloc[:-1],
        X_pert.loc[:cutoff - pd.DateOffset(months=0)].iloc[:-1],
        obj="Look-ahead leakage detected! Future rows changed past causal features.",
    )


def test_03_ragged_edge_rolling_distortion():
    """Test 3 (15 pts): Ragged-edge rolling average distortion on real ALFRED origins."""
    assert callable(measure_ragged_edge_distortion), "measure_ragged_edge_distortion() not implemented"

    vintages = load_alfred_vintages()
    res = measure_ragged_edge_distortion(
        vintages["indpro"], origin="2020-04-01", final_vintage="2025-12-01", window=3
    )

    required_keys = {
        "asof_last_obs",
        "revised_last_obs",
        "n_unpublished_months",
        "asof_roll_mean",
        "revised_roll_mean",
        "distortion",
    }
    assert required_keys.issubset(set(res.keys())), f"Missing keys: {required_keys - set(res.keys())}"
    assert pd.Timestamp(res["asof_last_obs"]) < pd.Timestamp("2020-04-01")
    assert res["n_unpublished_months"] >= 1, "INDPRO on 2020-04-01 should have >= 1 unpublished month (ragged edge)."
    assert np.isfinite(res["asof_roll_mean"]) and np.isfinite(res["revised_roll_mean"])
    assert np.isclose(res["distortion"], res["revised_roll_mean"] - res["asof_roll_mean"], atol=1e-9)
    assert abs(res["distortion"]) > 0.01, "Expected measurable ragged-edge/revision distortion on 2020-04-01."


def test_04_ridge_scale_invariance_and_tscv():
    """Test 4 (20 pts): Time-aware Pipeline(StandardScaler, Ridge) + 1000x scale-invariance proof."""
    assert callable(fit_time_aware_ridge), "fit_time_aware_ridge() not implemented"

    rng = np.random.default_rng(123)
    n = 120
    dates = pd.date_range("2010-01-01", periods=n, freq="MS")
    X = pd.DataFrame(
        {
            "x1": rng.normal(0, 1, n),
            "x2": rng.normal(0, 1, n),
            "x3": rng.normal(0, 1, n),
        },
        index=dates,
    )
    y = pd.Series(0.8 * X["x1"] - 0.5 * X["x2"] + 0.3 * X["x3"] + rng.normal(0, 0.4, n), index=dates)

    X_tr, y_tr = X.iloc[:-10], y.iloc[:-10]
    X_te = X.iloc[-10:]
    alphas = np.logspace(-2, 3, 11)

    fit_base = fit_time_aware_ridge(X_tr, y_tr, alphas=alphas, n_splits=4)
    for key in ("estimator", "best_alpha", "best_cv_rmse", "cv_curve"):
        assert key in fit_base, f"Missing key '{key}' in fit_time_aware_ridge() output"
    assert len(fit_base["cv_curve"]) == len(alphas), "cv_curve must have one row per alpha"
    assert fit_base["best_cv_rmse"] > 0 and np.isfinite(fit_base["best_cv_rmse"])

    preds_base = fit_base["estimator"].predict(X_te)

    # Conceptual Proof: Multiplying x1 by 1000x MUST leave best_alpha & predictions invariant!
    X_tr_scaled = X_tr.copy()
    X_te_scaled = X_te.copy()
    X_tr_scaled["x1"] = X_tr_scaled["x1"] * 1000.0
    X_te_scaled["x1"] = X_te_scaled["x1"] * 1000.0

    fit_scaled = fit_time_aware_ridge(X_tr_scaled, y_tr, alphas=alphas, n_splits=4)
    preds_scaled = fit_scaled["estimator"].predict(X_te_scaled)

    assert np.isclose(fit_base["best_alpha"], fit_scaled["best_alpha"], rtol=1e-6), (
        "Ridge failed scale-invariance check! Ensure StandardScaler is inside the Pipeline."
    )
    np.testing.assert_allclose(
        preds_base,
        preds_scaled,
        rtol=1e-5,
        atol=1e-5,
        err_msg="Predictions changed under 1000x unit rescaling — StandardScaler missing from Pipeline!",
    )


def test_05_vintage_vs_revised_controlled_audit():
    """Test 5 (25 pts): Controlled 39-origin vintage vs. revised audit + coefficient shift."""
    assert callable(run_vintage_vs_revised_audit), "run_vintage_vs_revised_audit() not implemented"

    vintages = load_alfred_vintages()
    audit = run_vintage_vs_revised_audit(
        vintages,
        target_vintage="2025-12-01",
        start_origin="2016-01-01",
        end_origin="2025-07-01",
        alphas=np.logspace(-2, 4, 13),
    )

    for key in ("predictions", "metrics", "coef_comparison"):
        assert key in audit, f"Missing key '{key}' in run_vintage_vs_revised_audit() output"

    preds = audit["predictions"]
    assert isinstance(preds, pd.DataFrame) and len(preds) >= 35, f"Expected >= 35 origins, got {len(preds)}"
    for col in ("origin", "target_date", "y_true", "pred_ar2_rt", "pred_ridge_rt", "pred_ridge_rev"):
        assert col in preds.columns, f"Missing column '{col}' in predictions"
    assert preds[["y_true", "pred_ar2_rt", "pred_ridge_rt", "pred_ridge_rev"]].isna().sum().sum() == 0
    assert preds["origin"].is_monotonic_increasing, "Origins must be chronologically ordered"

    metrics = audit["metrics"]
    for block in ("full_sample", "calm_ex_2020"):
        assert block in metrics, f"Missing '{block}' metrics block"
        for model_key in ("ar2_rt", "ridge_rt", "ridge_rev"):
            assert metrics[block][model_key]["rmse"] > 0
            assert metrics[block][model_key]["mae"] > 0

    # Real-time Ridge should beat simple AR(2) in calm periods on this macro panel
    assert metrics["calm_ex_2020"]["ridge_rt"]["rmse"] < metrics["calm_ex_2020"]["ar2_rt"]["rmse"], (
        "Expected multivariate Ridge RT to outperform univariate AR(2) in calm periods (ex-2020)."
    )

    # Agyekum & Obese (2026) tie-in: standardized |beta_j| comparison table
    coef_df = audit["coef_comparison"]
    assert isinstance(coef_df, pd.DataFrame) and len(coef_df) == 9
    assert {"feature", "rt_mean_abs_coef", "rev_mean_abs_coef"}.issubset(set(coef_df.columns))
    assert (coef_df["rt_mean_abs_coef"] >= 0).all() and (coef_df["rev_mean_abs_coef"] >= 0).all()


def test_06_answers_to_practical_questions():
    """Test 6 (10 pts): Substantive answers to the 3 verbatim Lesson 07 practical questions."""
    workshop_dir = Path(__file__).resolve().parent.parent
    target = os.environ.get("AUTOGRADE_TARGET", "auto").lower()
    if target in ("instructor", "solution"):
        nb_path = workshop_dir / "instructor" / "workshop_07_solution.ipynb"
    else:
        nb_path = workshop_dir / "student" / "workshop_07.ipynb"

    assert nb_path.exists(), f"Notebook not found at {nb_path}"
    nb = json.loads(nb_path.read_text(encoding="utf-8"))
    md_text = "\n\n".join(
        "".join(c.get("source", []))
        for c in nb.get("cells", [])
        if c.get("cell_type") == "markdown"
    ).lower()

    assert "[write your response here" not in md_text, "Replace placeholder prompts with your written answers."

    # Verify conceptual coverage for all 3 verbatim syllabus practical questions
    assert any(k in md_text for k in ("vintage_date", "v <= t", "as-of", "admissib")), (
        "Q1 answer should explain vintage selection (v <= T) and as-of feature construction."
    )
    assert any(k in md_text for k in ("pipeline", "standardscaler", "timeseriessplit")), (
        "Q2 answer should explain in-fold Pipeline(StandardScaler, Ridge) and chronological tuning."
    )
    assert any(k in md_text for k in ("rmse", "mae", "revised", "2020")), (
        "Q3 answer should quantify how revised predictors shift reported error vs. real-time vintages."
    )
