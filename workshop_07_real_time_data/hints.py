#!/usr/bin/env python3
"""
Progressive 3-Level Hint CLI & Notebook Helper for Workshop 07:
Real-Time Data, As-Of Features & Time-Aware Ridge Benchmark.

Provides 3 progressive hint levels (conceptual nudge -> API/formula pointer -> near-complete
implementation skeleton) for all 5 concept-proof coding functions and the 3 verbatim syllabus
practical questions (8 problems x 3 levels = 24 hints).
"""

import argparse
from typing import Dict, List, Optional

HINTS: Dict[str, Dict[str, object]] = {
    "slice_asof_vintage": {
        "title": "Concept 1: Real-Time Admissibility (slice_asof_vintage)",
        "levels": [
            (
                "Conceptual nudge: The real-time information set I_T requires TWO inequalities: "
                "vintage_date <= origin (only releases already public on T) AND observation_date < origin "
                "(only strictly historical reference periods). Between multiple releases for the same "
                "observation_date, keep the most recent admissible release."
            ),
            (
                "API pointer: Convert origin with pd.Timestamp(origin), filter "
                "alfred_df[alfred_df['vintage_date'] <= origin_ts].sort_values('vintage_date'), "
                "then call .groupby('observation_date')['value'].last().sort_index() and slice "
                "asof[asof.index < origin_ts]."
            ),
            (
                "Near-complete skeleton:\n"
                "    origin_ts = pd.Timestamp(origin)\n"
                "    admissible = alfred_df[alfred_df['vintage_date'] <= origin_ts].sort_values('vintage_date')\n"
                "    asof = admissible.groupby('observation_date')['value'].last().sort_index()\n"
                "    asof = asof[asof.index < origin_ts]\n"
                "    if asof.empty:\n"
                "        raise ValueError(f'No admissible observations before {origin_ts.date()}')\n"
                "    return asof.astype(float)"
            ),
        ],
    },
    "build_causal_features": {
        "title": "Concept 2a: Causal Lag & Rolling Operator (build_causal_features)",
        "levels": [
            (
                "Conceptual nudge: Row t of X must depend ONLY on observations from t-1, t-2, and t-3. "
                "Never call .rolling(3).mean() before .shift(1) — otherwise row t leaks contemporaneous "
                "growth at t!"
            ),
            (
                "API pointer: Initialize X = pd.DataFrame(index=growth_df.index). Loop over each "
                "col in growth_df.columns and assign X[f'{col}_lag1'] = growth_df[col].shift(1), "
                "X[f'{col}_lag2'] = growth_df[col].shift(2), and "
                "X[f'{col}_roll3'] = growth_df[col].shift(1).rolling(3).mean(). Return X.dropna()."
            ),
            (
                "Near-complete skeleton:\n"
                "    X = pd.DataFrame(index=growth_df.index)\n"
                "    for col in growth_df.columns:\n"
                "        X[f'{col}_lag1'] = growth_df[col].shift(1)\n"
                "        X[f'{col}_lag2'] = growth_df[col].shift(2)\n"
                "        X[f'{col}_roll3'] = growth_df[col].shift(1).rolling(3).mean()\n"
                "    return X.dropna()"
            ),
        ],
    },
    "measure_ragged_edge_distortion": {
        "title": "Concept 2b: Ragged-Edge Rolling Distortion (measure_ragged_edge_distortion)",
        "levels": [
            (
                "Conceptual nudge: On forecast origin T, monthly macro indicators lag by 1–2 months. "
                "Compare the trailing 3-month average of MoM % growth using ONLY what slice_asof_vintage(origin) "
                "returns versus what the revised final_vintage CSV shows for months < origin."
            ),
            (
                "API pointer: Call slice_asof_vintage(alfred_df, origin_ts) for the real-time slice, and "
                "slice_asof_vintage(alfred_df, pd.Timestamp(final_vintage) + pd.Timedelta(days=1)) "
                "filtered to index < origin_ts for the revised slice. Compute .pct_change(fill_method=None) * 100.0 "
                "on both, take .iloc[-window:].mean(), and compute month gap + distortion = revised - asof."
            ),
            (
                "Near-complete skeleton:\n"
                "    origin_ts = pd.Timestamp(origin)\n"
                "    asof_g = (slice_asof_vintage(alfred_df, origin_ts).pct_change(fill_method=None) * 100.0).dropna()\n"
                "    rev_all = slice_asof_vintage(alfred_df, pd.Timestamp(final_vintage) + pd.Timedelta(days=1))\n"
                "    rev_g = (rev_all[rev_all.index < origin_ts].pct_change(fill_method=None) * 100.0).dropna()\n"
                "    asof_last, rev_last = pd.Timestamp(asof_g.index[-1]), pd.Timestamp(rev_g.index[-1])\n"
                "    n_unpub = int((rev_last.year - asof_last.year) * 12 + (rev_last.month - asof_last.month))\n"
                "    asof_m, rev_m = float(asof_g.iloc[-window:].mean()), float(rev_g.iloc[-window:].mean())\n"
                "    return {'asof_last_obs': asof_last, 'revised_last_obs': rev_last, 'n_unpublished_months': n_unpub,\n"
                "            'asof_roll_mean': asof_m, 'revised_roll_mean': rev_m, 'distortion': float(rev_m - asof_m)}"
            ),
        ],
    },
    "fit_time_aware_ridge": {
        "title": "Concept 3: Time-Aware Pipeline(StandardScaler, Ridge) (fit_time_aware_ridge)",
        "levels": [
            (
                "Conceptual nudge: Ridge penalizes lambda * ||beta||_2^2, which is NOT scale-invariant — "
                "and StandardScaler must NEVER see validation folds before splitting. Put StandardScaler "
                "and Ridge inside one sklearn Pipeline, then pass that Pipeline to GridSearchCV with TimeSeriesSplit."
            ),
            (
                "API pointer: Build pipe = Pipeline([('scaler', StandardScaler()), ('ridge', Ridge())]). "
                "Pass param_grid={'ridge__alpha': alpha_grid}, cv=TimeSeriesSplit(n_splits=n_splits), "
                "and scoring='neg_mean_squared_error' to GridSearchCV. Note that cv_mse = -gs.cv_results_['mean_test_score'] "
                "and best_cv_rmse = float(np.sqrt(-gs.best_score_))."
            ),
            (
                "Near-complete skeleton:\n"
                "    alpha_grid = np.logspace(-2, 4, 13) if alphas is None else np.asarray(list(alphas), dtype=float)\n"
                "    pipe = Pipeline([('scaler', StandardScaler()), ('ridge', Ridge())])\n"
                "    gs = GridSearchCV(pipe, {'ridge__alpha': alpha_grid},\n"
                "                      cv=TimeSeriesSplit(n_splits=n_splits), scoring='neg_mean_squared_error')\n"
                "    gs.fit(X_train, y_train)\n"
                "    cv_curve = pd.DataFrame({'alpha': alpha_grid, 'cv_mse': -gs.cv_results_['mean_test_score']})\n"
                "    return {'estimator': gs.best_estimator_, 'best_alpha': float(gs.best_params_['ridge__alpha']),\n"
                "            'best_cv_rmse': float(np.sqrt(-gs.best_score_)), 'cv_curve': cv_curve}"
            ),
        ],
    },
    "run_vintage_vs_revised_audit": {
        "title": "Concept 4: Controlled Vintage vs. Revised Audit (run_vintage_vs_revised_audit)",
        "levels": [
            (
                "Conceptual nudge: For a fair controlled experiment, hold the forecast origins and the "
                "ground-truth target vintage (split['y_true_final']) strictly identical across all three models: "
                "AR(2) RT, Ridge RT (trained on X_tr_rt, y_tr_rt), and Ridge Revised (trained on X_tr_rev, y_tr_rev)."
            ),
            (
                "API pointer: Inside the pre-filled origin loop, call fit_time_aware_ridge(X_tr_rt, y_tr_rt, ...) "
                "and predict on X_rt_te; then call fit_time_aware_ridge(X_tr_rev, y_tr_rev, ...) and predict on X_rev_te. "
                "Extract standardized coefficient magnitudes via np.abs(fit['estimator'].named_steps['ridge'].coef_)."
            ),
            (
                "Near-complete skeleton (inside the pre-filled loop):\n"
                "    ar_pipe = Pipeline([('scaler', StandardScaler()), ('ridge', Ridge(alpha=1e-6))])\n"
                "    ar_pipe.fit(X_tr_rt[['ip_g_lag1', 'ip_g_lag2']], y_tr_rt)\n"
                "    pred_ar2 = float(ar_pipe.predict(X_rt_te[['ip_g_lag1', 'ip_g_lag2']])[0])\n"
                "    rt_fit = fit_time_aware_ridge(X_tr_rt, y_tr_rt, alphas=alpha_grid, n_splits=4)\n"
                "    pred_rt = float(rt_fit['estimator'].predict(X_rt_te)[0])\n"
                "    rt_abs_coefs.append(np.abs(rt_fit['estimator'].named_steps['ridge'].coef_))\n"
                "    rev_fit = fit_time_aware_ridge(X_tr_rev, y_tr_rev, alphas=alpha_grid, n_splits=4)\n"
                "    pred_rev = float(rev_fit['estimator'].predict(X_rev_te)[0])\n"
                "    rev_abs_coefs.append(np.abs(rev_fit['estimator'].named_steps['ridge'].coef_))"
            ),
        ],
    },
    "q1_vintage_and_asof_feature": {
        "title": "Practical Q1: Selecting the Vintage & Constructing an As-Of Feature",
        "levels": [
            (
                "Conceptual nudge: State the two admissibility inequalities (vintage_date <= T and "
                "observation_date < T) and explain why filtering on observation_date alone leaks revisions."
            ),
            (
                "Structure pointer: Walk through (1) filtering the ALFRED archive for v <= T, "
                "(2) grouping by observation_date and taking the latest release, (3) computing growth rates "
                "and shift(1) / shift(1).rolling(3).mean() strictly inside that slice, and (4) respecting the ragged edge."
            ),
            (
                "Checklist of key terms to cite: vintage_date <= origin, observation_date < origin, "
                "latest admissible release, ragged edge / publication lag, shift(1) before rolling(3)."
            ),
        ],
    },
    "q2_chronological_scaling_and_ridge": {
        "title": "Practical Q2: Scaling Features & Tuning Ridge Using Only Earlier Observations",
        "levels": [
            (
                "Conceptual nudge: Explain BOTH why Ridge requires standardization (the L2 penalty "
                "lambda * ||beta||_2^2 depends on raw units) AND why StandardScaler must sit inside a Pipeline."
            ),
            (
                "Structure pointer: Contrast illegal global StandardScaler().fit_transform(X) (leaks future "
                "mean/std into validation folds) against Pipeline([('scaler', StandardScaler()), ('ridge', Ridge())]) "
                "inside GridSearchCV(cv=TimeSeriesSplit(...)), refit strictly on [1, T_k]."
            ),
            (
                "Checklist of key terms to cite: L2 penalty scale sensitivity, Pipeline, StandardScaler "
                "fit per fold, TimeSeriesSplit, chronological GridSearchCV, zero look-ahead leakage."
            ),
        ],
    },
    "q3_revised_vs_vintage_error_change": {
        "title": "Practical Q3: How Much Reported Error Changes When Revised Inputs Replace Vintages",
        "levels": [
            (
                "Conceptual nudge: Cite your actual numbers from Concept 4! Report both full-sample RMSE/MAE "
                "and calm-period (ex-2020) RMSE/MAE when holding the 39 origins and fixed 2025-12 target constant."
            ),
            (
                "Structure pointer: Discuss (1) the headline RMSE gap between Real-Time Ridge and Revised Ridge, "
                "(2) why turning points like 2020 amplify revision distortions, and (3) how standardized Ridge "
                "weights |beta_j| also shift between real-time and revised data (echoing Agyekum & Obese 2026)."
            ),
            (
                "Checklist of key terms to cite: identical origins, fixed target vintage (2025-12), "
                "RMSE vs. MAE, 2020 shock vs. calm periods, understated real-time risk, coefficient/importance shift."
            ),
        ],
    },
}


def list_hints() -> List[str]:
    """
    Print and return all available Workshop 07 hint keys.

    :return: Ordered list of problem keys in ``HINTS``.
    :rtype: List[str]
    """
    print("Workshop 07 — Available Problems (3 Progressive Hints Each)")
    print("─" * 68)
    for key, meta in HINTS.items():
        print(f"  {key:<34s}  {meta['title']}")
    print("\nUsage: hint('<problem_key>') or hint('<problem_key>', level=1)")
    return list(HINTS.keys())


def hint(task: str, level: Optional[int] = None) -> str:
    """
    Display progressive hints (levels 1–3) for a Workshop 07 problem.

    :param task: Problem key from ``HINTS`` (call ``list_hints()`` to see all keys).
    :type task: str
    :param level: Optional hint level (``1``, ``2``, or ``3``). If ``None``, prints all 3 levels.
    :type level: Optional[int]
    :return: Formatted hint text.
    :rtype: str
    :raises KeyError: If ``task`` is not found in ``HINTS``.
    :raises ValueError: If ``level`` is not ``None``, ``1``, ``2``, or ``3``.
    """
    if task not in HINTS:
        raise KeyError(f"Unknown task '{task}'. Available: {list(HINTS.keys())}")
    meta = HINTS[task]
    levels: List[str] = meta["levels"]  # type: ignore[assignment]

    if level is not None:
        if level not in (1, 2, 3):
            raise ValueError("Hint level must be 1, 2, or 3.")
        text = f"[{meta['title']} — Hint Level {level}/3]\n{levels[level - 1]}"
    else:
        blocks = [f"=== {meta['title']} ==="]
        for idx, body in enumerate(levels, start=1):
            blocks.append(f"\n[Level {idx}/3]\n{body}")
        text = "\n".join(blocks)

    print(text)
    return text


def main() -> None:
    """
    Parse CLI arguments and display Workshop 07 progressive hints.

    :return: ``None``
    :rtype: None
    """
    parser = argparse.ArgumentParser(description="Workshop 07 Progressive Hint System")
    parser.add_argument("--list", action="store_true", help="List all available problem keys.")
    parser.add_argument("--task", type=str, help="Problem key to display hints for.")
    parser.add_argument("--level", type=int, choices=[1, 2, 3], help="Hint level (1, 2, or 3).")
    parser.add_argument("--all", action="store_true", help="Display all hints for all problems.")
    args = parser.parse_args()

    if args.list or (not args.task and not args.all):
        list_hints()
    elif args.all:
        for key in HINTS:
            hint(key)
            print()
    else:
        hint(args.task, level=args.level)


if __name__ == "__main__":
    main()
