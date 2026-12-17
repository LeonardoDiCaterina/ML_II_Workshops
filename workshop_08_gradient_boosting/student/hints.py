#!/usr/bin/env python3
"""
Progressive 3-Level Hint CLI & Notebook Helper for Workshop 08:
Gradient Boosting & Tree Ensembles (Pure scikit-learn GBDT / HistGradientBoosting).

Provides 3 progressive hint levels (conceptual nudge -> API pointer -> near-complete skeleton)
for all 5 concept-proof functions and the 3 verbatim Lesson 08 syllabus practical questions
(8 problems x 3 levels = 24 hints).
"""

import argparse
from typing import Dict, List, Optional

HINTS: Dict[str, Dict[str, object]] = {
    "fit_regularized_gbdt": {
        "title": "Concept 1: Chronological Early Stopping & Regularized GBDT (fit_regularized_gbdt)",
        "levels": [
            (
                "Conceptual nudge: Never use random train_test_split on a time series! Slice the "
                "chronological tail (last val_fraction of rows) for validation, watch staged_predict() "
                "MSE across boosting rounds 1..max_iter to find best_iter, then refit on all of X_train."
            ),
            (
                "API pointer: Fit a probe GradientBoostingRegressor(n_estimators=max_iter, "
                "learning_rate=learning_rate, max_depth=2, max_leaf_nodes=max_leaf_nodes, "
                "min_samples_leaf=min_samples_leaf, subsample=0.8, random_state=random_state) on (X_tr, y_tr). "
                "Compute val_mse = np.array([np.mean((y_va.values - p) ** 2) for p in probe.staged_predict(X_va)]), "
                "set best_iter = int(np.argmin(val_mse)) + 1, and refit final_model with n_estimators=best_iter."
            ),
            (
                "Near-complete skeleton:\n"
                "    probe = GradientBoostingRegressor(n_estimators=max_iter, learning_rate=learning_rate,\n"
                "        max_depth=2, max_leaf_nodes=max_leaf_nodes, min_samples_leaf=min_samples_leaf,\n"
                "        subsample=0.8, random_state=random_state).fit(X_tr, y_tr)\n"
                "    train_mse = np.array([np.mean((y_tr.values - p) ** 2) for p in probe.staged_predict(X_tr)])\n"
                "    val_mse = np.array([np.mean((y_va.values - p) ** 2) for p in probe.staged_predict(X_va)])\n"
                "    best_iter = int(np.argmin(val_mse)) + 1\n"
                "    final_model = GradientBoostingRegressor(n_estimators=best_iter, learning_rate=learning_rate,\n"
                "        max_depth=2, max_leaf_nodes=max_leaf_nodes, min_samples_leaf=min_samples_leaf,\n"
                "        subsample=0.8, random_state=random_state).fit(X_train, y_train)"
            ),
        ],
    },
    "forecast_raw_vs_differenced_tree": {
        "title": "Concept 2: Tree Extrapolation Bound & Differencing Fix (forecast_raw_vs_differenced_tree)",
        "levels": [
            (
                "Conceptual nudge: Tree leaves output averages of training targets, so a raw tree on "
                "trending RSAFS levels is trapped below max(y_train). Training the exact same tree on "
                "first differences dy_t = y_t - y_{t-1} makes the target stationary; invert back via "
                "y_hat_t = y_{t-1} + dy_hat_t."
            ),
            (
                "API pointer: Fit GradientBoostingRegressor(n_estimators=150, max_depth=3, max_leaf_nodes=7, "
                "learning_rate=0.05, min_samples_leaf=5, random_state=random_state) twice: once on "
                "(X_tr, y_tr) -> pred_raw, and once on (Xd_tr, yd_tr) -> pred_diff_level = "
                "pd.Series(prev_level_te.values + diff_model.predict(Xd_te), index=Xd_te.index)."
            ),
            (
                "Near-complete skeleton:\n"
                "    raw_model = GradientBoostingRegressor(n_estimators=150, max_depth=3, max_leaf_nodes=7,\n"
                "        learning_rate=0.05, min_samples_leaf=5, random_state=random_state).fit(X_tr, y_tr)\n"
                "    pred_raw = pd.Series(raw_model.predict(X_te), index=X_te.index)\n"
                "    diff_model = GradientBoostingRegressor(n_estimators=150, max_depth=3, max_leaf_nodes=7,\n"
                "        learning_rate=0.05, min_samples_leaf=5, random_state=random_state).fit(Xd_tr, yd_tr)\n"
                "    pred_diff_level = pd.Series(prev_level_te.values + diff_model.predict(Xd_te), index=Xd_te.index)"
            ),
        ],
    },
    "fit_predict_oof_hybrid": {
        "title": "Concept 3: Two-Stage Statistical + ML OOF Residual Hybrid (fit_predict_oof_hybrid)",
        "levels": [
            (
                "Conceptual nudge: Never train Stage-2 GBDT on Stage-1's in-sample residuals (they are "
                "artificially compressed!). Loop over TimeSeriesSplit folds, fit Stage-1 Ridge on tr_idx, "
                "collect out-of-fold residuals on va_idx, train Stage-2 GBDT on those OOF residuals, "
                "and finally refit Stage-1 Ridge on full X_train."
            ),
            (
                "API pointer: Inside for tr_idx, va_idx in TimeSeriesSplit(n_splits=n_splits).split(X_train): "
                "fit Pipeline([('scaler', StandardScaler()), ('ridge', Ridge(alpha=10.0))]), compute "
                "r_va = y_train.iloc[va_idx].values - s1_fold.predict(X_train.iloc[va_idx]). "
                "Concatenate X_oof and r_oof, fit GradientBoostingRegressor on (X_oof, r_oof), "
                "refit stage1_full on (X_train, y_train), and return pred_hybrid = pred_stage1 + pred_residual."
            ),
            (
                "Near-complete skeleton:\n"
                "    for tr_idx, va_idx in TimeSeriesSplit(n_splits=n_splits).split(X_train):\n"
                "        s1 = Pipeline([('scaler', StandardScaler()), ('ridge', Ridge(alpha=10.0))])\n"
                "        s1.fit(X_train.iloc[tr_idx], y_train.iloc[tr_idx])\n"
                "        oof_X_parts.append(X_train.iloc[va_idx])\n"
                "        oof_r_parts.append(pd.Series(y_train.iloc[va_idx].values - s1.predict(X_train.iloc[va_idx]),\n"
                "                                     index=X_train.iloc[va_idx].index))\n"
                "    X_oof, r_oof = pd.concat(oof_X_parts), pd.concat(oof_r_parts)\n"
                "    stage2 = GradientBoostingRegressor(n_estimators=60, max_depth=2, max_leaf_nodes=5, learning_rate=0.05,\n"
                "        min_samples_leaf=10, subsample=0.8, random_state=random_state).fit(X_oof, r_oof)\n"
                "    stage1_full = Pipeline([('scaler', StandardScaler()), ('ridge', Ridge(alpha=10.0))]).fit(X_train, y_train)\n"
                "    pred_stage1, pred_residual = stage1_full.predict(X_test), stage2.predict(X_test)\n"
                "    pred_hybrid = pred_stage1 + pred_residual"
            ),
        ],
    },
    "run_gbdt_vs_ridge_alfred_audit": {
        "title": "Concept 4: 39-Origin ALFRED Showdown vs. L07 Ridge (run_gbdt_vs_ridge_alfred_audit)",
        "levels": [
            (
                "Conceptual nudge: The 39-origin loop and W07 Ridge predictions are already pre-filled. "
                "At each origin, fit a shallow regularized GradientBoostingRegressor (max_depth=2, "
                "learning_rate=0.05, subsample=0.8) on (X_tr, y_tr) and call fit_predict_oof_hybrid()."
            ),
            (
                "API pointer: Inside the loop, fit gbdt = GradientBoostingRegressor(n_estimators=60, "
                "max_depth=2, learning_rate=0.05, subsample=0.8, random_state=random_state).fit(X_tr, y_tr), "
                "predict pred_gbdt = float(gbdt.predict(X_te)[0]), and get pred_hybrid = "
                "float(fit_predict_oof_hybrid(X_tr, y_tr, X_te, n_splits=4, random_state=random_state)['pred_hybrid'][0])."
            ),
            (
                "Near-complete skeleton (inside the pre-filled loop):\n"
                "    gbdt = GradientBoostingRegressor(n_estimators=60, max_depth=2, learning_rate=0.05,\n"
                "        subsample=0.8, random_state=random_state).fit(X_tr, y_tr)\n"
                "    pred_gbdt = float(gbdt.predict(X_te)[0])\n"
                "    hyb = fit_predict_oof_hybrid(X_tr, y_tr, X_te, n_splits=4, random_state=random_state)\n"
                "    pred_hybrid = float(hyb['pred_hybrid'][0])"
            ),
        ],
    },
    "compare_local_vs_global_panel": {
        "title": "Concept 5: Global Cross-Learning vs. Local Starvation (compare_local_vs_global_panel)",
        "levels": [
            (
                "Conceptual nudge: Local forecasting fits one separate tree model per series_id on just "
                "24 observations (high variance / starvation). Global forecasting fits ONE tree model across "
                "all 20 series stacked together (480 rows) with series_id as a feature."
            ),
            (
                "API pointer: For local, loop over sid, tr_grp in train_df.groupby('series_id'), fit "
                "GradientBoostingRegressor on tr_grp[fcols] -> predict on test_df[test_df['series_id'] == sid]. "
                "For global, fit ONE GradientBoostingRegressor on train_df[fcols + ['series_id']] -> predict on test_df."
            ),
            (
                "Near-complete skeleton:\n"
                "    for sid, tr_grp in train_df.groupby('series_id'):\n"
                "        te_grp = test_df[test_df['series_id'] == sid]\n"
                "        m_loc = GradientBoostingRegressor(n_estimators=60, max_depth=2, max_leaf_nodes=5, learning_rate=0.05,\n"
                "            min_samples_leaf=5, random_state=random_state).fit(tr_grp[fcols], tr_grp[target_col])\n"
                "        local_preds.loc[te_grp.index] = m_loc.predict(te_grp[fcols])\n"
                "    m_glob = GradientBoostingRegressor(n_estimators=60, max_depth=3, max_leaf_nodes=7, learning_rate=0.05,\n"
                "        min_samples_leaf=10, random_state=random_state).fit(train_df[fcols + ['series_id']], train_df[target_col])\n"
                "    global_preds = pd.Series(m_glob.predict(test_df[fcols + ['series_id']]), index=test_df.index)"
            ),
        ],
    },
    "q1_gbdt_lags_and_hyperparameters": {
        "title": "Practical Q1: Fitting GBDT/LightGBM on Lag Features & First Hyperparameters to Tune",
        "levels": [
            (
                "Conceptual nudge: Explain causal lag construction (shift(k), never shuffling) and why "
                "boosting needs strict regularization on short macro series."
            ),
            (
                "Structure pointer: Name the top regularization dials first — learning_rate (shrinkage), "
                "max_leaf_nodes / num_leaves (or max_depth), min_samples_leaf / min_child_samples, and "
                "chronological early stopping (n_estimators / max_iter) on a trailing validation window."
            ),
            (
                "Checklist of key terms: causal shift(k), chronological validation split, learning_rate, "
                "max_leaf_nodes / num_leaves, min_samples_leaf, early stopping."
            ),
        ],
    },
    "q2_differencing_detrending_inversion": {
        "title": "Practical Q2: Differencing/Detrending for Trees & Exact Forecast Inversion",
        "levels": [
            (
                "Conceptual nudge: Start from the tree extrapolation bound — leaves output averages of "
                "training targets, so raw trees cannot exceed max(y_train) on a trending series like RSAFS."
            ),
            (
                "Structure pointer: Show the 2-step differencing fix: (1) train the tree on stationary "
                "dy_t = y_t - y_{t-1} (or residuals from a linear trend), and (2) invert back to levels "
                "via y_hat_t = y_{t-1} + dy_hat_t (or cumulative sum for multi-step h > 1)."
            ),
            (
                "Checklist of key terms: convex-hull / training ceiling bound, RSAFS flatline, "
                "first difference dy_t, exact level inversion y_{t-1} + dy_hat_t."
            ),
        ],
    },
    "q3_hybrid_model_and_fair_evaluation": {
        "title": "Practical Q3: Building a Statistical + ML Hybrid & Evaluating It Fairly",
        "levels": [
            (
                "Conceptual nudge: Explain the two-stage decomposition y_hat = y_hat_stat + r_hat_ml "
                "and why Stage-2 MUST train on out-of-fold Stage-1 residuals, never in-sample residuals."
            ),
            (
                "Structure pointer: Describe (1) generating chronological OOF Stage-1 residuals via "
                "TimeSeriesSplit, (2) training regularized GBDT on those OOF residuals, (3) evaluating "
                "on identical walk-forward origins against Ridge & standalone GBDT with sub-period + DM checks."
            ),
            (
                "Checklist of key terms: Stage-1 linear/statistical backbone, Stage-2 ML residual learner, "
                "out-of-fold (OOF) vs. in-sample residual leak, identical origins, sub-period & Diebold-Mariano check."
            ),
        ],
    },
}


def list_hints() -> List[str]:
    """
    Print and return all available Workshop 08 hint keys.

    :return: Ordered list of problem keys in ``HINTS``.
    :rtype: List[str]
    """
    print("Workshop 08 — Available Problems (3 Progressive Hints Each)")
    print("─" * 68)
    for key, meta in HINTS.items():
        print(f"  {key:<34s}  {meta['title']}")
    print("\nUsage: hint('<problem_key>') or hint('<problem_key>', level=1)")
    return list(HINTS.keys())


def hint(task: str, level: Optional[int] = None) -> str:
    """
    Display progressive hints (levels 1–3) for a Workshop 08 problem.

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
    Parse CLI arguments and display Workshop 08 progressive hints.

    :return: ``None``
    :rtype: None
    """
    parser = argparse.ArgumentParser(description="Workshop 08 Progressive Hint System")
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
