# Workshop 08: Gradient Boosting & Tree Ensembles for Forecasting

Welcome to **Workshop 08** of *Machine Learning II: Forecasting Economic Time Series* at Lazarski University.

This full 2-hour hands-on lab uses **pure `scikit-learn` (`HistGradientBoostingRegressor`, `GradientBoostingRegressor`, `RandomForestRegressor`, `Ridge`)** — zero native OpenMP/`libomp` installation issues on macOS/Windows — with a 1-to-1 hyperparameter mapping table to `lightgbm.LGBMRegressor`. All data ingestion, Workshop 07 ALFRED 39-origin alignment, `RSAFS` lag-table preparation, synthetic panel scaling, and Diebold–Mariano math are pre-built in Cell 1 so every line you write directly proves a Lesson 08 concept.

---

## 🎯 Learning Objectives & Concept Proofs

1. **Chronological Early Stopping & Boosting Regularization:** Implement `fit_regularized_gbdt()` on a trailing chronological validation slice (never random shuffling) to prevent boosting overfitting.
2. **The Tree Extrapolation Bound & Differencing Fix (Real US `RSAFS`):** Implement `forecast_raw_vs_differenced_tree()` to prove that raw tree forecasts flatline at `max(y_train)` (`~$530B`) on trending retail sales, then break through the ceiling via first-differencing + exact level inversion (`y_{t-1} + dy_hat_t`).
3. **Two-Stage Ridge + GBDT Hybrid (Out-of-Fold Residual Discipline):** Implement `fit_predict_oof_hybrid()` training Stage-2 GBDT strictly on chronological `TimeSeriesSplit` out-of-fold Stage-1 residuals.
4. **Apples-to-Apples 39-Origin ALFRED Showdown vs. L07 Ridge:** Run `run_gbdt_vs_ridge_alfred_audit()` against the retained Workshop 07 Ridge benchmark (`retained_w07_benchmark.csv`) across full-sample, calm ex-2020, and 2020 COVID shock windows plus the Diebold–Mariano test.
5. **Global Cross-Learning vs. Local Starvation (M5 Tie-In):** Implement `compare_local_vs_global_panel()` to prove 1 Global GBDT beats 20 starved Local GBDTs on short related seasonal series.

---

## 📁 Repository Structure

```
workshop_08_gradient_boosting/
├── README.md                          <- This briefing document
├── hints.py                           <- Progressive 3-level hint CLI (8 problems x 3 levels)
├── data/
│   ├── alfred_indpro_vintages.csv     <- Retained ALFRED INDPRO vintages
│   ├── alfred_payems_vintages.csv     <- Retained ALFRED PAYEMS vintages
│   ├── alfred_cpiaucsl_vintages.csv   <- Retained ALFRED CPIAUCSL vintages
│   ├── retained_w07_benchmark.csv     <- Retained 39-origin Workshop 07 Ridge benchmark
│   └── RSAFS.csv                      <- US Retail & Food Services Sales (FRED)
├── student/
│   ├── hints.py                       <- Copy of hint CLI accessible from student/
│   └── workshop_08.ipynb              <- Student assignment notebook to complete
└── tests/
    ├── nb_loader.py                   <- Notebook AST function extractor
    └── test_workshop_08.py            <- Concept-first autograding suite (100 pts)
```

---

## 💡 Progressive Hints

```bash
python workshop_08_gradient_boosting/hints.py --list
python workshop_08_gradient_boosting/hints.py --task fit_predict_oof_hybrid --level 1
```

---

## 🧪 Autograding & Local Testing

```bash
# Install Workshop 08 dependencies:
pip install -e ".[w08]"

# Run the concept-first autograding suite:
pytest workshop_08_gradient_boosting/tests/test_workshop_08.py -v
# Or via Makefile:
make test-08
```

### Test Breakdown (100 Points Total)
- **Test 1 (15 pts):** `test_01_chronological_early_stopping_gbdt` — Chronological validation split, early stopping round $M^*$, and decreasing training MSE.
- **Test 2 (20 pts):** `test_02_tree_extrapolation_bound_and_differencing_fix` — Convex-hull ceiling proof on `RSAFS` and $>50\%$ RMSE drop via differencing + inversion.
- **Test 3 (20 pts):** `test_03_oof_hybrid_residual_discipline` — Out-of-fold Stage-1 residuals, exact additive hybrid decomposition, and nonlinear gain over Ridge.
- **Test 4 (20 pts):** `test_04_alfred_39_origin_gbdt_vs_ridge_audit` — Identical 39-origin ALFRED audit vs. L07 Ridge, 2020 shock outlier insurance, and DM $p$-value.
- **Test 5 (15 pts):** `test_05_global_vs_local_short_panel` — Global cross-learning beats 20 isolated local trees on short seasonal series.
- **Test 6 (10 pts):** `test_06_answers_to_practical_questions` — Substantive answers to the 3 verbatim Lesson 08 syllabus practical questions.
