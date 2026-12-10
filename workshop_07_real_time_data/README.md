# Workshop 07: Real-Time Data, As-Of Features & Time-Aware Ridge Benchmark

Welcome to **Workshop 07** (the **Part II kickoff**) of *Machine Learning II: Forecasting Economic Time Series* at Lazarski University.

This full 2-hour hands-on lab is designed to **prove the core econometric and ML concepts** of real-time forecasting — not to test your pandas wrangling speed. All ALFRED CSV ingestion, date alignment, and benchmark-export plumbing is pre-built in Cell 1 so every line you write directly proves a Lesson 07 principle.

---

## 🎯 Learning Objectives & Concept Proofs

1. **Real-Time Admissibility ($v \le T,\; t < T$):** Implement `slice_asof_vintage()` on cached ALFRED archives (`INDPRO`, `PAYEMS`, `CPIAUCSL`, `GDPC1`) and prove via a future-vintage mutation test that post-origin revisions cannot leak.
2. **Causal Lags & The Ragged-Edge Rolling Trap:** Implement `build_causal_features()` and `measure_ragged_edge_distortion()` to prove why `shift(1)` must precede `.rolling(3)` and quantify how unpublished months distort quarterly rolling averages around turning points like 2020.
3. **Time-Aware Ridge ($L_2$) & Scale-Invariance Proof:** Implement `fit_time_aware_ridge()` using `Pipeline([StandardScaler, Ridge])` inside `GridSearchCV(..., cv=TimeSeriesSplit)` and prove invariance under $1000\times$ unit rescaling.
4. **"Forecasting in the Fog" Controlled Audit:** Run `run_vintage_vs_revised_audit()` across **39 identical ALFRED origins (2016–2025)** against the **fixed `2025-12-01` INDPRO target**, quantifying both the OOS error shift and the standardized $|\hat{\beta}_j|$ weight shift (echoing Agyekum & Obese 2026).
5. **Part II Continuity:** Export `data/retained_w07_benchmark.csv` for direct apples-to-apples reuse in **Workshop 08 (LightGBM)**, **Workshop 09 (Conformal Intervals)**, and **Workshops 10–11 (PyTorch)**.

---

## 📁 Repository Structure

```
workshop_07_real_time_data/
├── README.md                          <- This briefing document
├── hints.py                           <- Progressive 3-level hint CLI (8 problems x 3 levels)
├── data/
│   ├── alfred_indpro_vintages.csv     <- US Industrial Production ALFRED vintages (45 vintages)
│   ├── alfred_payems_vintages.csv     <- US Nonfarm Payrolls ALFRED vintages (45 vintages)
│   ├── alfred_cpiaucsl_vintages.csv   <- US Headline CPI ALFRED vintages (45 vintages)
│   └── alfred_gdpc1_vintages.csv      <- US Real GDP ALFRED snapshot vintages (5 vintages)
├── student/
│   ├── hints.py                       <- Copy of hint CLI accessible from student/
│   └── workshop_07.ipynb              <- Student assignment notebook to complete
└── tests/
    ├── nb_loader.py                   <- Notebook AST function extractor
    └── test_workshop_07.py            <- Concept-first autograding suite (100 pts)
```

---

## 💡 Progressive Hints

Every coding function and practical question has **3 progressive hint levels** (concept nudge → API pointer → near-complete skeleton):

```bash
python workshop_07_real_time_data/hints.py --list
python workshop_07_real_time_data/hints.py --task fit_time_aware_ridge --level 1
```

---

## 🧪 Autograding & Local Testing

```bash
# Install Workshop 07 dependencies (includes scikit-learn):
pip install -e ".[w07]"

# Run the concept-first autograding suite:
pytest workshop_07_real_time_data/tests/test_workshop_07.py -v
# Or via Makefile:
make test-07
```

### Test Breakdown (100 Points Total)
- **Test 1 (15 pts):** `test_01_asof_admissibility_and_revision_leakage` — $v \le T, t < T$ slicing + future-vintage mutation proof.
- **Test 2 (15 pts):** `test_02_causal_features_and_future_perturbation` — Causal `lag1`, `lag2`, `roll3` + future-row perturbation proof.
- **Test 3 (15 pts):** `test_03_ragged_edge_rolling_distortion` — Ragged-edge unpublished month count & rolling-mean distortion on `2020-04-01`.
- **Test 4 (20 pts):** `test_04_ridge_scale_invariance_and_tscv` — Chronological `Pipeline(StandardScaler, Ridge)` + $1000\times$ scale-invariance proof.
- **Test 5 (25 pts):** `test_05_vintage_vs_revised_controlled_audit` — 39-origin controlled vintage vs. revised audit (full-sample & calm ex-2020) + standardized $|\hat{\beta}_j|$ comparison.
- **Test 6 (10 pts):** `test_06_answers_to_practical_questions` — Substantive answers to the 3 verbatim Lesson 07 syllabus practical questions.

---

## ⚖️ Rules & Policies
- **Strict Python Only:** Zero R code or packages. Everything is implemented in `pandas`, `numpy`, `scikit-learn`, and `matplotlib`.
- **Zero Leakage:** Never filter ALFRED data on `observation_date` alone without `vintage_date <= origin`, and never fit `StandardScaler` outside the chronological `Pipeline`.
