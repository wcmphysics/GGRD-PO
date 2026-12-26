# GGRD-PO Full Pipeline Implementation Plan (Agent Execution Specification)

## Goal Description

Implement the complete end-to-end **GGRD-PO** (Wafer Property Prediction & Process Sequence Optimization) pipeline across its three phases—**Exploration**, **Modeling**, and **Process Optimization**—while strictly enforcing all coding, modularity, configuration, and cross-validation rules in [AGENTS.md](file:///d:/git/GGRD-PO/AGENTS.md) and [stacking-regression-cv-spec.en.md](file:///d:/git/GGRD-PO/doc/stacking-regression-cv-spec.en.md).

Currently, the repository contains the pseudo-data generator ([pseudo_data.py](file:///d:/git/GGRD-PO/src/utility/pseudo_data.py), [pseudo_data_schema.py](file:///d:/git/GGRD-PO/src/config/pseudo_data_schema.py), [pseudo_data_config.yaml](file:///d:/git/GGRD-PO/src/config/pseudo_data_config.yaml), and [test_pseudo_data.py](file:///d:/git/GGRD-PO/src/test/test_pseudo_data.py)). This plan specifies the step-by-step implementation of the remaining pipeline modules so that AI coding agents can implement each milestone without ambiguity or architectural drift.

---

## User Review Required

> [!IMPORTANT]
> **Resolution of the Inactive-Step (`0` / `'none'`) vs. True Missing Data (`NaN`) Concern**
>
> In variable-length wafer sequences, there are **two fundamentally different reasons** a value is absent in a wide table:
> 1. **True Missing Sensor Data (Active Step Dropout)**: Step $k$ physically occurred (e.g., `deposition` at step 1), so its temperature physically affected wafer stress, **but** the sensor value was dropped at `missing_parameter_rate = 0.05`.
>    - **Why filling with `0` is harmful here**: Filling an active deposition's missing temperature (`100..1000 °C`) with `0` tells linear (`Ridge`, `SVR`) and tree models that the process ran at `0 °C`, severely biasing learned slopes and splits.
>    - **Solution**: Keep true missing values on active steps as `np.nan` during pivoting, add a binary missingness indicator (`step_{k}_{param}_is_missing`), and **impute them inside each CV training fold** using the training fold's **active-step median** (computed only across active occurrences of that operation in `X_train`).
> 2. **Structural Absence (Inactive Step $k > n_{\text{steps}}$ or Inapplicable Parameter like `thickness` on a `treatment` step)**:
>    - **Why string `'none'` is safe for categoricals**: The literal string `"none"` (not `np.nan`) is passed to `OneHotEncoder(handle_unknown="ignore", sparse_output=False)` inside the fold preprocessor. It produces finite `0.0`/`1.0` binary columns with **zero `NaN`s**, so every estimator can train without error.
>    - **How numeric slots on inactive steps are handled without distorting active distributions**:
>      - During fold preprocessing, active-step statistics (`median`, `mean`, `std`) are fitted **exclusively on active rows** where that parameter applies.
>      - Active missing values are imputed with the active median.
>      - For linear/kernel models (`Ridge`, `SVR`), active values are standardized using the active `mean`/`std`, and **inactive slots are then set to `0.0`**. Because `0.0` in standardized space corresponds to zero deviation and the step's one-hot operation indicators (`step_{k}_operation_deposition = 0`, `step_{k}_operation_treatment = 0`) capture the baseline offset, inactive steps contribute **zero** to the linear predictor and do not skew `StandardScaler`.
>      - For tree models (`RandomForest`, `ExtraTrees`, `HistGradientBoosting`) and physics interaction features ($T_k \cdot d_k$ and $t_k \cdot T_k$), inactive numeric slots and inactive interaction products are set to `0.0` after active-step imputation, matching the exact physics ($\text{contribution} = 0$ when a step does not occur) while `step_{k}_is_active` and operation indicators allow trees to partition active vs. inactive steps cleanly.

---

## Guardrails & Mandatory Rules for Implementing Agents

> [!CAUTION]
> Every agent implementing a milestone in this plan **MUST** obey these rules from [AGENTS.md](file:///d:/git/GGRD-PO/AGENTS.md):
> 1. **Python Interpreter**: Run Python and pytest **only** via `.\.venv\Scripts\python.exe` from the repository root (`d:\git\GGRD-PO`).
> 2. **Headless Plotting**: Always use the non-interactive Matplotlib backend (`matplotlib.use("Agg")`) when `--headless` is set (and never call `plt.show()` in automated runs) so tests and CLI runs never hang.
> 3. **Line Length & Complexity**:
>    - Maximum line length: **$\le 120$ characters**.
>    - Cyclomatic complexity: **$\le 10$ per function**. Split complex logic into `_`-prefixed single-responsibility helpers.
>    - Every function must have complete **type hints** and a concise **docstring**.
>    - Any function with **$> 30$ coding lines** must include 1–2 lines of block comments describing each logical block.
>    - Every public function must accept **$\le 6$ arguments** (bundle extra arguments into dataclasses or Pydantic config objects; `_`-prefixed helpers are exempt).
>    - Variable/function names must be explicit and full (e.g. `learning_rate`, `outer_fold_index`; no abbreviations like `lr`, and no identifier $> 30$ characters).
> 4. **Single Source of Truth in Config (`src/config/config.yaml`)**:
>    - All Pydantic models must set `model_config = ConfigDict(extra="forbid")` and define **zero field default values**.
>    - Never hardcode default hyperparameters or fallback values in Python functions.
>    - Never re-cast schema-validated types (`int()`, `float()`, `bool()`, `str()`) or repeat static checks already validated by Pydantic.
> 5. **Fail Loudly with Diagnostic Context**:
>    - Every raised exception must specify **what failed, which value caused it, and what was expected**. Never silently ignore or fall back on unexpected inputs.

---

## End-to-End Architecture & Data Flow

```mermaid
flowchart TD
    subgraph Phase1["Phase 1: Exploration"]
        CFG["src/config/config.yaml<br/>src/config/pipeline_schema.py"] --> LOAD["Generate or Load Long CSV<br/>src/utility/pseudo_data.py"]
        LOAD --> WIDE["Stateless Long-to-Wide Pivot<br/>src/dataset/wide_table.py"]
        WIDE --> FEAT["Stateless Feature Engineering<br/>src/feature/engineering.py"]
        FEAT --> EDA["Exploration Summary & Plots<br/>src/visual/plots.py"]
    end

    subgraph Phase2["Phase 2: Modeling (Repeated Nested GroupKFold)"]
        FEAT --> SPLIT["Preflight GroupKFold Plans<br/>src/trainer/group_splitting.py"]
        SPLIT --> CV["Outer & Inner GroupKFold Loop<br/>src/trainer/stacking_trainer.py"]
        CV --> PREP["Fold-Safe Stateful Preprocessor<br/>src/feature/preprocessor.py"]
        PREP --> BASE["Base Models (Ridge, RF, ET, HGBR, SVR)<br/>src/model/base_models.py"]
        BASE --> META["Constrained Simplex Ridge Meta-Model<br/>src/model/meta_model.py"]
        META --> METRICS["Metrics, Paired Deltas & Uncertainty<br/>src/trainer/evaluation.py"]
        METRICS --> FINAL["Refit Final Stack on All Labeled Data<br/>Save to output/models/"]
        FINAL --> FI["Permutation Feature Importance<br/>src/analysis/feature_importance.py"]
        FINAL --> INF["Inference Entrypoint<br/>src/inference/predictor.py"]
    end

    subgraph Phase3["Phase 3: Process Optimization"]
        INF --> OBJ["Composite Objective & Physics Penalty<br/>src/optimize/objective.py"]
        OBJ --> OPT["Fixed & Free Sequence Search (Ax / SciPy)<br/>src/optimize/optimizer.py"]
        OPT --> REL["Optimization Reliability & Plots<br/>src/analysis/reliability.py & src/visual/plots.py"]
    end
```

---

## Proposed Changes by Milestone & Component

### Milestone 1: Dependencies & Unified Pipeline Configuration (`src/config/`)

#### 1.1 Environment Packages
Install `matplotlib`, `seaborn`, and `ax-platform` (which includes `botorch`) into `.venv`:
```powershell
.\.venv\Scripts\python.exe -m pip install matplotlib seaborn ax-platform
```

#### [NEW] [config.yaml](file:///d:/git/GGRD-PO/src/config/config.yaml)
Primary pipeline configuration file serving as the single source of truth for all three phases:
- `pipeline`: `random_seed: 42`, `data_source: "generate"` (`"generate"` or `"csv"`), `raw_data_path: "data/pseudo_data.csv"`, `pseudo_data_config_path: "src/config/pseudo_data_config.yaml"`, `output_dir: "output"`, `n_max_steps: 4`, `target_parameter: "stress"`.
- `feature_engineering`: `enable_sequence_summaries: true`, `enable_step_interactions: true`, `categorical_fill_token: "none"`.
- `cross_validation`: `outer_folds: 5`, `inner_folds: 5`, `outer_repeats: 5`, `mape_min_abs_y: 0.0`, `search_folds: 3`.
- `base_models`: ordered list of 5 named configurations (`ridge`, `random_forest`, `extra_trees`, `hist_gradient_boosting`, `svr`), each specifying `name`, `estimator_type`, `scale_numeric`, `hyperparameters`, `enable_search`, and `search_grid`.
- `meta_model`: `alpha: 1.0`, `non_negative: true`, `sum_to_one: true`, `fit_intercept: false`, `solver_max_iter: 1000`, `solver_ftol: 1.0e-12`.
- `analysis`: `permutation_repeats: 10`, `top_features_count: 15`.
- `optimization`:
  - `mode: "free"` (`"fixed"` or `"free"`), `backend: "ax"` (`"ax"` or `"scipy"`), `target_stress: 0.25`, `n_step_search: 4`, `n_trials: 40`, `scipy_maxiter: 50`, `scipy_popsize: 15`.
  - `weights`: `target_error_weight: 1.0`, `process_cost_weight: 0.05`, `physics_penalty_weight: 10.0`.
  - `cost_factors`: `active_step_cost: 0.2`, `time_cost_per_second: 0.0005`, `temperature_cost_per_degree: 0.0002`, `vacuum_break_cost: 0.1`.
  - `constraints`: `min_depositions: 1`, `max_treatments: 2`, `require_contiguous_steps: true`.
  - `pinned_steps`: dictionary mapping slot indices (`1..4`) to pinned attributes when `mode == "fixed"` (e.g., `1: {operation: "deposition", material: "TiN"}`).

#### [NEW] [pipeline_schema.py](file:///d:/git/GGRD-PO/src/config/pipeline_schema.py)
Pydantic v2 schema models (`ConfigDict(extra="forbid")`, no field defaults) validating `src/config/config.yaml`:
- `PipelineSettingsConfig`, `FeatureEngineeringConfig`, `CrossValidationConfig`, `BaseModelConfig`, `MetaModelConfig`, `AnalysisConfig`, `OptimizationWeightsConfig`, `OptimizationCostFactorsConfig`, `OptimizationConstraintsConfig`, `PinnedStepConfig`, `OptimizationConfig`, and top-level `MasterPipelineConfig`.
- `load_pipeline_config(config_path: Path | str) -> MasterPipelineConfig`.
- Cross-field validators ensuring:
  - `outer_folds >= 2`, `inner_folds >= 2`, `outer_repeats >= 1`, `search_folds >= 2`, `mape_min_abs_y >= 0.0`.
  - At least 2 distinct `base_models` with unique `name`s and valid `estimator_type` in `{"ridge", "random_forest", "extra_trees", "hist_gradient_boosting", "svr"}`.
  - `n_step_search <= n_max_steps` and pinned step indices in `1..n_step_search`.

#### [MODIFY] [__init__.py](file:///d:/git/GGRD-PO/src/config/__init__.py)
Export `MasterPipelineConfig` and `load_pipeline_config` alongside `PseudoDataConfig` and `load_pseudo_data_config`.

---

### Milestone 2: Dataset Transformation & Leakage-Free Feature Engineering (`src/dataset/`, `src/feature/`)

#### [NEW] [wide_table.py](file:///d:/git/GGRD-PO/src/dataset/wide_table.py)
Transforms the long table (`group`, `wafer_id`, `step`, `operation`, `parameter`, `value`) into an aligned wafer-level dataset container `WaferDataset`:
```python
@dataclass(frozen=True)
class WaferDataset:
    """Aligned wafer-level feature table, target vector, group labels, and row positions."""
    features: pd.DataFrame
    target: np.ndarray
    groups: np.ndarray
    wafer_ids: np.ndarray
    row_positions: np.ndarray
    step_columns: list[str]
```
**Exact Procedure in `build_wide_wafer_dataset(long_df: pd.DataFrame, n_max_steps: int, target_parameter: str, categorical_fill_token: str) -> WaferDataset`**:
1. Validate required columns `{"group", "wafer_id", "step", "operation", "parameter", "value"}` and non-empty DataFrame.
2. Group by `wafer_id` preserving input appearance order. Verify each `wafer_id` belongs to a single non-null `group`.
3. For each wafer:
   - Identify the maximum `step` number $S_{\max}$. Verify that at $S_{\max}$, `operation == "measurement"` and `parameter == target_parameter`, with a single finite float value $y$.
   - Verify no `measurement` operations appear at `step < S_{\max}`, and $S_{\max} - 1 \le n_{\text{max\_steps}}$.
   - For each process slot $k \in \{1, \dots, n_{\text{max\_steps}}\}$:
     - If $k < S_{\max}$ (active process step):
       - `step_{k}_is_active = 1.0`
       - `step_{k}_operation` = `"deposition"` or `"treatment"`
       - If `"deposition"`: extract `material` and `recipe` (must be present), and numeric `time`, `temperature`, `thickness` (if omitted in long table, set `np.nan` and set `step_{k}_{param}_is_missing = 1.0`, else `0.0`).
       - If `"treatment"`: set `step_{k}_material = categorical_fill_token` (`"none"`), extract `recipe`, and numeric `time`, `temperature` (if omitted, set `np.nan` and `step_{k}_{param}_is_missing = 1.0`), and set `step_{k}_thickness = np.nan` with `step_{k}_thickness_is_missing = 0.0` (since thickness is structurally inapplicable to treatment, not a dropped sensor).
       - For `transition`: if $k < S_{\max} - 1$, extract `step_{k}_vacuum_break` (`0.0` or `1.0`). If $k == S_{\max} - 1$ (the transition immediately before measurement), omit/zero it because it is constant `1` across all wafers per [data_example.md](file:///d:/git/GGRD-PO/doc/data_example.md).
     - If $k \ge S_{\max}$ (inactive step slot):
       - `step_{k}_is_active = 0.0`
       - `step_{k}_operation = categorical_fill_token` (`"none"`)
       - `step_{k}_material = categorical_fill_token` (`"none"`)
       - `step_{k}_recipe = categorical_fill_token` (`"none"`)
       - `step_{k}_time = np.nan`, `step_{k}_temperature = np.nan`, `step_{k}_thickness = np.nan`
       - All `step_{k}_{param}_is_missing = 0.0`
       - `step_{k}_vacuum_break = 0.0`
4. Implement `take_positions(dataset: WaferDataset, positions: np.ndarray) -> WaferDataset` using `.iloc[positions]` and integer array slicing while carrying original `row_positions` for CV auditing.

#### [NEW] [engineering.py](file:///d:/git/GGRD-PO/src/feature/engineering.py)
Stateless row-wise structural feature extraction (`compute_structural_features`) for Phase 1 Exploration and inside the fold preprocessor:
- **Leakage Prevention Rule**: Because `step_{k}_temperature`, `time`, or `thickness` can be `NaN` on active steps due to sensor dropout (`missing_parameter_rate`), any feature combining numeric step parameters (`step_{k}_dep_temp_x_thickness`, `step_{k}_trt_time_x_temp`, `sum_dep_temp_x_thickness`, `sum_trt_time_x_temp`, `total_thickness`, `total_process_time`) **must** be computed inside `FoldSafeWaferPreprocessor.transform()` **after** active-step missing values have been imputed with the training fold's active medians.

#### [NEW] [preprocessor.py](file:///d:/git/GGRD-PO/src/feature/preprocessor.py)
A scikit-learn `BaseEstimator, TransformerMixin` class `FoldSafeWaferPreprocessor` fitted **strictly inside each permitted training split** (`inner_train`, `outer_train`, or full deployment data):
1. **`fit(X, y=None)`**:
   - For each step $k \in \{1, \dots, n_{\text{max\_steps}}\}$:
     - Identify active rows (`X[f"step_{k}_is_active"] == 1.0`) and active deposition rows (`X[f"step_{k}_operation"] == "deposition"`).
     - Compute the training median (and mean/std when `scale_numeric=True`) of `time` and `temperature` over active rows, and `thickness` over active deposition rows. If a step slot has zero active occurrences in a tiny fold, fall back to the pooled active-step median/mean/std across all steps in `X`.
   - Fit `OneHotEncoder(handle_unknown="ignore", sparse_output=False)` on the categorical columns (`step_{k}_operation`, `step_{k}_material`, `step_{k}_recipe`).
   - Fit `StandardScaler` (when `scale_numeric=True` for `Ridge` and `SVR`) on the engineered summary & interaction columns.
2. **`transform(X)`**:
   - For each step $k$:
     - On active steps where `time` or `temperature` is `NaN` (or `thickness` is `NaN` on an active deposition), fill with the learned active-step median from `fit()`.
     - Compute step physics interaction features:
       - `step_{k}_dep_temp_x_thickness`: $T_k \cdot d_k$ when `operation == "deposition"`, else `0.0`.
       - `step_{k}_trt_time_x_temp`: $t_k \cdot T_k$ when `operation == "treatment"`, else `0.0`.
     - If `scale_numeric=True`, standardize active numeric values using the learned active mean and std, then set inactive/inapplicable numeric slots to `0.0`. If `scale_numeric=False` (tree models), set inactive/inapplicable numeric slots directly to `0.0`.
   - Compute sequence-level summary features (`n_active_steps`, `n_depositions`, `n_treatments`, `n_vacuum_breaks`, `sum_dep_temp_x_thickness`, `sum_trt_time_x_temp`, `total_thickness`, `total_process_time`).
   - Concatenate one-hot encoded categorical features, missingness indicators, step numeric features, step interactions, and sequence summaries into a deterministic column schema (`feature_names_out_`), verifying `np.all(np.isfinite(X_transformed))`.

---

### Milestone 3: Base Models & Constrained Meta-Model (`src/model/`)

#### [NEW] [base_models.py](file:///d:/git/GGRD-PO/src/model/base_models.py)
Uniform factory `build_base_pipeline(model_config: BaseModelConfig, feat_config: FeatureEngineeringConfig, n_max_steps: int, seed: int) -> Pipeline`:
- Returns a scikit-learn `Pipeline([("preprocessor", FoldSafeWaferPreprocessor(...)), ("regressor", estimator)])`.
- Supported estimators:
  - `"ridge"`: `Ridge(alpha=..., random_state=seed)` with `scale_numeric=True`.
  - `"svr"`: `SVR(C=..., epsilon=..., kernel=...)` with `scale_numeric=True`.
  - `"random_forest"`: `RandomForestRegressor(n_estimators=..., max_depth=..., min_samples_leaf=..., random_state=seed, n_jobs=1)` with `scale_numeric=False`.
  - `"extra_trees"`: `ExtraTreesRegressor(n_estimators=..., max_depth=..., min_samples_leaf=..., random_state=seed, n_jobs=1)` with `scale_numeric=False`.
  - `"hist_gradient_boosting"`: `HistGradientBoostingRegressor(max_iter=..., learning_rate=..., max_leaf_nodes=..., min_samples_leaf=..., random_state=seed, early_stopping=False)` with `scale_numeric=False` (note: `early_stopping=False` is mandatory per CV Spec §4.1 so row-wise internal validation splits never break group isolation).

#### [NEW] [meta_model.py](file:///d:/git/GGRD-PO/src/model/meta_model.py)
Implements `ConstrainedRidgeMetaRegressor(BaseEstimator, RegressorMixin)` adhering to [AGENTS.md](file:///d:/git/GGRD-PO/AGENTS.md) ("with constrained weight (like positive, sum to 1, no bias for ridge regression) to constrain its extrapolation"):
- Solves the convex quadratic program over weight vector $w \in \mathbb{R}^M$ (and optional intercept $b$ if `fit_intercept=True`, though `fit_intercept=False` in config):
  $$\min_{w} \|Z_{\text{oof}} w - y\|_2^2 + \alpha \|w\|_2^2$$
  subject to:
  - $w_j \ge 0$ for all $j \in \{1, \dots, M\}$ when `non_negative=True`
  - $\sum_{j=1}^M w_j = 1$ when `sum_to_one=True`
- Uses `scipy.optimize.minimize(..., method="SLSQP", jac=..., bounds=..., constraints=...)` with analytical gradient $2 Z_{\text{oof}}^\top (Z_{\text{oof}} w - y) + 2 \alpha w$, initialized at uniform weights $w_0 = \frac{1}{M} \mathbf{1}$.
- Validates solver convergence (`result.success`), non-negativity within numerical tolerance, and $\sum w_j = 1$, storing `coef_` and `intercept_`.

---

### Milestone 4: Repeated Nested GroupKFold & Evaluation Engine (`src/trainer/`, `src/inference/`)

Implements [doc/stacking-regression-cv-spec.en.md](file:///d:/git/GGRD-PO/doc/stacking-regression-cv-spec.en.md) §1–§8 verbatim:

#### [NEW] [group_splitting.py](file:///d:/git/GGRD-PO/src/trainer/group_splitting.py)
- `build_group_plan(features: pd.DataFrame, groups: np.ndarray, n_splits: int, seed: int) -> list[tuple[np.ndarray, np.ndarray]]`:
  - Validates 1D non-missing `groups` aligned with `features`, checks `n_distinct_groups >= n_splits`, and runs `GroupKFold(n_splits=n_splits, shuffle=True, random_state=seed)`.
- `preflight_all_group_plans(dataset: WaferDataset, cv_config: CrossValidationConfig, base_models: list[BaseModelConfig], root_seed: int) -> tuple[list[OuterRepeatPlan], FitContext]`:
  - Deterministically derives seeds from `np.random.SeedSequence(root_seed)` for every outer repeat, every inner fold plan, the final OOF plan, and every base hyperparameter search split.
  - Precomputes and validates **all** outer, inner, final, and hyperparameter-search group splits **before any model is fitted**.
  - Asserts group disjointness (`set(train_groups).isdisjoint(set(holdout_groups))`), exact once-coverage of every row and group per plan, and minimum group/row counts for `search_folds`. Raises a descriptive `ValueError` naming the repeat, fold, and observed group count if infeasible.
  - Counts and records the number of distinct outer partitions ignoring fold order.

#### [NEW] [stacking_trainer.py](file:///d:/git/GGRD-PO/src/trainer/stacking_trainer.py)
- `fit_fresh_base(base_config: BaseModelConfig, train_subset: WaferDataset, fit_context: FitContext, fold_tag: str) -> tuple[Pipeline, SearchLogRecord | None]`:
  - Clones/constructs a fresh base pipeline.
  - If `base_config.enable_search` is `True`, builds group-disjoint local splits via `build_group_plan(..., n_splits=search_folds, seed=search_seed)` on `train_subset` and runs `GridSearchCV(..., scoring="neg_mean_absolute_error", refit=True, error_score="raise", n_jobs=1)`, recording `SearchLogRecord`.
  - Otherwise fits the pipeline directly on `(train_subset.features, train_subset.target)`.
- `fit_stack(train_data: WaferDataset, config: MasterPipelineConfig, fit_context: FitContext) -> FittedStack`:
  - Allocates `oof_matrix = np.full((len(train_data.features), n_base), np.nan)` and `write_count = np.zeros_like(oof_matrix, dtype=int)`.
  - Loops over `fit_context.inner_plan`: slices `inner_train` and `inner_holdout` via `take_positions` (preserving local-to-subset indexing so outer test rows can never leak), asserts disjoint groups, fits each fresh base pipeline on `inner_train`, predicts `inner_holdout.features`, validates finiteness, and writes to `oof_matrix[holdout_idx, base_col]`, incrementing `write_count`.
  - Asserts `np.all(write_count == 1)` and `np.all(np.isfinite(oof_matrix))`.
  - Fits `ConstrainedRidgeMetaRegressor` on `(oof_matrix, train_data.target)`.
  - Refits each base pipeline from scratch on all of `train_data`.
  - Returns `FittedStack` containing ordered refitted base pipelines, fitted meta regressor, base model names, input column schema, OOF matrix, and search logs.

#### [NEW] [evaluation.py](file:///d:/git/GGRD-PO/src/trainer/evaluation.py)
- Runs all outer repeats and folds (`run_nested_cv_evaluation`), collecting predictions for `base:<name>`, `equal_mean`, and `stack` using the shared prediction path (`predict_base_matrix`, `predict_meta`, `predict_stack`).
- Verifies complete row and group coverage in each repeat.
- Computes per-repeat metrics on the full repeat's test predictions:
  - `MAE = np.mean(np.abs(errors))`
  - `RMSE = np.sqrt(np.mean(errors ** 2))` (computed across all test rows in the repeat, never averaging fold RMSEs)
  - `MAPE (%)` over shared eligibility mask `np.abs(y_true) > mape_min_abs_y` (`None` if 0 rows qualify; records `n_mape_eligible` and `n_mape_excluded`).
- Computes across-repeat summaries (`mean` and sample standard deviation `ddof=1`, returning `None` when `n_valid_repeats <= 1`).
- Computes paired deltas per repeat: `delta = metric(baseline) - metric(stack)` for `equal_mean` and every `base:<name>`, plus `mean_delta`, `sample_sd_delta`, and `n_positive`.
- Exports all required artifacts from CV Spec §8 to `output/evaluation/`:
  - `run_manifest.json` & `split_membership.csv`
  - `outer_predictions.csv`
  - `per_repeat_metrics.csv`
  - `metric_summary.csv`
  - `paired_comparisons.csv` & `paired_summary.csv`
  - `search_logs.csv`

#### [NEW] [predictor.py](file:///d:/git/GGRD-PO/src/inference/predictor.py)
- Shared inference functions required by CV Spec §4 & §7:
  - `predict_base_matrix(fitted_stack: FittedStack, features: pd.DataFrame) -> np.ndarray`
  - `predict_meta(fitted_stack: FittedStack, base_matrix: np.ndarray) -> np.ndarray`
  - `predict_stack(fitted_stack: FittedStack, features: pd.DataFrame) -> np.ndarray`
  - `save_deployment_stack(fitted_stack: FittedStack, output_dir: Path) -> Path`
  - `load_deployment_stack(package_path: Path) -> FittedStack`

---

### Milestone 5: Feature Importance, Process Optimization & Visualizations (`src/analysis/`, `src/optimize/`, `src/visual/`)

#### [NEW] [feature_importance.py](file:///d:/git/GGRD-PO/src/analysis/feature_importance.py)
- `compute_wafer_feature_importance(fitted_stack: FittedStack, dataset: WaferDataset, n_repeats: int, seed: int) -> pd.DataFrame`:
  - Computes permutation importance on the wide-table wafer features with respect to `predict_stack` MAE, plus extracts the learned meta-model weights `coef_` for each base model.
  - Saves `output/analysis/feature_importance.csv` and `output/analysis/meta_weights.csv`.

#### [NEW] [objective.py](file:///d:/git/GGRD-PO/src/optimize/objective.py)
- Defines `CandidateStep` and `CandidateSequence` (up to `n_step_search` slots) and converts a candidate sequence directly into a 1-row wide-table `pd.DataFrame` matching `WaferDataset.features` schema.
- Computes the scalar composite objective to **minimize**:
  $$\mathcal{L}(\text{seq}) = w_{\text{target}} \left(\hat{y}(\text{seq}) - y_{\text{target}}\right)^2 + w_{\text{cost}} C_{\text{process}}(\text{seq}) + w_{\text{penalty}} P_{\text{physics}}(\text{seq})$$
  where:
  - $\hat{y}(\text{seq}) = \text{predict\_stack}(\text{fitted\_stack}, X_{\text{seq}})[0]$
  - $C_{\text{process}}(\text{seq}) = \sum_{k \text{ active}} \left(c_{\text{step}} + c_{\text{time}} t_k + c_{\text{temp}} T_k + c_{\text{vb}} \text{vb}_k\right)$
  - $P_{\text{physics}}(\text{seq})$ adds explicit penalty terms when:
    1. Total active depositions $< \text{min\_depositions}$ (penalty proportional to shortfall).
    2. Total active treatments $> \text{max\_treatments}$ (penalty proportional to excess).
    3. Any active step has an invalid `(material, recipe)` or `(treatment_type, recipe)` combination.
    4. Active steps are non-contiguous when `require_contiguous_steps=True` (e.g. step 1 is `"none"` while step 2 is active).
    5. Any numeric parameter lies outside the configured physical min/max bounds.

#### [NEW] [optimizer.py](file:///d:/git/GGRD-PO/src/optimize/optimizer.py)
- Supports both **Fixed Mode** (`mode: "fixed"`, locking any step/field specified in `config.optimization.pinned_steps`) and **Free Mode** (`mode: "free"`, optimizing all step operations, materials, recipes, numeric parameters, and vacuum breaks across `1..n_step_search`).
- Supports two configurable backends:
  - `"ax"`: Uses `ax.service.ax_client.AxClient` (Bayesian optimization with BoTorch/GPEI under the hood) over the unpinned continuous and categorical parameters, recording trial history and best sequence.
  - `"scipy"`: Uses `scipy.optimize.differential_evolution` with deterministic seed over a bounded vector encoding of the unpinned parameters, decoding categorical indices to valid domain values at each evaluation.
- Saves `output/optimization/optimization_history.csv` and `output/optimization/best_sequence_summary.json`.

#### [NEW] [reliability.py](file:///d:/git/GGRD-PO/src/analysis/reliability.py)
- Evaluates the optimized candidate sequence across all constituent base models (`predict_base_matrix`) to report base-model spread (ensemble std and min/max prediction range across base models at the optimum) alongside the objective breakdown (`target_squared_error`, `process_cost`, `physics_penalty`).

#### [NEW] [plots.py](file:///d:/git/GGRD-PO/src/visual/plots.py)
Generates and saves high-resolution PNG figures into `output/figures/` (using `matplotlib.use("Agg")` so no window ever blocks execution):
1. `exploration_stress_distribution.png`: histogram + KDE and group-level spread of wafer stress and step counts.
2. `modeling_candidate_comparison.png`: outer CV MAE/RMSE comparison across `stack`, `equal_mean`, and each `base:<name>`, plus paired delta distribution.
3. `modeling_parity_plot.png`: outer CV out-of-fold parity plot (`y_true` vs. `y_pred`) for `stack`.
4. `modeling_meta_weights_and_importance.png`: two-panel bar chart of constrained meta-model weights ($\sum w_j = 1, w_j \ge 0$) and top permutation feature importances.
5. `optimization_convergence.png`: best objective value vs. trial iteration and breakdown of the optimal wafer sequence.

#### [MODIFY] [main.py](file:///d:/git/GGRD-PO/src/main.py)
- Upgrade `main.py` to orchestrate the full 3-phase pipeline when given `--config src/config/config.yaml` while preserving support for pseudo-data generation when given a pseudo-data config or `--generate-only`:
  - Phase 1 (Exploration): Load/generate long data $\rightarrow$ build `WaferDataset` wide table $\rightarrow$ save exploration plots.
  - Phase 2 (Modeling): Preflight nested `GroupKFold` plans $\rightarrow$ run outer/inner CV evaluation $\rightarrow$ refit deployment stack on all data $\rightarrow$ run permutation feature importance $\rightarrow$ save evaluation tables, model package, and modeling figures.
  - Phase 3 (Process Optimization): Reload saved stack $\rightarrow$ run Fixed or Free mode process optimization $\rightarrow$ evaluate ensemble reliability $\rightarrow$ save optimization summary and convergence figure.

---

## Verification Plan

### Automated Tests (`src/test/`)

All existing 63 tests in `src/test/test_pseudo_data.py` must continue to pass, and new test modules will verify every acceptance criterion in [doc/stacking-regression-cv-spec.en.md](file:///d:/git/GGRD-PO/doc/stacking-regression-cv-spec.en.md) §9 plus dataset, feature, and optimization invariants:

1. **`src/test/test_dataset_and_features.py`**:
   - Verifies long-to-wide transformation (`WaferDataset`), exclusion of final pre-measurement `vacuum_break`, `"none"` categorical tokens for inactive steps, `np.nan` retention for true missing active parameters, and fold-isolated `FoldSafeWaferPreprocessor` (verifying active-only median imputation, zero `NaN`s in output, and zero leakage from holdout rows).
2. **`src/test/test_stacking_cv.py`** (implements all 8 acceptance tests from CV Spec §9):
   - **Test 1 (Split isolation & feasibility)**: Multiple rows per group; train/holdout group disjointness; exactly-once holdout coverage; fit spy proving outer test groups and inner holdout groups never enter preprocessing or base estimators; mutating a test target changes score but leaves predictions identical; missing group labels or infeasible 5x5 nested CV with 5 total groups raises `ValueError` during preflight before any fit.
   - **Test 2 (Alignment & fresh state)**: Nonconsecutive/duplicate DataFrame index without `row_id` and with `row_id`; local-to-global position mapping; duplicate or missing OOF cell writes fail; fresh estimator instances per fit.
   - **Test 3 (Paired predictions)**: Base predictions `[10, 14, 18]` yield `equal_mean == 14.0`; `stack` and baselines consume the identical base matrix; constrained meta-model weights satisfy $w_j \ge 0$ and $\sum w_j = 1$.
   - **Test 4 (Scoring)**: Uneven fold sizes verifying repeat-level RMSE (`sqrt(mean(e^2))` over all repeat rows, not mean of fold RMSEs); positive delta favors `stack`; `sample_sd` is `None` when `outer_repeats == 1`.
   - **Test 5 (Reproducible split plan)**: Identical split membership and predictions given fixed `root_seed`.
   - **Test 6 (Final fit & reload)**: Final stack builds its own full-data inner OOF matrix, refits all bases on all rows, saves to disk, reloads, and produces identical predictions (`np.allclose`) on unlabeled features.
   - **Test 7 (MAPE edge cases)**: With `y_true = [100, -50, 0, 0.01]`, `y_pred = [110, -40, 3, 1]`, and `mape_min_abs_y = 0.01`, asserts `mape_pct == 15.0`, `n_mape_eligible == 2`, `n_mape_excluded == 2`, MAE/RMSE use all 4 rows, and empty eligibility mask returns `None`.
   - **Test 8 (Search isolation)**: Group disjointness in `search_folds`; mutating inner holdout or outer test targets leaves selected hyperparameters and predictions unchanged; infeasible `search_folds` fails at preflight.
3. **`src/test/test_optimization_and_pipeline.py`**:
   - Verifies composite objective calculation, physics penalty activation (missing deposition, invalid material-recipe pair, non-contiguous steps), Fixed Mode pinning enforcement, Free Mode search space coverage (both `scipy` and `ax` backends), and end-to-end headless execution of `src/main.py`.

### Commands to Run Verification
```powershell
# 1. Run the complete automated test suite
.\.venv\Scripts\python.exe -m pytest src/test/ -v

# 2. Run the full end-to-end pipeline in headless mode
.\.venv\Scripts\python.exe src/main.py --config src/config/config.yaml --headless
```
