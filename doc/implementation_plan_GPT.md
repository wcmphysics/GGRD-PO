# GGRD-PO implementation plan

This plan is the English source for the implementation handoff. Implement a Python CLI, grouped cross-validation, a reloadable regression stack, fixed and free process search, data support diagnostics, and analysis reports. Use the existing pseudo-data for reproducible end-to-end acceptance. Defer Gaussian Process, conformal prediction, and individual wafer prediction intervals.

## 1. Sources, delivery order, and ownership

- [AGENTS.md](../AGENTS.md) defines project goals, responsibilities, and workflow. [The data example](data_example.md) defines the raw long table. [The CV specification](stacking-regression-cv-spec.en.md) defines splitting, OOF predictions, tuning, metrics, and output schemas. This plan adds repository-specific contracts. Use the constrained meta-model in §5 in place of the generic Ridge example in the CV specification.
- `src/main.py` currently runs the generator. Preserve the generator, its YAML, CLI behavior, and tests. The current synthetic acceptance dataset has 100 process groups, 279 wafers, and 4,676 raw records. The generator is not a production predictor.
- A publishes the shared interfaces and settings first. B and C can then proceed separately. D can start with a fake predictor. A owns shared settings and interfaces. E owns CLI integration. Follow the repository workflow for approvals, reviewer subagents for significant code changes, and up to three review rounds. Keep generated CSVs, models, plots, and agent working notes out of commits.

| Work package | Ownership and deliverables | Dependencies and merge gate |
|---|---|---|
| A. Contracts and configuration | `src/config/`, public data and model interfaces, dependency manifest | Publish types, fields, and defaults first. Validate Pydantic error cases. |
| B. Data and features | `src/dataset/`, `src/feature/` | A. Parse long records, verify all missing states, and prove feature parity for history and candidates. |
| C. Modeling and deployment | `src/model/`, `src/trainer/`, `src/inference/` | A. Use fixtures until B is ready. Pass leakage, metric recomputation, and bundle reload tests. |
| D. Search and support | `src/optimize/` and the support module in `src/analysis/` | A. Start with a fake predictor and integrate through B/C public interfaces. Pass fixed/free, pin, and oracle tests. |
| E. Reporting and integration | Feature analysis in `src/analysis/`, `src/visual/`, `src/main.py` | B/C/D. Run the headless workflow on generated data. |

Add type hints and docstrings to new functions. Follow the 120-character limit and the complexity and naming rules in `AGENTS.md`. Use Conventional Commits and split large changes by work package. Coordinate changes to shared YAML, the dependency manifest, and the CLI through their owners.

## 2. Execution and configuration

Preserve `main(["--config", pseudo_yaml, "--headless"]) -> Path`. Add `generate` as an explicit command for the same generator behavior. Run these commands from the repository root. Require `--config` for the new commands and select the schema from the command name.

```powershell
.\.venv\Scripts\python.exe src/main.py generate --config src/config/pseudo_data_config.yaml --headless
.\.venv\Scripts\python.exe src/main.py train --config src/config/config.yaml --headless
.\.venv\Scripts\python.exe src/main.py predict --config src/config/predict_demo.yaml --headless
.\.venv\Scripts\python.exe src/main.py optimize --config src/config/optimize_demo.yaml --headless
```

- `generate` writes the generated CSV. `train` reads the specified CSV, validates it, runs outer evaluation, refits on all labeled rows, and publishes outputs. `predict` and `optimize` load an existing bundle. Resolve configuration paths relative to the repository root. Run integration tests with `--headless`.
- Store defaults in YAML. Use stage-specific Pydantic schemas with required typed fields and rejection of unknown keys. Train needs `data`, `features`, `cv`, `models`, `meta`, `analysis`, and `output`. Predict needs a bundle path, request JSON, and output path. Optimize needs a bundle path, `domain`, `search`, `objective`, `support`, and output location. Report invalid fields with the actual and expected values. Check data-dependent constraints such as group counts at the relevant boundary.
- Use `synthetic_stress_unit` as the synthetic target unit. The supplied default feature capacity is four active process steps, equal to the current generator's `total_steps_max - 1`. Default CV values are five outer folds, five outer repeats, five inner folds, three search folds when enabled, and root seed 42. Search and feature ablation start disabled. Keep numerical and algorithmic defaults in configuration.
- Record the current Python 3.14 environment and pin the validated versions of NumPy, pandas, SciPy, scikit-learn (at least 1.6), joblib, Pydantic 2, PyYAML, Matplotlib, and pytest. The current environment has these packages except Matplotlib. Use CPU for the first release. Select the Agg backend before importing pyplot in headless mode.
- Give each train, predict, and optimize run a new configured output directory. Fail if it already exists. Write artifacts under a temporary sibling directory and publish it only after success. Train evaluation artifacts and the final bundle form one unit. Report the stage, fold, model, or candidate on failure. Ignore output directories in Git.

## 3. Shared process and data contracts

### 3.1. Public types and dependency direction

| Contract | Fields and behavior |
|---|---|
| `ProcessSequence` | Ordered nonempty `steps` of `DepositionStep` or `TreatmentStep`. Separate `vacuum_breaks` has length `len(steps) - 1`. The first bit describes the first-to-second process transition. |
| `DepositionStep` | `operation=deposition`, `material`, `recipe`, `time`, `temperature`, `thickness`. Historical numeric values may be missing. |
| `TreatmentStep` | `operation=treatment`, `recipe`, `time`, `temperature`. A recipe label is opaque. |
| `WaferSample` | `wafer_id`, `group`, `sequence`, and finite `target`. Keep one sample per wafer and all measurements in a group. |
| `TrainingBatch` | Aligned `X`, `y`, `groups`, `wafer_ids`, and original row positions. `take_positions(indices)` slices them together. |
| `build_features(sequences, schema)` | Stateless conversion from `ProcessSequence` to a DataFrame, preserving row order and emitting fixed column names and order. Training, inference, and search share this function. |
| `predict_sequences(bundle, sequences)` | Apply the stored feature schema and fitted pipelines. Return one finite prediction per request in the original stress units and request order. |

Put the process types and long-table adapter in `dataset`. Modeling and search depend on those types. Search enforces candidate completeness and equipment limits separately from the structural validation shared with historical data.

### 3.2. Parse the long table into wafer samples

1. Read the six columns `group,wafer_id,step,operation,parameter,value` as text first to preserve identifiers and valid labels such as `NA`. Parse values by operation and parameter. Reject duplicate `(wafer_id, step, operation, parameter)` keys. Process steps are contiguous one-based integers. Sort by step. A process step has exactly one process operation and may have transition records at the same source step.
2. Each wafer belongs to exactly one group and has exactly one `measurement/stress` record in the step immediately after the process sequence. Use its finite value as `y`. Require one binary `vacuum_break` for each transition between two process steps. Keep the distinction between `0` and `1`. Validate the terminal transition to measurement as `1` and discard it from the sequence before building features.
3. Require applicable structural fields such as material and recipe. An omitted applicable numeric parameter row means a missing historical value. Reject an explicitly supplied value that cannot be parsed as finite. Validate structure and types at ingestion. Check equipment and synthetic search bounds in the search domain. Treatment may be the first operation. Include wafer, step, and parameter in errors. Prediction requests use canonical JSON sequences without measurement rows.
4. Sort wafer samples lexicographically by `wafer_id`. Canonicalize and compare process histories within each group, including missingness. Reject inconsistent histories. Report identical canonical histories across different group IDs in the dataset summary and retain the specified group IDs. The resulting CV estimates performance on held-out group IDs. Identical histories across those IDs affect its interpretation as evaluation on unseen process sequences.

### 3.3. Widen sequences and preserve missing states

Build one feature row per wafer and use the model capacity `N_step` from configuration. Number slots `1..N_step`. For each slot `i`, emit `step_{i}_active`, then `step_{i}_operation`, `step_{i}_material`, `step_{i}_recipe`, and `step_{i}_vacuum_break_after`. Follow those with the `time`, `temperature`, and `thickness` triplets in that order. Each triplet contains the numeric value, `_applicable`, and `_observed`, using the same `step_{i}_` prefix. Emit flags as integer `0` or `1`. All feature names and order follow this layout even if a fold has no rows of some operation or length. Reject sequences that exceed capacity.

Use the following state table. The numeric column is the output of the stateless wide-table builder, before any model preprocessing.

| State | Slot active | Numeric applicable | Numeric observed | Numeric value in wide table |
|---|---:|---:|---:|---|
| Active step with a recorded applicable value | 1 | 1 | 1 | Recorded value |
| Active step with an applicable value missing | 1 | 1 | 0 | `NaN` |
| Active step where the field is inapplicable | 1 | 0 | 0 | `NaN` |
| Step does not exist | 0 | 0 | 0 | `NaN` |

For existing steps, time and temperature apply to both operations. Thickness applies only to deposition. For categorical fields, use the real operation and recipe on active slots, the real material for deposition, and `<not_applicable>` for treatment material. An internal transition is the string `"0"` or `"1"`. An active step without a following process step uses `<not_applicable>` for its outgoing transition. On an inactive slot, fill **all four categorical fields** with `<padding>`. Reserve both sentinel strings and reject them if they occur as source material or recipe labels.

Example with capacity 3 and a two-step history. Step 1 is deposition with missing temperature, and step 2 is treatment. The internal step 1 → 2 transition is `0`. Only a subset of the wide columns is shown.

| Slot | Active | Operation | Material | Recipe | Vacuum break after | Example numeric field | Value | Applicable | Observed |
|---|---:|---|---|---|---|---|---|---:|---:|
| 1 | 1 | `deposition` | `TiN` | `TiN_recipe_v1` | `"0"` | temperature | `NaN` | 1 | 0 |
| 2 | 1 | `treatment` | `<not_applicable>` | `anneal_v1` | `<not_applicable>` | thickness | `NaN` | 0 | 0 |
| 3 | 0 | `<padding>` | `<padding>` | `<padding>` | `<padding>` | time (also temperature and thickness) | `NaN` | 0 | 0 |

The wide-table conversion introduces no fitted values. Each base-model pipeline fits a median imputer per numeric column **using only its allowed training rows**. Each of the three `NaN` states receives that column's training median during transform. If the entire column is missing in that fit, retain it with `keep_empty_features=True` and fill only its missing cells with zero. Preserve recorded values, including zero, and keep all state flags unchanged and unscaled. Fit one-hot encoding on the same training subset with `handle_unknown="ignore"`. Keep the flags even if an unseen sentinel has no learned one-hot column. Fit numeric scaling after imputation for Ridge only. Apply the fitted transformations to holdout or inference rows. [SimpleImputer documentation](https://scikit-learn.org/stable/modules/generated/sklearn.impute.SimpleImputer.html)

**Required training warning.** Before fitting preprocessing, check the numeric columns used by the base pipeline in that fit's allowed training subset. If any column is entirely `NaN`, emit a visible `logging.WARNING` with code `ALL_MISSING_NUMERIC_FEATURES`. Include the base-model name, stage (outer evaluation or final training), applicable repeat and fold identifiers, training row count, and the affected column names. For each affected column, report whether it has applicable rows with no recorded values or has no applicable training rows, for example because the slot is entirely padding. Both cases require the warning. State that the columns are retained and missing cells get zero before any scaling. The fit continues.

Apply the check to every inner OOF fit, each search-training fold, and every full base refit, including final training. For a grid search, log once per base model and search fold when the parameter candidates share the same training rows and numeric columns. Check the winning refit separately on its full training subset. Use only training rows for detection. Applying an already fitted pipeline to holdout or inference rows does not trigger this fit-time warning.

Keep `group`, `wafer_id`, original positions, terminal measurement and transition, simulation ground truth, and future information out of the feature schema. Export `wafer_id` as the CV `row_id`. Support distances use observed values from the canonical sequence, before any model imputation.

## 4. Outer evaluation, OOF stacking, and tuning

Use [CV specification §§1–5](stacking-regression-cv-spec.en.md) as the implementation contract.

1. **Preflight every split.** `build_training_plan(batch, training_config)` creates repeated outer folds, inner folds for each outer fit, final inner folds, and search folds for each enabled base fit. Use shuffled `GroupKFold`. Derive seeds with NumPy `SeedSequence` and fixed integer identities for the stage, repeat, outer fold, inner fold or refit, and base position. Separate final and outer contexts. Derive one estimator seed per base and reuse it across folds. Check group disjointness, exactly-once holdout coverage for every row and group in each complete partition, and feasible group and row counts. Fail with the fit context when infeasible.
2. **Keep indices local.** Outer indices address the full batch. Inner and search indices address the exact subset passed to that splitter. Use `.iloc` or NumPy positions. Map a subset's positions back to original wafer IDs for audit logs. Track OOF writes and require exactly one prediction per training row and base-model column.
3. **Build fresh model pipelines.** The ordered v1 registry is `ridge`, then `random_forest`. Start with YAML values Ridge `alpha=1.0` and RF `n_estimators=100`, `min_samples_leaf=3`, `n_jobs=1`. Create a fresh model and preprocessor for every fit. Additional base models are deferred. These are starting values for the synthetic profile.
4. **Tune only within a base fit's permitted rows.** When enabled, search the entire pipeline using `GridSearchCV` with precomputed grouped splits on that subset, `scoring="neg_mean_absolute_error"`, `refit=True`, and `error_score="raise"`. The search criterion is the unweighted mean of search-fold MAEs. Use `best_estimator_` as the already refitted winner. Freeze the parameter grid and ordering in configuration and keep the first setting among exact ties. V1 uses grid search and fixed iteration counts. Defer early stopping and meta-model tuning. Use Ridge `alpha: [0.1, 1.0, 10.0]` in the small tuning fixture.
5. **Fit one stack.** `fit_stack(batch, config, fit_context)` uses each `inner_train` for the relevant base fits or searches, then predicts `inner_holdout`. Assemble the `(n_train, n_base)` OOF matrix and fit meta on it and the aligned targets. Refit each base using all current training rows, running a fresh search there if enabled. Retain the OOF-trained meta-model.
6. **Score an outer fold.** Call `fit_stack` with `outer_train` alone. Use the resulting refitted bases to compute a single matrix for `outer_test`. The individual bases take one column each. The equal mean averages each row. The stack applies the meta weights to the same matrix. Join test labels only for scoring. Report comparisons without automatically changing the deployment model.
7. **Fit on all labeled rows.** After outer evaluation, use a separate final inner split plan to generate fresh OOF predictions, fit a new meta-model, and fit or search each base on all labeled rows. Save this stack as the deployed model.

Leakage test: on a fixed split with the same seeds, changing an inner holdout target must leave that fit's chosen base parameters and OOF prediction unchanged. Altering an outer test target must leave that outer fold's tuning, fits, and predictions unchanged. Selecting base parameters on all of `outer_train` before inner OOF generation would violate the inner boundary.

## 5. Constrained meta-model, metrics, and deployment

### 5.1. Meta-model

Use the original-scale OOF base predictions `Z` directly. Use zero intercept and no scaling of the meta inputs, so the weight constraint applies to the reported base predictions. Solve with SciPy SLSQP from uniform weights:

```text
minimize   mean((Z @ w - y)**2) + alpha * sum(w**2)
subject to 0 <= w[j] <= 1 and sum(w) == 1
```

Synthetic YAML values are `alpha=0.01`, `max_iterations=500`, `solver_tolerance=1e-9`, and `constraint_tolerance=1e-8`. Provide the analytic gradient. Check solver success, finite weights and objective, feasibility within tolerance, and objective no worse than the feasible initial point within tolerance. Correct only tolerance-level numerical errors by clipping and renormalizing, then revalidate. Report failure with fit context. Test that stack predictions lie within the row-wise minimum and maximum of the base predictions. `Ridge(positive=True)` alone has no sum-to-one constraint. [SciPy SLSQP documentation](https://docs.scipy.org/doc/scipy/reference/optimize.minimize-slsqp.html)

### 5.2. Evaluation artifacts

- Pool the held-out rows within each complete repeat. Report primary MAE, RMSE computed from the pooled squared residuals, and MAPE as a percentage. All candidates use the same `abs(y_true) > mape_min_abs_y` mask. Default cutoff is zero. Report eligible and excluded counts and null MAPE when no rows qualify. MAE and RMSE use all scored rows. See [CV specification §6](stacking-regression-cv-spec.en.md#6-score-and-compare).
- Across repeats, report mean and sample standard deviation. On the same test rows and repeat, record `baseline_metric - stack_metric`, where positive values favor stacking. Include `n_repeats`, `n_valid_repeats`, and `n_positive` in paired summaries. Use null standard deviation for fewer than two valid values and null mean for no valid values. Repeat variability describes split sensitivity.
- Follow [CV specification §8](stacking-regression-cv-spec.en.md#8-required-outputs) for `outer_predictions.csv`, `repeat_metrics.csv`, `metrics_summary.csv`, `paired_deltas.csv`, `paired_summary.csv`, `splits.jsonl`, `manifest.json`, and `search_trials.jsonl` when enabled. Capture data fingerprint, package versions, effective settings, seeds, row/group membership by stage, base parameters, and outer/final meta weights. Use stable ASCII field names, JSON null or blank CSV fields for unavailable values, and strictly valid JSON.

### 5.3. Deployment interface

- Save `bundle.joblib` with the versioned feature names, types and order, effective training settings, target unit, fitted base pipelines and order, final meta weights, source data fingerprint, package versions, and the unfilled support reference from §7. Load only trusted bundles from this project. Preserve the stored feature layout.
- Validate request schemas, process capacity, field types, and finite predictions. Use a JSON array with elements containing `request_id` and `sequence: {steps, vacuum_breaks}`. Return `request_id, predicted_stress, target_unit` in request order. Verify reload predictions against the in-memory bundle using a tolerance of `1e-10`.

## 6. Fixed and free process search

### 6.1. Search domain and candidate validity

- `SearchDomain` defines legal operations, material/recipe pairs, per-parameter bounds, units and optional grid spacing, legal internal transitions, active length, and operation limits. A synthetic adapter projects the catalog and bounds from the generator YAML and subtracts the measurement step from its length bounds. Use integer grid spacing 1 for synthetic numeric settings. The adapter supplies domain settings only and excludes the stress function, coefficients, and labels. A real profile supplies the actual domain and units compatible with the fitted bundle.
- `N_step` is the feature capacity, `N_step_search` is the search cap and must not exceed it, and a pinned `active_count` is an exact active length. Active slots form a contiguous prefix. Canonical sequences contain only active steps. Require the domain's minimum active length. Allow treatment first unless the actual search domain forbids it.
- Fixed mode requires at least one pin. Accept optional `active_count` and one-based slot pins for `active`, `operation`, `material`, `recipe`, applicable numeric settings, and `vacuum_break_after`. Numeric pins must obey bounds and grid spacing. A pin on a process field implies an active, compatible slot. A transition pin is attached to its source slot and requires a following active slot. An explicitly inactive slot requires every subsequent slot to be inactive. Free mode requires empty pins. Both modes use the same engine.
- Candidate values must be complete for all applicable fields, even though historical fields may be missing. Validate structure and enforce all hard constraints before scoring. Fully pinned legal candidates are scored once. Reject conflicting pins or an empty feasible skeleton set before inference.

### 6.2. Search algorithm

1. Enumerate compatible discrete skeletons in stable order, using active length, operations, material/recipe combinations, and inter-process transition bits. Prune partial skeletons when they cannot satisfy the domain or pins. Check numeric pin compatibility on each skeleton. Set synthetic `max_skeletons=50000` and fail explicitly when that bound is exceeded.
2. Sample legal skeletons uniformly with a seeded NumPy generator. For every unpinned numeric field, sample uniformly on its configured grid or continuous interval. Synthetic defaults are `seed=42`, `max_candidates=2048`, `max_attempts=10240`, `batch_size=256`, and `top_k=10`. Deduplicate by a canonical key covering all active operations, values, and internal transitions. Represent grid values by their exact configured lattice points and retain full precision for continuous values. Evaluate a fully pinned feasible request directly.
3. For a fully discrete space with at most `max_candidates` complete candidates, enumerate all in canonical order and return `finite_space_exhausted`. Otherwise stop at the unique candidate budget or draw limit and return `budget_reached` or `attempt_limit`. If fewer than top-k were found, return all scored candidates. Zero feasible candidates is an error.
4. Use `predict_sequences` on the loaded bundle for batched inference. Rank by ascending `(objective, canonical_key)` for stable ties. Present the result as the best candidate found within budget for equipment and wafer validation.

### 6.3. Objective and outputs

```text
stress_loss = ((predicted_stress - target_stress) / stress_scale)**2
objective = stress_weight * stress_loss
          + cost_weight * process_cost
          + penalty_weight * soft_penalty
```

- Use the bundle's target unit and require positive `stress_scale`. Synthetic values are `target_stress=0.3`, `stress_scale=1.0`, `stress_weight=1.0`, `cost_weight=0.0`, and `penalty_weight=0.0`. V1 supports `steps_fraction = active_count / N_step_search` as the cost term and `vacuum_break_fraction` as the soft penalty, calculated as internal breaks divided by internal transition count, or zero with no transitions. These are configurable synthetic preferences. Real costs and soft physics rules need explicit definitions. Require a supported rule when its weight is positive. Apply hard constraints separately.
- Save `optimization.json` with mode, pins, domain and bundle fingerprints, seed, attempts, number evaluated, stop reason, and ranks. Include each returned sequence, predicted stress, unit, target, all objective terms, and data support fields from §7. Produce a summary table from this artifact. Use wafer trials for evaluation of real recommendations and the independent oracle for synthetic acceptance.

## 7. Data support diagnostics

Store one canonical unfilled reference history per training group. Deployment uses all training references. For an outer-fold evaluation of support, use that fold's training groups alone.

1. Form the exact structural signature from active length, per-step operation/material/recipe, and internal `vacuum_breaks`. Compute `exact_structure_groups`, counting each group once. Exclude measurement, target, group ID, and the terminal transition from the signature.
2. For matching groups, compare applicable numeric coordinates observed in both the candidate and reference. Normalize differences by engineering scales. The synthetic profile uses the positive domain spans, omitting fixed-range coordinates. Coverage is the comparable-coordinate count divided by the number of applicable coordinates with a scale. If the denominator is zero, distance is unavailable. Exclude references with zero comparable coordinates or coverage below `min_coverage=0.75`.
3. For eligible references, compute `mean(abs(candidate - reference) / scale)`. Report `comparable_groups`, `nearest_distance`, `nearest_coverage`, and `within_radius_groups` for `radius=0.25`. Break nearest-distance ties by higher coverage and then group order. Use status `unseen_structure` for no structural matches, `insufficient_numeric_overlap` for matches without eligible distances, and `comparable` otherwise. For the first two statuses, return null distance and coverage and zero groups within radius. Imputed coordinates do not count as observed.
4. The current 100 synthetic groups span 96 exact signatures, 92 of them singletons. Treat support as a diagnostic independent of objective and feasibility. It does not provide a probability, a prediction interval, or equipment validation.

## 8. Analysis and figures

- Implement optional configured feature-family ablation, initially disabled. The first supplied family is internal transition features. Remove all value, categorical, flag, and derived columns belonging to the chosen family. Refit the full stack on the same preplanned outer/inner folds, with the same tuning policy and search plans. Reject an ablation that removes every feature. Report per-repeat paired `MAE_ablated - MAE_full`, its mean, sample standard deviation, and valid repeats. Deploy the full model. This analysis measures predictive contribution.
- Save Matplotlib PNGs for group sizes, held-out observed versus predicted stress, paired candidate MAE, and optimization target gap and support. Add an ablation plot when enabled. Read completed run outputs as the plotting source. Label the repeat on each scatter plot, using the first repeat by default. Use Agg in headless mode, save and close figures without showing a GUI. [Matplotlib backend documentation](https://matplotlib.org/stable/users/explain/figure/backends.html)

## 9. Acceptance and handoff

| Gate | Checks |
|---|---|
| Generator regression | Existing `src/test/test_pseudo_data.py` passes. The existing `main([...])` returns the selected generated file path. Tests write to a temporary directory. |
| Long-table ingestion | A shuffled CSV yields identical canonical samples. Reject duplicate keys, wafer/group conflicts, inconsistent replicates, step gaps, invalid measurements, and bad transitions. Test treatment-first and omitted numeric parameters. Keep one target per wafer and preserve internal transition 0/1. |
| Features and meta-model | Assert all four §3.3 state rows, including every field of the padded slot and a real recorded zero. Verify fold-only median fill, full-column missingness, unseen categories, and identical features from equivalent history and request/candidate sequences. Verify no audit, target, or terminal transition inputs. Test the meta simplex, absence of intercept, equal-mean baseline, prediction envelope, and solver failure. |
| All-missing feature warning | With pytest `caplog`, verify `ALL_MISSING_NUMERIC_FEATURES` at `WARNING` for an applicable but entirely unrecorded column and a column with no applicable rows. Exercise inner OOF, an enabled search fold, and full base refits, including final training. Check the fit context and affected columns. Verify that a recorded holdout value does not suppress the warning and is preserved at transform, that columns with recorded training values do not trigger it, and that the fit succeeds with fixed width and unchanged flags. |
| Isolation and reproducibility | Test exactly-once coverage, group disjointness at all levels, final/search infeasibility, and local/global index alignment. Use fixed-split label perturbation and recording pipelines to test the actual fit scopes. Equal data/config/seeds reproduce split membership and candidates. |
| Scoring | Cover unequal fold sizes, zero/negative/near-zero targets, no eligible MAPE, and one repeat. Recompute paired metrics from exported predictions. The two-base 279-wafer, five-repeat demo yields 5,580 prediction rows and 20 per-repeat metric rows. |
| Deployment | Verify fresh final OOF and full-data refits. Check prediction equality after reload and reject incompatible bundle versions or incompatible fields. Run inference without labels, groups, or split plans. |
| Fixed and free search | Test exact length, contradictory pins, excessive capacity, terminal transition pins, recipe conflicts, fully pinned candidates, deduplication, tie ordering, and budget stops. Every result must be legal and its objective independently reproducible. |
| Support and oracle | Test matches, no matches, insufficient overlap, and replicates. Use a tiny discrete fixture with a known best candidate and a fake predictor sensitive to order or internal transitions to test exact enumeration. Separately evaluate fitted-model candidates against the synthetic oracle **after** search. The current generator is insensitive to order, internal breaks, deposition time, and some recipe variants. |
| Integration | Run headless generate → train → load/predict → fixed optimize and free optimize with the current synthetic setup. Exercise opt-in tuning and ablation on a small fixture. Verify artifacts, reproducibility, feasible recommendations, and recomputable scores. The stack is evaluated against the baselines without a mandatory win threshold. |

Each work package hands off implementation paths, exact configuration, test results, and unverified assumptions. Run the suite from the repository root with `.\.venv\Scripts\python.exe -B -m pytest -p no:cacheprovider -q src/test`. If the Windows default temp location is unusable, give pytest a fresh `--basetemp` under a Git-ignored directory.
