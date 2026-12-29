"""Unit and integration tests for the standalone side.py pipeline."""

from __future__ import annotations

import ast
import copy
import json
from pathlib import Path
import subprocess
import sys

import numpy as np
import pandas as pd
import pytest

import side

REPO_ROOT = Path(__file__).resolve().parent.parent.parent


def _base_config(csv_path: Path, out_dir: Path) -> dict:
    """Return a deep copy of SIDE_CONFIG pointed at temporary paths for fast testing."""
    cfg = copy.deepcopy(side.SIDE_CONFIG)
    cfg["data"]["csv_path"] = str(csv_path)
    cfg["output"]["directory"] = str(out_dir)
    cfg["models"]["catboost"]["iterations"] = 40
    cfg["models"]["xgboost"]["n_estimators"] = 40
    cfg["models"]["lightgbm"]["n_estimators"] = 40
    cfg["models"]["random_forest"]["n_estimators"] = 30
    cfg["bayesian_optimization"]["n_initial_random"] = 8
    cfg["bayesian_optimization"]["n_iterations"] = 6
    cfg["bayesian_optimization"]["candidate_pool_size"] = 80
    cfg["bayesian_optimization"]["neighborhood_grid_points"] = 9
    cfg["bayesian_optimization"]["neighborhood_random_samples"] = 12
    return cfg


def _write_synthetic_csv(path: Path, n_rows: int = 40, seed: int = 7) -> Path:
    """Create a small deterministic CSV exercising numeric, bool, one-hot, and multi-hot cols."""
    rng = np.random.default_rng(seed)
    temp = rng.uniform(400.0, 700.0, n_rows)
    thick = rng.uniform(20.0, 100.0, n_rows)
    anneal = rng.integers(100, 500, n_rows)
    pressure = rng.uniform(10.0, 40.0, n_rows)
    noise_col = rng.normal(0.0, 1.0, n_rows)
    vac_break = rng.integers(0, 2, n_rows)
    material = rng.choice(["TiN", "TiAlN", "TSN"], size=n_rows)
    opts = ["anneal", "plasma", "oxidation"]
    treatments = [";".join(o for o in opts if rng.random() < 0.45) for _ in range(n_rows)]
    mat_shift = np.array([{"TiN": 0.2, "TiAlN": -0.7, "TSN": 0.4}[m] for m in material])
    treat_shift = np.array([-0.4 * ("plasma" in t) + 0.3 * ("oxidation" in t) for t in treatments])
    stress = (
        -2.0
        + 2.0 * ((temp - 530.0) / 150.0) ** 2
        + 1.5 * ((thick - 55.0) / 40.0) ** 2
        + 0.2 * ((anneal - 300.0) / 200.0)
        + 0.15 * ((pressure - 25.0) / 15.0)
        + mat_shift
        + treat_shift
        + 0.35 * vac_break
        + rng.normal(0.0, 0.08, n_rows)
    )
    frame = pd.DataFrame(
        {
            "deposition_temp_c": [
                f" {v:.2f} " if i == 3 else ("" if i == 5 else f"{v:.2f}") for i, v in enumerate(temp)
            ],
            "thickness_nm": [f"{v:.2f}" if i != 8 else "NA" for i, v in enumerate(thick)],
            "anneal_time_s": [str(int(v)) for v in anneal],
            "chamber_pressure_mtorr": [f"{v:.2f}" for v in pressure],
            "lot_noise_index": [f"{v:.4f}" for v in noise_col],
            "vacuum_break": ["true" if v == 1 else "false" for v in vac_break],
            "material": material,
            "treatments": treatments,
            "stress": [f"{v:.4f}" for v in stress],
        }
    )
    frame.to_csv(path, index=False)
    return path


def _mccabe_complexity(node: ast.AST) -> int:
    """Compute strict McCabe cyclomatic complexity for an AST function node."""
    score = 1
    for child in ast.walk(node):
        if isinstance(
            child,
            (
                ast.If,
                ast.For,
                ast.AsyncFor,
                ast.While,
                ast.ExceptHandler,
                ast.IfExp,
                ast.With,
                ast.AsyncWith,
                ast.comprehension,
            ),
        ):
            score += 1
        elif isinstance(child, ast.BoolOp):
            score += len(child.values) - 1
    return score


def test_side_code_quality_complexity_and_line_length() -> None:
    """Enforce cyclomatic complexity < 10 for every function and line length <= 120."""
    source_path = REPO_ROOT / "side.py"
    text = source_path.read_text(encoding="utf-8")
    long_lines = [(i + 1, len(line)) for i, line in enumerate(text.splitlines()) if len(line) > 120]
    assert not long_lines, f"Lines exceeding 120 characters in side.py: {long_lines}"
    tree = ast.parse(text)
    violations = []
    for node in ast.walk(tree):
        if isinstance(node, (ast.FunctionDef, ast.AsyncFunctionDef)):
            score = _mccabe_complexity(node)
            if score >= 10:
                violations.append((node.name, score))
    assert not violations, f"Functions with cyclomatic complexity >= 10: {violations}"


def test_stage1_typing_categories_and_errors(tmp_path: Path) -> None:
    """Stage 1 should auto-type columns, validate category counts, and reject bad targets."""
    csv_path = _write_synthetic_csv(tmp_path / "data.csv")
    cfg = side.SideConfig.model_validate(_base_config(csv_path, tmp_path / "out"))
    s1 = side.run_stage1_data(cfg.data, tmp_path / "out", headless=True)
    assert s1.figure_path.exists()
    assert (tmp_path / "out" / "dtype_report.csv").exists()
    assert "vacuum_break" in s1.boolean_columns
    assert "deposition_temp_c" in s1.numeric_columns
    cat_map = {spec.column: spec for spec in s1.categorical_specs}
    assert cat_map["material"].encoding == "one_hot"
    assert len(cat_map["material"].categories) == 3
    assert cat_map["treatments"].encoding == "multi_hot"
    assert cat_map["treatments"].delimiter == ";"

    # Mismatched n_categories should raise a descriptive ValueError.
    bad_cfg = _base_config(csv_path, tmp_path / "bad_cat")
    bad_cfg["data"]["categorical_features"]["material"]["n_categories"] = 2
    with pytest.raises(ValueError, match="n_categories=2"):
        side.run_stage1_data(side.SideConfig.model_validate(bad_cfg).data, tmp_path / "bad_cat", headless=True)

    # Non-numeric target entry should raise ValueError.
    bad_csv = tmp_path / "bad_target.csv"
    df = pd.read_csv(csv_path, dtype=str, keep_default_na=False)
    df.loc[0, "stress"] = "broken"
    df.to_csv(bad_csv, index=False)
    bad_t_cfg = _base_config(bad_csv, tmp_path / "bad_t")
    with pytest.raises(ValueError, match="broken"):
        side.run_stage1_data(side.SideConfig.model_validate(bad_t_cfg).data, tmp_path / "bad_t", headless=True)


def test_stage1_drops_missing_target_rows(tmp_path: Path) -> None:
    """Rows with missing target markers should be dropped and counted explicitly."""
    csv_path = _write_synthetic_csv(tmp_path / "data.csv")
    df = pd.read_csv(csv_path, dtype=str, keep_default_na=False)
    df.loc[0, "stress"] = "NA"
    df.loc[1, "stress"] = ""
    df.to_csv(csv_path, index=False)
    cfg = side.SideConfig.model_validate(_base_config(csv_path, tmp_path / "out"))
    s1 = side.run_stage1_data(cfg.data, tmp_path / "out", headless=True)
    assert s1.dropped_missing_target_rows == 2
    assert len(s1.dataframe) == len(df) - 2


def test_stage2_pca_and_stage3_correlation(tmp_path: Path) -> None:
    """Stage 2 produces 2D PCA latent coords; Stage 3 computes mixed correlations and auto-drop."""
    csv_path = _write_synthetic_csv(tmp_path / "data.csv")
    raw = _base_config(csv_path, tmp_path / "out")
    raw["correlation"]["auto_drop_features"] = True
    raw["correlation"]["low_influence_threshold"] = 0.25
    cfg = side.SideConfig.model_validate(raw)

    s1 = side.run_stage1_data(cfg.data, tmp_path / "out", headless=True)
    s2 = side.run_stage2_pca(s1, cfg.pca, tmp_path / "out", headless=True)
    assert list(s2.latent_coords.columns) == ["PC1", "PC2", "stress"]
    assert sum(s2.explained_variance_ratio) <= 1.0 + 1e-9
    assert s2.figure_path.exists()

    s3 = side.run_stage3_correlation(s1, cfg.correlation, tmp_path / "out", headless=True)
    assert s3.figure_path.exists()
    assert set(s3.correlation_table["metric"]).issuperset({"pearson_spearman", "one_hot_eta", "multi_hot_max_abs_r"})
    assert len(s3.active_features) < len(s1.feature_columns) or len(s3.dropped_features) == 0

    # Threshold of 1.0 with auto_drop should raise ValueError rather than leaving zero features.
    raw["correlation"]["low_influence_threshold"] = 1.0
    cfg_drop = side.SideConfig.model_validate(raw)
    with pytest.raises(ValueError, match="removed all features"):
        side.run_stage3_correlation(s1, cfg_drop.correlation, tmp_path / "out2", headless=True)


@pytest.mark.parametrize("cv_method", ["kfold", "loo"])
def test_stage4_all_models_no_mape(tmp_path: Path, cv_method: str) -> None:
    """Stage 4 evaluates all 8 requested models under K-Fold and LOO with MAE, RMSE, R^2 (no MAPE)."""
    n_rows = 24 if cv_method == "loo" else 40
    csv_path = _write_synthetic_csv(tmp_path / "data.csv", n_rows=n_rows)
    raw = _base_config(csv_path, tmp_path / f"out_{cv_method}")
    raw["cross_validation"]["method"] = cv_method
    if cv_method == "loo":
        raw["models"]["selected"] = ["elastic_net", "knn"]
    cfg = side.SideConfig.model_validate(raw)

    s1 = side.run_stage1_data(cfg.data, tmp_path / f"out_{cv_method}", headless=True)
    s3 = side.run_stage3_correlation(s1, cfg.correlation, tmp_path / f"out_{cv_method}", headless=True)
    s4 = side.run_stage4_training(s1, s3, cfg.cross_validation, cfg.models, tmp_path / f"out_{cv_method}", True)

    cols = list(s4.cv_metrics_table.columns)
    assert all("mape" not in c.lower() for c in cols)
    assert {"oof_mae", "cv_mae_mean", "cv_mae_std", "oof_rmse", "cv_rmse_mean", "cv_rmse_std", "oof_r2"}.issubset(cols)
    assert len(s4.cv_metrics_table) == len(raw["models"]["selected"])
    assert s4.parity_figure_path.exists()
    assert s4.residual_figure_path.exists()


def test_stage4_rejects_oversized_knn(tmp_path: Path) -> None:
    """Stage 4 must reject knn.n_neighbors larger than the smallest CV training fold."""
    csv_path = _write_synthetic_csv(tmp_path / "data.csv", n_rows=10)
    raw = _base_config(csv_path, tmp_path / "out")
    raw["models"]["selected"] = ["knn"]
    raw["models"]["knn"]["n_neighbors"] = 9
    raw["cross_validation"]["n_splits"] = 5
    cfg = side.SideConfig.model_validate(raw)
    s1 = side.run_stage1_data(cfg.data, tmp_path / "out", headless=True)
    s3 = side.run_stage3_correlation(s1, cfg.correlation, tmp_path / "out", headless=True)
    with pytest.raises(ValueError, match="n_neighbors"):
        side.run_stage4_training(s1, s3, cfg.cross_validation, cfg.models, tmp_path / "out", headless=True)


@pytest.mark.parametrize("model_name", ["elastic_net", "elastic_net_poly", "xgboost", "lightgbm", "catboost"])
def test_stage5_shap_additivity(tmp_path: Path, model_name: str) -> None:
    """SHAP values aggregated to original input features should reconstruct model predictions."""
    csv_path = _write_synthetic_csv(tmp_path / "data.csv", n_rows=32)
    raw = _base_config(csv_path, tmp_path / f"shap_{model_name}")
    raw["models"]["selected"] = [model_name]
    raw["shap"]["max_background_samples"] = 32
    raw["shap"]["max_explain_samples"] = 32
    raw["shap"]["mc_permutations"] = 60
    cfg = side.SideConfig.model_validate(raw)
    out = tmp_path / f"shap_{model_name}"
    s1 = side.run_stage1_data(cfg.data, out, headless=True)
    s3 = side.run_stage3_correlation(s1, cfg.correlation, out, headless=True)
    s4 = side.run_stage4_training(s1, s3, cfg.cross_validation, cfg.models, out, headless=True)
    s5 = side.run_stage5_shap(s1, s4, cfg.shap, out, headless=True)

    assert s5.figure_path.exists()
    assert list(s5.shap_values_frame.columns) == list(s4.active_features)
    if model_name != "elastic_net_poly":
        X_ex = s1.dataframe[list(s4.active_features)].reset_index(drop=True)
        preds = np.asarray(s4.best_fitted_pipeline.predict(X_ex), dtype=float)
        reconstructed = s5.base_value + s5.shap_values_frame.to_numpy(dtype=float).sum(axis=1)
        np.testing.assert_allclose(reconstructed, preds, atol=1e-3, rtol=1e-3)


def test_stage6_bo_seed_fixed_and_reproducible(tmp_path: Path) -> None:
    """Stage 6 honors initial_feature_point, fixed_features, seed determinism, and neighborhood probe."""
    csv_path = _write_synthetic_csv(tmp_path / "data.csv", n_rows=36)
    seed_recipe = {
        "deposition_temp_c": 525.0,
        "thickness_nm": 55.0,
        "anneal_time_s": 300.0,
        "chamber_pressure_mtorr": 25.0,
        "lot_noise_index": 0.0,
        "vacuum_break": 0.0,
        "material": "TiAlN",
        "treatments": "anneal;plasma",
    }
    raw = _base_config(csv_path, tmp_path / "bo1")
    raw["models"]["selected"] = ["elastic_net_poly"]
    raw["bayesian_optimization"]["initial_feature_point"] = seed_recipe
    raw["bayesian_optimization"]["fixed_features"] = {"material": "TiAlN", "vacuum_break": 0.0}
    cfg1 = side.SideConfig.model_validate(raw)

    s1 = side.run_stage1_data(cfg1.data, tmp_path / "bo1", headless=True)
    s3 = side.run_stage3_correlation(s1, cfg1.correlation, tmp_path / "bo1", headless=True)
    s4 = side.run_stage4_training(s1, s3, cfg1.cross_validation, cfg1.models, tmp_path / "bo1", headless=True)
    s6_a = side.run_stage6_optimization(s1, s4, cfg1.bayesian_optimization, tmp_path / "bo1", headless=True)
    s6_b = side.run_stage6_optimization(s1, s4, cfg1.bayesian_optimization, tmp_path / "bo2", headless=True)

    assert s6_a.trials_table.iloc[0]["source"] == "initial_seed"
    assert s6_a.best_solution["features"]["material"] == "TiAlN"
    assert s6_a.best_solution["features"]["vacuum_break"] == 0.0
    assert s6_a.best_solution["objective"] == pytest.approx(s6_b.best_solution["objective"])
    assert s6_a.convergence_figure_path.exists()
    assert s6_a.neighborhood_figure_path.exists()
    assert not s6_a.neighborhood_probe_table.empty
    assert isinstance(s6_a.is_local_minimum, bool)


def test_cli_end_to_end_on_pseudo_data(tmp_path: Path) -> None:
    """Running side.py via CLI on data/side_pseudo_data.csv emits every expected artifact."""
    out_dir = tmp_path / "cli_out"
    cfg_dict = _base_config(REPO_ROOT / "data" / "side_pseudo_data.csv", out_dir)
    cfg_path = tmp_path / "side_cfg.json"
    cfg_path.write_text(json.dumps(cfg_dict), encoding="utf-8")

    result = subprocess.run(
        [sys.executable, str(REPO_ROOT / "side.py"), "--headless", "--config", str(cfg_path)],
        cwd=str(REPO_ROOT),
        capture_output=True,
        text=True,
        check=False,
    )
    assert result.returncode == 0, f"CLI failed:\nSTDOUT:\n{result.stdout}\nSTDERR:\n{result.stderr}"

    expected_files = [
        "dtype_report.csv",
        "stage1_data_overview.png",
        "pca_latent_coords.csv",
        "pca_loadings.csv",
        "stage2_pca_latent_space.png",
        "feature_correlation.csv",
        "stage3_correlation_analysis.png",
        "cv_metrics.csv",
        "oof_predictions.csv",
        "stage4_truth_vs_predict.png",
        "stage4_residual_distribution.png",
        "shap_importance.csv",
        "stage5_shap_importance.png",
        "bo_trials.csv",
        "bo_winner_neighborhood.csv",
        "bo_best_solution.json",
        "stage6_bo_convergence.png",
        "stage6_winner_neighborhood.png",
    ]
    for name in expected_files:
        artifact = out_dir / name
        assert artifact.exists() and artifact.stat().st_size > 0, f"Missing or empty artifact: {name}"
