"""Standalone single-file tabular regression, SHAP, and Bayesian inverse search pipeline.

Stages (each consumes and emits a frozen dataclass contract):
    1. Load CSV, auto-correct dtypes, validate categorical specs, plot data overview.
    2. Run exploratory 2D PCA and plot samples in latent PC1-PC2 space.
    3. Analyze feature-target correlation/influence and plot influence + heatmap.
    4. Train/evaluate selected regression models via K-Fold or LOO CV (MAE, RMSE, R^2).
    5. Compute zero-dependency SHAP feature importance aggregated to input columns.
    6. Run Bayesian Optimization inverse search with drift penalty and local-extremum probe.

Usage:
    .\\.venv\\Scripts\\python.exe side.py --headless
    .\\.venv\\Scripts\\python.exe side.py --headless --csv data/side_pseudo_data.csv --output-dir output/side_run
"""

from __future__ import annotations

import argparse
from dataclasses import dataclass
import itertools
import json
import logging
from pathlib import Path
from typing import Any, Literal

import catboost
import lightgbm as lgb
import matplotlib
import numpy as np
from numpy.typing import NDArray
import pandas as pd
from pydantic import BaseModel, ConfigDict, Field, model_validator
from scipy.optimize import minimize
from scipy.spatial.distance import cdist
from scipy.stats import norm, pearsonr, qmc, spearmanr
from sklearn.base import BaseEstimator, TransformerMixin
from sklearn.compose import ColumnTransformer
from sklearn.decomposition import PCA
from sklearn.ensemble import RandomForestRegressor
from sklearn.gaussian_process import GaussianProcessRegressor
from sklearn.gaussian_process.kernels import ConstantKernel, Matern, WhiteKernel
from sklearn.impute import SimpleImputer
from sklearn.linear_model import ElasticNet
from sklearn.metrics import mean_absolute_error, r2_score, root_mean_squared_error
from sklearn.model_selection import KFold, LeaveOneOut
from sklearn.neighbors import KNeighborsRegressor
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import PolynomialFeatures, StandardScaler
from sklearn.svm import SVR
import xgboost as xgb
import yaml

LOGGER = logging.getLogger("side")

ModelName = Literal[
    "elastic_net",
    "elastic_net_poly",
    "knn",
    "svr",
    "random_forest",
    "catboost",
    "xgboost",
    "lightgbm",
]

# =============================================================================
# Single Source of Truth Configuration (validated strictly by Pydantic below)
# =============================================================================
SIDE_CONFIG: dict[str, Any] = {
    "data": {
        "csv_path": "data/side_pseudo_data.csv",
        "feature_columns": [
            "deposition_temp_c",
            "thickness_nm",
            "anneal_time_s",
            "chamber_pressure_mtorr",
            "lot_noise_index",
            "vacuum_break",
            "material",
            "treatments",
        ],
        "target_column": "stress",
        "missing_tokens": ["", "NA", "N/A", "na", "n/a", "null", "NULL", "None", "nan", "NaN"],
        "categorical_features": {
            "material": {
                "encoding": "one_hot",
                "n_categories": 3,
                "categories": None,
                "delimiter": None,
            },
            "treatments": {
                "encoding": "multi_hot",
                "n_categories": 3,
                "categories": ["anneal", "plasma", "oxidation"],
                "delimiter": ";",
            },
        },
    },
    "pca": {
        "n_components": 2,
        "top_loadings_to_plot": 6,
    },
    "correlation": {
        "low_influence_threshold": 0.15,
        "auto_drop_features": False,
    },
    "cross_validation": {
        "method": "kfold",
        "n_splits": 5,
        "shuffle": True,
        "random_seed": 42,
    },
    "models": {
        "selected": [
            "elastic_net",
            "elastic_net_poly",
            "knn",
            "svr",
            "random_forest",
            "catboost",
            "xgboost",
            "lightgbm",
        ],
        "elastic_net": {
            "alpha": 0.05,
            "l1_ratio": 0.3,
            "max_iter": 5000,
            "tol": 1e-4,
        },
        "elastic_net_poly": {
            "poly_degree": 2,
            "alpha": 0.08,
            "l1_ratio": 0.4,
            "max_iter": 8000,
            "tol": 1e-4,
        },
        "knn": {
            "n_neighbors": 5,
            "weights": "distance",
            "p": 2,
        },
        "svr": {
            "C": 4.0,
            "epsilon": 0.05,
            "kernel": "rbf",
            "gamma": "scale",
        },
        "random_forest": {
            "n_estimators": 150,
            "min_samples_leaf": 2,
            "max_depth": None,
        },
        "catboost": {
            "iterations": 250,
            "learning_rate": 0.06,
            "depth": 4,
            "l2_leaf_reg": 3.0,
        },
        "xgboost": {
            "n_estimators": 200,
            "learning_rate": 0.06,
            "max_depth": 3,
            "reg_alpha": 0.05,
            "reg_lambda": 1.0,
            "subsample": 0.9,
            "colsample_bytree": 0.9,
        },
        "lightgbm": {
            "n_estimators": 200,
            "learning_rate": 0.06,
            "num_leaves": 15,
            "min_child_samples": 6,
            "reg_alpha": 0.05,
            "reg_lambda": 1.0,
        },
    },
    "shap": {
        "max_background_samples": 60,
        "max_explain_samples": 80,
        "mc_permutations": 40,
        "random_seed": 42,
    },
    "bayesian_optimization": {
        "enabled": True,
        "objective_mode": "minimize_stress",
        "target_stress": None,
        "random_seed": 42,
        "initial_feature_point": None,
        "n_initial_random": 16,
        "n_iterations": 24,
        "candidate_pool_size": 600,
        "exploration_xi": 0.01,
        "max_normalized_distance": 1.6,
        "drift_penalty_weight": 1.5,
        "neighborhood_fraction": 0.12,
        "neighborhood_grid_points": 21,
        "neighborhood_random_samples": 50,
        "feature_bounds": {},
        "fixed_features": {},
    },
    "output": {
        "directory": "output/side_run",
    },
}


# =============================================================================
# Strict Pydantic Configuration Schemas (no hidden field defaults)
# =============================================================================
class StrictModel(BaseModel):
    """Base schema rejecting unknown keys to enforce config correctness."""

    model_config = ConfigDict(extra="forbid")


class CategoricalFeatureSpec(StrictModel):
    """User declaration for a one-hot or multi-hot categorical column."""

    encoding: Literal["one_hot", "multi_hot"]
    n_categories: int = Field(ge=1)
    categories: list[str] | None
    delimiter: str | None

    @model_validator(mode="after")
    def _validate_spec(self) -> CategoricalFeatureSpec:
        """Check delimiter and explicit category list consistency."""
        if self.encoding == "multi_hot" and not (self.delimiter and self.delimiter.strip()):
            raise ValueError(
                f"multi_hot encoding requires non-empty delimiter, got {self.delimiter!r}."
            )
        if self.categories is not None:
            _check_category_list(self.categories, self.n_categories)
        return self


def _check_category_list(categories: list[str], expected_count: int) -> None:
    """Validate explicit category names are unique, non-empty, and match n_categories."""
    cleaned = [item.strip() for item in categories]
    if any(not item for item in cleaned):
        raise ValueError(f"categories contains an empty string: {categories!r}.")
    if len(set(cleaned)) != len(cleaned):
        raise ValueError(f"categories contains duplicate entries: {categories!r}.")
    if len(cleaned) != expected_count:
        raise ValueError(
            f"categories length {len(cleaned)} does not match n_categories={expected_count}."
        )


class DataConfig(StrictModel):
    """CSV input paths, target column, missing tokens, and categorical specs."""

    csv_path: str = Field(min_length=1)
    feature_columns: list[str] = Field(min_length=1)
    target_column: str = Field(min_length=1)
    missing_tokens: list[str]
    categorical_features: dict[str, CategoricalFeatureSpec]

    @model_validator(mode="after")
    def _validate_columns(self) -> DataConfig:
        """Ensure feature names are unique, exclude target, and cover categorical keys."""
        if len(set(self.feature_columns)) != len(self.feature_columns):
            raise ValueError(f"feature_columns contains duplicates: {self.feature_columns!r}.")
        if self.target_column in self.feature_columns:
            raise ValueError(
                f"target_column {self.target_column!r} must not appear in feature_columns."
            )
        unknown_cats = set(self.categorical_features) - set(self.feature_columns)
        if unknown_cats:
            raise ValueError(
                f"categorical_features references unknown columns {sorted(unknown_cats)}; "
                f"expected subset of {self.feature_columns!r}."
            )
        return self


class PcaConfig(StrictModel):
    """Exploratory PCA settings for 2D latent space visualization."""

    n_components: int = Field(ge=2, le=2)
    top_loadings_to_plot: int = Field(ge=1)


class CorrelationConfig(StrictModel):
    """Correlation/influence thresholding and optional auto-drop toggle."""

    low_influence_threshold: float = Field(ge=0.0, le=1.0)
    auto_drop_features: bool


class CrossValidationConfig(StrictModel):
    """Cross-validation strategy controlling train/validation splitting."""

    method: Literal["kfold", "loo"]
    n_splits: int = Field(ge=2)
    shuffle: bool
    random_seed: int = Field(ge=0)


class ElasticNetParams(StrictModel):
    """Hyperparameters for linear Elastic Net regression."""

    alpha: float = Field(gt=0.0)
    l1_ratio: float = Field(gt=0.0, le=1.0)
    max_iter: int = Field(ge=100)
    tol: float = Field(gt=0.0)


class ElasticNetPolyParams(ElasticNetParams):
    """Hyperparameters for polynomial Elastic Net regression."""

    poly_degree: int = Field(ge=2, le=4)


class KnnParams(StrictModel):
    """Hyperparameters for K-Nearest Neighbors regression."""

    n_neighbors: int = Field(ge=1)
    weights: Literal["uniform", "distance"]
    p: Literal[1, 2]


class SvrParams(StrictModel):
    """Hyperparameters for Support Vector Regression."""

    C: float = Field(gt=0.0)
    epsilon: float = Field(ge=0.0)
    kernel: Literal["rbf", "linear", "poly", "sigmoid"]
    gamma: Literal["scale", "auto"] | float


class RandomForestParams(StrictModel):
    """Hyperparameters for Random Forest regression."""

    n_estimators: int = Field(ge=1)
    min_samples_leaf: int = Field(ge=1)
    max_depth: int | None = Field(ge=1)


class CatBoostParams(StrictModel):
    """Hyperparameters for CatBoost regression."""

    iterations: int = Field(ge=1)
    learning_rate: float = Field(gt=0.0)
    depth: int = Field(ge=1, le=16)
    l2_leaf_reg: float = Field(gt=0.0)


class XgboostParams(StrictModel):
    """Hyperparameters for XGBoost regression."""

    n_estimators: int = Field(ge=1)
    learning_rate: float = Field(gt=0.0)
    max_depth: int = Field(ge=1)
    reg_alpha: float = Field(ge=0.0)
    reg_lambda: float = Field(ge=0.0)
    subsample: float = Field(gt=0.0, le=1.0)
    colsample_bytree: float = Field(gt=0.0, le=1.0)


class LightgbmParams(StrictModel):
    """Hyperparameters for LightGBM regression."""

    n_estimators: int = Field(ge=1)
    learning_rate: float = Field(gt=0.0)
    num_leaves: int = Field(ge=2)
    min_child_samples: int = Field(ge=1)
    reg_alpha: float = Field(ge=0.0)
    reg_lambda: float = Field(ge=0.0)


class ModelsConfig(StrictModel):
    """Selected model list and explicit hyperparameter blocks for all 8 models."""

    selected: list[ModelName] = Field(min_length=1)
    elastic_net: ElasticNetParams
    elastic_net_poly: ElasticNetPolyParams
    knn: KnnParams
    svr: SvrParams
    random_forest: RandomForestParams
    catboost: CatBoostParams
    xgboost: XgboostParams
    lightgbm: LightgbmParams

    @model_validator(mode="after")
    def _validate_selected(self) -> ModelsConfig:
        """Reject duplicate model names in the selected list."""
        if len(set(self.selected)) != len(self.selected):
            raise ValueError(f"models.selected contains duplicates: {self.selected!r}.")
        return self


class ShapConfig(StrictModel):
    """Settings for zero-dependency SHAP feature importance calculation."""

    max_background_samples: int = Field(ge=5)
    max_explain_samples: int = Field(ge=2)
    mc_permutations: int = Field(ge=5)
    random_seed: int = Field(ge=0)


class BayesianOptConfig(StrictModel):
    """Settings for drift-penalized Bayesian Optimization and neighborhood probing."""

    enabled: bool
    objective_mode: Literal["minimize_stress", "target_stress"]
    target_stress: float | None
    random_seed: int = Field(ge=0)
    initial_feature_point: dict[str, Any] | None
    n_initial_random: int = Field(ge=2)
    n_iterations: int = Field(ge=1)
    candidate_pool_size: int = Field(ge=20)
    exploration_xi: float = Field(ge=0.0)
    max_normalized_distance: float = Field(ge=0.0)
    drift_penalty_weight: float = Field(ge=0.0)
    neighborhood_fraction: float = Field(gt=0.0, le=0.5)
    neighborhood_grid_points: int = Field(ge=5)
    neighborhood_random_samples: int = Field(ge=5)
    feature_bounds: dict[str, tuple[float, float]]
    fixed_features: dict[str, Any]

    @model_validator(mode="after")
    def _validate_bo_settings(self) -> BayesianOptConfig:
        """Verify target_stress requirement and strictly increasing feature bounds."""
        if self.objective_mode == "target_stress" and self.target_stress is None:
            raise ValueError("target_stress must be set when objective_mode='target_stress'.")
        for name, (low, high) in self.feature_bounds.items():
            if low >= high:
                raise ValueError(
                    f"feature_bounds[{name!r}] has low={low} >= high={high}; expected low < high."
                )
        return self


class OutputConfig(StrictModel):
    """Directory configuration for generated tables, JSON summaries, and plots."""

    directory: str = Field(min_length=1)


class SideConfig(StrictModel):
    """Complete validated configuration for side.py."""

    data: DataConfig
    pca: PcaConfig
    correlation: CorrelationConfig
    cross_validation: CrossValidationConfig
    models: ModelsConfig
    shap: ShapConfig
    bayesian_optimization: BayesianOptConfig
    output: OutputConfig


# =============================================================================
# Pre-defined Frozen Stage Contracts (clean decoupling across all 6 stages)
# =============================================================================
@dataclass(frozen=True)
class ResolvedCategorySpec:
    """Validated runtime specification for one categorical feature column."""

    column: str
    encoding: Literal["one_hot", "multi_hot"]
    categories: tuple[str, ...]
    delimiter: str | None


@dataclass(frozen=True)
class Stage1DataContract:
    """Output contract emitted by Stage 1 (CSV loading, typing, category resolution)."""

    dataframe: pd.DataFrame
    feature_columns: tuple[str, ...]
    numeric_columns: tuple[str, ...]
    boolean_columns: tuple[str, ...]
    categorical_specs: tuple[ResolvedCategorySpec, ...]
    target_column: str
    dtype_report: pd.DataFrame
    dropped_missing_target_rows: int
    figure_path: Path


@dataclass(frozen=True)
class Stage2PcaContract:
    """Output contract emitted by Stage 2 (exploratory 2D PCA latent space)."""

    latent_coords: pd.DataFrame
    explained_variance_ratio: tuple[float, ...]
    loadings: pd.DataFrame
    figure_path: Path


@dataclass(frozen=True)
class Stage3CorrelationContract:
    """Output contract emitted by Stage 3 (feature correlation & influence analysis)."""

    correlation_table: pd.DataFrame
    numeric_corr_matrix: pd.DataFrame
    active_features: tuple[str, ...]
    dropped_features: tuple[str, ...]
    figure_path: Path


@dataclass(frozen=True)
class Stage4TrainingContract:
    """Output contract emitted by Stage 4 (CV training, metrics, residual diagnostics)."""

    cv_metrics_table: pd.DataFrame
    oof_predictions: pd.DataFrame
    residuals: pd.DataFrame
    best_model_name: ModelName
    best_fitted_pipeline: Pipeline
    active_features: tuple[str, ...]
    active_numeric_columns: tuple[str, ...]
    active_categorical_specs: tuple[ResolvedCategorySpec, ...]
    parity_figure_path: Path
    residual_figure_path: Path


@dataclass(frozen=True)
class Stage5ShapContract:
    """Output contract emitted by Stage 5 (SHAP feature importance analysis)."""

    shap_values_frame: pd.DataFrame
    importance_summary: pd.DataFrame
    base_value: float
    method_used: str
    figure_path: Path


@dataclass(frozen=True)
class Stage6OptimizationContract:
    """Output contract emitted by Stage 6 (BO inverse search & neighborhood probe)."""

    trials_table: pd.DataFrame
    best_solution: dict[str, Any]
    neighborhood_probe_table: pd.DataFrame
    is_local_minimum: bool
    convergence_figure_path: Path
    neighborhood_figure_path: Path


# =============================================================================
# Custom One-Hot / Multi-Hot Encoder (compatible with sklearn ColumnTransformer)
# =============================================================================
class CategoryHotEncoder(BaseEstimator, TransformerMixin):
    """Encode declared one-hot and delimited multi-hot columns into float64 indicators."""

    def __init__(self, specs: tuple[ResolvedCategorySpec, ...]) -> None:
        """Store validated categorical column specifications."""
        self.specs = specs

    def fit(self, X: pd.DataFrame, y: Any = None) -> CategoryHotEncoder:
        """Learn fold-local fallback modes for missing one-hot cells and output names."""
        del y
        self.modes_: dict[str, str] = {}
        self.feature_names_: list[str] = []
        self.feature_groups_: list[str] = []
        for spec in self.specs:
            # Record one-hot mode strictly from training rows to avoid data leakage.
            self.modes_[spec.column] = _series_mode(X[spec.column], spec.categories[0])
            for category in spec.categories:
                self.feature_names_.append(f"{spec.column}__{category}")
                self.feature_groups_.append(spec.column)
        return self

    def transform(self, X: pd.DataFrame) -> NDArray[np.float64]:
        """Convert each categorical column into binary indicator columns."""
        blocks = [self._encode_spec(X[spec.column], spec) for spec in self.specs]
        if not blocks:
            return np.empty((len(X), 0), dtype=np.float64)
        return np.hstack(blocks)

    def get_feature_names_out(self, input_features: Any = None) -> NDArray[np.object_]:
        """Return deterministic encoded column names for downstream traceability."""
        del input_features
        return np.asarray(self.feature_names_, dtype=object)

    def _encode_spec(self, series: pd.Series, spec: ResolvedCategorySpec) -> NDArray[np.float64]:
        """Dispatch single column encoding to one-hot or multi-hot helper."""
        if spec.encoding == "one_hot":
            return _encode_one_hot(series, spec.categories, self.modes_[spec.column])
        return _encode_multi_hot(series, spec.categories, spec.delimiter or ";")


def _series_mode(series: pd.Series, fallback: str) -> str:
    """Return the most frequent non-missing string entry, or fallback when empty."""
    cleaned = series.dropna().astype(str).str.strip()
    cleaned = cleaned[cleaned != ""]
    if cleaned.empty:
        return fallback
    return str(cleaned.value_counts().index[0])


def _encode_one_hot(
    series: pd.Series,
    categories: tuple[str, ...],
    missing_mode: str,
) -> NDArray[np.float64]:
    """Encode a one-hot column using fold-local mode imputation for missing values."""
    index_map = {cat: idx for idx, cat in enumerate(categories)}
    matrix = np.zeros((len(series), len(categories)), dtype=np.float64)
    for row_idx, raw in enumerate(series.tolist()):
        token = missing_mode if pd.isna(raw) or str(raw).strip() == "" else str(raw).strip()
        if token in index_map:
            matrix[row_idx, index_map[token]] = 1.0
    return matrix


def _encode_multi_hot(
    series: pd.Series,
    categories: tuple[str, ...],
    delimiter: str,
) -> NDArray[np.float64]:
    """Encode a delimited multi-hot column where missing/empty cells yield all zeros."""
    index_map = {cat: idx for idx, cat in enumerate(categories)}
    matrix = np.zeros((len(series), len(categories)), dtype=np.float64)
    for row_idx, raw in enumerate(series.tolist()):
        if pd.isna(raw):
            continue
        for token in str(raw).split(delimiter):
            cleaned = token.strip()
            if cleaned in index_map:
                matrix[row_idx, index_map[cleaned]] = 1.0
    return matrix


# =============================================================================
# Plotting Utilities (always import pyplot lazily after backend selection)
# =============================================================================
def _get_pyplot(headless: bool) -> Any:
    """Configure Agg backend when headless and return matplotlib.pyplot."""
    if headless:
        matplotlib.use("Agg", force=True)
    import matplotlib.pyplot as plt

    return plt


def _save_figure(plt: Any, figure: Any, path: Path) -> Path:
    """Save figure with clean layout, close handle to free memory, and return path."""
    path.parent.mkdir(parents=True, exist_ok=True)
    figure.tight_layout()
    figure.savefig(path, dpi=150, bbox_inches="tight")
    plt.close(figure)
    return path


def _safe_float(value: Any) -> float | None:
    """Convert numeric scalar to finite Python float, else None for clean JSON."""
    if value is None:
        return None
    converted = float(value)
    return converted if np.isfinite(converted) else None


# =============================================================================
# Stage 1: CSV Loading, Auto Dtype Correction & Categorical Spec Validation
# =============================================================================
def run_stage1_data(
    data_config: DataConfig,
    output_dir: Path,
    headless: bool,
) -> Stage1DataContract:
    """Read CSV, normalize missing tokens, infer dtypes, validate categories, and plot overview."""
    # Step 1a: Read raw CSV strings so Pandas never silently guesses inconsistent types.
    raw_frame = _read_raw_csv(data_config)
    normalized = _normalize_missing_tokens(raw_frame, data_config.missing_tokens)

    # Step 1b: Strictly parse numeric target column and drop missing-target rows with logging.
    target_series = _parse_strict_target(normalized[data_config.target_column], data_config.target_column)
    valid_mask = target_series.notna()
    dropped_rows = int((~valid_mask).sum())
    if int(valid_mask.sum()) < 2:
        raise ValueError(
            f"Target column {data_config.target_column!r} has only {int(valid_mask.sum())} valid rows; "
            "expected at least 2."
        )
    if dropped_rows > 0:
        LOGGER.warning("Stage 1 dropped %d rows with missing target %r.", dropped_rows, data_config.target_column)

    # Step 1c: Infer/validate each feature column independently and record dtype metadata.
    clean_frame = pd.DataFrame(index=normalized.index[valid_mask].copy())
    typed_cols = _type_all_features(normalized.loc[valid_mask], data_config)
    for col_name, series in typed_cols.columns.items():
        clean_frame[col_name] = series
    clean_frame[data_config.target_column] = target_series.loc[valid_mask].astype(float)
    clean_frame = clean_frame.reset_index(drop=True)

    # Step 1d: Persist dtype report table and emit Stage 1 overview figure.
    dtype_report = pd.DataFrame(typed_cols.report_rows)
    output_dir.mkdir(parents=True, exist_ok=True)
    dtype_report.to_csv(output_dir / "dtype_report.csv", index=False)
    figure_path = _plot_stage1_overview(clean_frame, dtype_report, data_config.target_column, output_dir, headless)
    LOGGER.info(
        "Stage 1 loaded %d valid rows (%d dropped), %d numeric, %d boolean, %d categorical features.",
        len(clean_frame),
        dropped_rows,
        len(typed_cols.numeric_columns),
        len(typed_cols.boolean_columns),
        len(typed_cols.categorical_specs),
    )
    return Stage1DataContract(
        dataframe=clean_frame,
        feature_columns=tuple(data_config.feature_columns),
        numeric_columns=tuple(typed_cols.numeric_columns),
        boolean_columns=tuple(typed_cols.boolean_columns),
        categorical_specs=tuple(typed_cols.categorical_specs),
        target_column=data_config.target_column,
        dtype_report=dtype_report,
        dropped_missing_target_rows=dropped_rows,
        figure_path=figure_path,
    )


@dataclass(frozen=True)
class _TypedFeatureBundle:
    """Internal container returned while typing Stage 1 feature columns."""

    columns: dict[str, pd.Series]
    numeric_columns: list[str]
    boolean_columns: list[str]
    categorical_specs: list[ResolvedCategorySpec]
    report_rows: list[dict[str, Any]]


def _read_raw_csv(data_config: DataConfig) -> pd.DataFrame:
    """Load CSV as stripped string cells and validate all configured columns exist."""
    csv_path = Path(data_config.csv_path)
    if not csv_path.exists():
        raise FileNotFoundError(f"Input CSV not found: {csv_path}. Check data.csv_path in config.")
    frame = pd.read_csv(csv_path, dtype=str, keep_default_na=False)
    required = list(data_config.feature_columns) + [data_config.target_column]
    missing = [col for col in required if col not in frame.columns]
    if missing:
        raise ValueError(
            f"CSV {csv_path} is missing required columns {missing}; available columns: {list(frame.columns)}."
        )
    return frame[required].copy()


def _normalize_missing_tokens(frame: pd.DataFrame, missing_tokens: list[str]) -> pd.DataFrame:
    """Trim whitespace and convert configured missing-value markers into pd.NA."""
    token_set = {token.strip() for token in missing_tokens}
    result = pd.DataFrame(index=frame.index)
    for col in frame.columns:
        stripped = frame[col].astype(str).str.strip()
        result[col] = stripped.mask(stripped.isin(token_set), pd.NA)
    return result


def _parse_strict_target(series: pd.Series, column_name: str) -> pd.Series:
    """Parse target values as finite floats; raise ValueError listing bad tokens."""
    cleaned = series.dropna().astype(str).str.replace(",", "", regex=False)
    numeric = pd.to_numeric(cleaned, errors="coerce")
    bad_tokens = sorted(set(cleaned[numeric.isna() | ~np.isfinite(numeric)].tolist()))
    if bad_tokens:
        raise ValueError(
            f"Target column {column_name!r} contains non-numeric/non-finite values: {bad_tokens[:10]}."
        )
    out = pd.Series(np.nan, index=series.index, dtype="float64")
    out.loc[numeric.index] = numeric.astype(float)
    return out


def _type_all_features(frame: pd.DataFrame, data_config: DataConfig) -> _TypedFeatureBundle:
    """Resolve declared categorical columns and auto-infer remaining feature dtypes."""
    columns: dict[str, pd.Series] = {}
    numeric_cols: list[str] = []
    boolean_cols: list[str] = []
    cat_specs: list[ResolvedCategorySpec] = []
    report_rows: list[dict[str, Any]] = []

    for col in data_config.feature_columns:
        series = frame[col]
        missing_pct = float(series.isna().mean() * 100.0)
        if col in data_config.categorical_features:
            spec = _resolve_categorical_spec(col, series, data_config.categorical_features[col])
            columns[col] = series.astype("string")
            cat_specs.append(spec)
            inferred_type = f"categorical_{spec.encoding}"
            detail = f"{len(spec.categories)} categories: {list(spec.categories)}"
        else:
            typed_series, inferred_type, detail, fallback_spec = _infer_unlisted_column(col, series)
            columns[col] = typed_series
            if fallback_spec is not None:
                cat_specs.append(fallback_spec)
            elif inferred_type == "boolean":
                boolean_cols.append(col)
            else:
                numeric_cols.append(col)
        report_rows.append(
            {
                "column": col,
                "inferred_type": inferred_type,
                "missing_count": int(series.isna().sum()),
                "missing_pct": round(missing_pct, 2),
                "n_unique": int(series.dropna().nunique()),
                "detail": detail,
            }
        )
    return _TypedFeatureBundle(columns, numeric_cols, boolean_cols, cat_specs, report_rows)


def _resolve_categorical_spec(
    column: str,
    series: pd.Series,
    spec: CategoricalFeatureSpec,
) -> ResolvedCategorySpec:
    """Validate observed category tokens against the user's declared categorical schema."""
    observed = _extract_category_tokens(series, spec.encoding, spec.delimiter)
    if spec.categories is not None:
        declared = tuple(item.strip() for item in spec.categories)
        unexpected = sorted(observed - set(declared))
        if unexpected:
            raise ValueError(
                f"Column {column!r} has unexpected categories {unexpected}; declared categories: {list(declared)}."
            )
        return ResolvedCategorySpec(column, spec.encoding, declared, spec.delimiter)

    # Without an explicit list, require observed unique tokens to equal n_categories exactly.
    ordered = tuple(sorted(observed))
    if len(ordered) != spec.n_categories:
        raise ValueError(
            f"Column {column!r} has {len(ordered)} observed categories {list(ordered)}, "
            f"which does not match declared n_categories={spec.n_categories}."
        )
    return ResolvedCategorySpec(column, spec.encoding, ordered, spec.delimiter)


def _extract_category_tokens(
    series: pd.Series,
    encoding: Literal["one_hot", "multi_hot"],
    delimiter: str | None,
) -> set[str]:
    """Collect unique non-empty category tokens from a one-hot or multi-hot column."""
    tokens: set[str] = set()
    for raw in series.dropna().tolist():
        parts = [str(raw)] if encoding == "one_hot" else str(raw).split(delimiter or ";")
        for part in parts:
            cleaned = part.strip()
            if cleaned:
                tokens.add(cleaned)
    return tokens


def _infer_unlisted_column(
    column: str,
    series: pd.Series,
) -> tuple[pd.Series, str, str, ResolvedCategorySpec | None]:
    """Auto-infer boolean, integer, float, or fallback one-hot categorical dtype."""
    non_null = series.dropna().astype(str)
    if non_null.empty:
        return pd.Series(np.nan, index=series.index, dtype="float64"), "float", "all missing", None

    # Check boolean string pairs first so "true"/"false" are encoded cleanly as 0/1 floats.
    bool_map = _match_boolean_map(non_null)
    if bool_map is not None:
        out = pd.Series(np.nan, index=series.index, dtype="float64")
        out.loc[non_null.index] = non_null.str.lower().map(bool_map).astype(float)
        return out, "boolean", f"mapped {sorted(bool_map)}", None

    # Check numeric conversion (removing thousands commas only when cleanly numeric).
    stripped = non_null.str.replace(",", "", regex=False)
    numeric = pd.to_numeric(stripped, errors="coerce")
    if numeric.notna().all() and np.isfinite(numeric).all():
        out = pd.Series(np.nan, index=series.index, dtype="float64")
        out.loc[numeric.index] = numeric.astype(float)
        is_int = bool(np.all(np.isclose(numeric.to_numpy(dtype=float) % 1.0, 0.0)))
        kind = "integer" if is_int else "float"
        return out, kind, f"range [{float(numeric.min()):.4g}, {float(numeric.max()):.4g}]", None

    # Fallback: treat remaining text/mixed column as auto-detected one-hot categorical.
    categories = tuple(sorted(set(non_null.str.strip().tolist())))
    spec = ResolvedCategorySpec(column, "one_hot", categories, None)
    return series.astype("string"), "categorical_one_hot", f"auto {len(categories)} cats", spec


def _match_boolean_map(non_null: pd.Series) -> dict[str, float] | None:
    """Return lowercase-to-binary map if values strictly match true/false or yes/no."""
    lowered = set(non_null.str.lower().tolist())
    if lowered.issubset({"true", "false"}):
        return {"true": 1.0, "false": 0.0}
    if lowered.issubset({"yes", "no"}):
        return {"yes": 1.0, "no": 0.0}
    return None


def _plot_stage1_overview(
    frame: pd.DataFrame,
    dtype_report: pd.DataFrame,
    target_column: str,
    output_dir: Path,
    headless: bool,
) -> Path:
    """Render Stage 1 missingness/dtype bar chart and target stress histogram."""
    # Figure: Left panel shows missing-value % per feature labeled with inferred/declared dtype;
    #   right panel shows the target stress distribution with mean, median, and min/max markers.
    # Expected: Low missingness (<10%), accurate dtype tags matching physical meaning, and a
    #   continuous target spread covering the process window without extreme impossible spikes.
    # Watch for: Columns with high missingness (>20%), numeric columns misclassified as text
    #   (indicating dirty tokens), or heavily skewed/bimodal stress targets needing inspection.
    plt = _get_pyplot(headless)
    fig, (ax_miss, ax_target) = plt.subplots(1, 2, figsize=(13, 4.8))

    labels = [f"{r.column} [{r.inferred_type}]" for r in dtype_report.itertuples()]
    ax_miss.barh(labels, dtype_report["missing_pct"], color="#4C78A8", edgecolor="white")
    ax_miss.set_xlabel("Missing Values (%)")
    ax_miss.set_title("Stage 1: Feature Missingness & Inferred Types")
    ax_miss.set_xlim(0.0, max(5.0, float(dtype_report["missing_pct"].max()) * 1.25))
    ax_miss.invert_yaxis()

    target = frame[target_column].to_numpy(dtype=float)
    ax_target.hist(target, bins=min(25, max(8, len(target) // 5)), color="#54A24B", alpha=0.85, edgecolor="white")
    ax_target.axvline(target.mean(), color="#E45756", linestyle="--", linewidth=1.6, label=f"Mean={target.mean():.3f}")
    ax_target.axvline(
        np.median(target), color="#F58518", linestyle=":", linewidth=1.8, label=f"Median={np.median(target):.3f}"
    )
    ax_target.set_xlabel(target_column)
    ax_target.set_ylabel("Sample Count")
    ax_target.set_title(f"Stage 1: Target Distribution (n={len(target)})")
    ax_target.legend(frameon=False)

    return _save_figure(plt, fig, output_dir / "stage1_data_overview.png")


# =============================================================================
# Stage 2: Exploratory 2D PCA Latent Space Projection
# =============================================================================
def run_stage2_pca(
    stage1: Stage1DataContract,
    pca_config: PcaConfig,
    output_dir: Path,
    headless: bool,
) -> Stage2PcaContract:
    """Encode, standardize, and project features into 2D PCA latent space for exploration."""
    # Exploratory only: PCA is kept completely separate from Stage 4 CV pipelines (zero leakage).
    num_cols = list(stage1.numeric_columns) + list(stage1.boolean_columns)
    preprocessor = _build_preprocessor(num_cols, stage1.categorical_specs, scale_numeric=True, poly_degree=None)
    encoded = preprocessor.fit_transform(stage1.dataframe[list(stage1.feature_columns)])
    feature_names = _get_transformed_names(preprocessor, num_cols)

    # Fit PCA with up to 2 components (guarded if dataset has fewer than 2 columns/rows).
    n_comp = min(pca_config.n_components, encoded.shape[0], encoded.shape[1])
    pca = PCA(n_components=n_comp)
    coords = pca.fit_transform(encoded)
    variance_ratio = tuple(float(v) for v in pca.explained_variance_ratio_)

    # Build exported latent coordinates and feature loading tables.
    latent_df = pd.DataFrame(coords, columns=[f"PC{i + 1}" for i in range(n_comp)])
    latent_df[stage1.target_column] = stage1.dataframe[stage1.target_column].to_numpy(dtype=float)
    loadings_df = pd.DataFrame(pca.components_.T, index=feature_names, columns=[f"PC{i + 1}" for i in range(n_comp)])
    loadings_df["magnitude"] = np.sqrt((loadings_df[[f"PC{i + 1}" for i in range(n_comp)]] ** 2).sum(axis=1))
    loadings_df = loadings_df.sort_values("magnitude", ascending=False)

    output_dir.mkdir(parents=True, exist_ok=True)
    latent_df.to_csv(output_dir / "pca_latent_coords.csv", index=False)
    loadings_df.to_csv(output_dir / "pca_loadings.csv", index_label="encoded_feature")
    figure_path = _plot_stage2_pca(
        latent_df, loadings_df, variance_ratio, stage1.target_column, pca_config, output_dir, headless
    )
    LOGGER.info(
        "Stage 2 PCA explained variance: %s (total=%.1f%%).",
        ", ".join(f"PC{i + 1}={v * 100:.1f}%" for i, v in enumerate(variance_ratio)),
        sum(variance_ratio) * 100.0,
    )
    return Stage2PcaContract(latent_df, variance_ratio, loadings_df, figure_path)


def _plot_stage2_pca(
    latent_df: pd.DataFrame,
    loadings_df: pd.DataFrame,
    variance_ratio: tuple[float, ...],
    target_column: str,
    pca_config: PcaConfig,
    output_dir: Path,
    headless: bool,
) -> Path:
    """Plot 2D PCA latent space scatter colored by stress with top loading vectors."""
    # Figure: Samples projected onto the top two principal components (PC1 vs PC2), colored by
    #   target stress, with arrows showing the highest-magnitude feature loadings scaled to view.
    # Expected: Smooth color gradient across the point cloud if stress varies systematically with
    #   the dominant process directions, and moderate-to-high combined explained variance.
    # Watch for: Isolated outlier clusters (potential bad runs or domain gaps), low total explained
    #   variance (<40%, meaning nonlinear/high-D structure dominates), or mixed colors indicating
    #   non-linear or higher-component drivers that linear PCA cannot separate in 2D.
    plt = _get_pyplot(headless)
    fig, ax = plt.subplots(figsize=(8.6, 6.4))

    pc2_values = latent_df["PC2"] if "PC2" in latent_df.columns else np.zeros(len(latent_df))
    scatter = ax.scatter(
        latent_df["PC1"],
        pc2_values,
        c=latent_df[target_column],
        cmap="viridis",
        s=52,
        alpha=0.88,
        edgecolors="k",
        linewidths=0.35,
    )
    cbar = fig.colorbar(scatter, ax=ax)
    cbar.set_label(target_column)

    # Draw scaled loading arrows for top encoded features so PC axes are physically interpretable.
    if "PC2" in loadings_df.columns:
        _annotate_pca_loadings(ax, latent_df, loadings_df, pca_config.top_loadings_to_plot)

    var1 = variance_ratio[0] * 100.0
    var2 = variance_ratio[1] * 100.0 if len(variance_ratio) > 1 else 0.0
    ax.axhline(0.0, color="#999999", linewidth=0.7, linestyle="--")
    ax.axvline(0.0, color="#999999", linewidth=0.7, linestyle="--")
    ax.set_xlabel(f"PC1 ({var1:.1f}% variance explained)")
    ax.set_ylabel(f"PC2 ({var2:.1f}% variance explained)")
    ax.set_title(f"Stage 2: 2D PCA Latent Space (Total Explained = {var1 + var2:.1f}%)")
    return _save_figure(plt, fig, output_dir / "stage2_pca_latent_space.png")


def _annotate_pca_loadings(
    ax: Any,
    latent_df: pd.DataFrame,
    loadings_df: pd.DataFrame,
    top_k: int,
) -> None:
    """Overlay scaled loading arrows for the top-k encoded features on the PC1-PC2 scatter."""
    span = max(float(latent_df["PC1"].abs().max()), float(latent_df["PC2"].abs().max()), 1.0)
    scale = 0.72 * span
    for feat_name, row in loadings_df.head(top_k).iterrows():
        dx = float(row["PC1"]) * scale
        dy = float(row["PC2"]) * scale
        ax.arrow(0.0, 0.0, dx, dy, color="#E45756", alpha=0.75, width=0.015 * span * 0.2, head_width=0.06 * span)
        ax.text(dx * 1.12, dy * 1.12, str(feat_name), fontsize=8.0, color="#B22222", ha="center", va="center")


# =============================================================================
# Stage 3: Feature Correlation & Influence Analysis
# =============================================================================
def run_stage3_correlation(
    stage1: Stage1DataContract,
    corr_config: CorrelationConfig,
    output_dir: Path,
    headless: bool,
) -> Stage3CorrelationContract:
    """Score numeric, boolean, one-hot, and multi-hot influence against target stress."""
    frame = stage1.dataframe
    target = frame[stage1.target_column].to_numpy(dtype=float)
    cat_map = {spec.column: spec for spec in stage1.categorical_specs}

    # Score every feature with a unified [0, 1] influence metric compatible across dtypes.
    rows = [
        _score_feature_influence(col, frame[col], target, cat_map.get(col), corr_config.low_influence_threshold)
        for col in stage1.feature_columns
    ]
    corr_table = pd.DataFrame(rows).sort_values("influence_score", ascending=False).reset_index(drop=True)

    # Optionally drop flagged low-influence columns; never allow leaving zero features.
    active, dropped = _select_active_features(stage1.feature_columns, corr_table, corr_config.auto_drop_features)
    numeric_matrix = _numeric_corr_matrix(frame, stage1)

    output_dir.mkdir(parents=True, exist_ok=True)
    corr_table.to_csv(output_dir / "feature_correlation.csv", index=False)
    figure_path = _plot_stage3_correlation(corr_table, numeric_matrix, corr_config, output_dir, headless)
    LOGGER.info(
        "Stage 3 correlation: %d active, %d dropped (auto_drop=%s, threshold=%.2f).",
        len(active),
        len(dropped),
        corr_config.auto_drop_features,
        corr_config.low_influence_threshold,
    )
    return Stage3CorrelationContract(corr_table, numeric_matrix, active, dropped, figure_path)


def _score_feature_influence(
    col: str,
    series: pd.Series,
    target: NDArray[np.float64],
    cat_spec: ResolvedCategorySpec | None,
    threshold: float,
) -> dict[str, Any]:
    """Compute dtype-appropriate correlation/influence statistics for one feature."""
    if cat_spec is None:
        return _score_numeric_influence(col, series, target, threshold)
    if cat_spec.encoding == "one_hot":
        eta, is_const = _correlation_ratio(series, target)
        return _influence_row(col, "one_hot_eta", np.nan, np.nan, eta, is_const, eta < threshold)
    max_r, is_const = _multi_hot_max_abs_corr(series, target, cat_spec)
    return _influence_row(col, "multi_hot_max_abs_r", max_r, np.nan, max_r, is_const, max_r < threshold)


def _score_numeric_influence(
    col: str,
    series: pd.Series,
    target: NDArray[np.float64],
    threshold: float,
) -> dict[str, Any]:
    """Compute Pearson r and Spearman rho for numeric/boolean features safely."""
    values = series.to_numpy(dtype=float)
    valid = np.isfinite(values) & np.isfinite(target)
    xv, yv = values[valid], target[valid]
    if len(xv) < 3 or np.all(xv == xv[0]) or np.all(yv == yv[0]):
        return _influence_row(col, "pearson_spearman", 0.0, 0.0, 0.0, True, True)
    r_val = float(pearsonr(xv, yv).statistic)
    rho_val = float(spearmanr(xv, yv).statistic)
    score = max(abs(r_val), abs(rho_val))
    return _influence_row(col, "pearson_spearman", r_val, rho_val, score, False, score < threshold)


def _correlation_ratio(series: pd.Series, target: NDArray[np.float64]) -> tuple[float, bool]:
    """Compute categorical correlation ratio eta in [0, 1] against a numeric target."""
    labels = series.fillna("<MISSING>").astype(str)
    unique_labels = labels.unique()
    if len(unique_labels) < 2 or np.all(target == target[0]):
        return 0.0, True
    grand_mean = float(np.mean(target))
    total_ss = float(np.sum((target - grand_mean) ** 2))
    between_ss = sum(
        float(np.sum(labels == lbl)) * (float(np.mean(target[labels == lbl])) - grand_mean) ** 2
        for lbl in unique_labels
    )
    return float(np.sqrt(np.clip(between_ss / total_ss, 0.0, 1.0))), False


def _multi_hot_max_abs_corr(
    series: pd.Series,
    target: NDArray[np.float64],
    spec: ResolvedCategorySpec,
) -> tuple[float, bool]:
    """Compute maximum |Pearson r| across multi-hot binary indicator columns."""
    matrix = _encode_multi_hot(series, spec.categories, spec.delimiter or ";")
    scores = [_binary_abs_corr(matrix[:, col_idx], target) for col_idx in range(matrix.shape[1])]
    if not scores:
        return 0.0, True
    best = max(scores)
    return best, best == 0.0


def _binary_abs_corr(col: NDArray[np.float64], target: NDArray[np.float64]) -> float:
    """Return |Pearson r| for one binary column, returning 0.0 when constant."""
    if np.all(col == col[0]) or np.all(target == target[0]):
        return 0.0
    return abs(float(pearsonr(col, target).statistic))


def _influence_row(
    col: str,
    metric: str,
    pearson_r: float,
    spearman_rho: float,
    score: float,
    is_constant: bool,
    low_influence: bool,
) -> dict[str, Any]:
    """Construct a standardized row dictionary for feature_correlation.csv."""
    return {
        "feature": col,
        "metric": metric,
        "pearson_r": round(float(pearson_r), 4) if np.isfinite(pearson_r) else np.nan,
        "spearman_rho": round(float(spearman_rho), 4) if np.isfinite(spearman_rho) else np.nan,
        "influence_score": round(float(score), 4),
        "is_constant": bool(is_constant),
        "low_influence": bool(is_constant or low_influence),
    }


def _select_active_features(
    all_features: tuple[str, ...],
    corr_table: pd.DataFrame,
    auto_drop: bool,
) -> tuple[tuple[str, ...], tuple[str, ...]]:
    """Keep all features or remove low-influence columns when auto_drop is enabled."""
    if not auto_drop:
        return all_features, ()
    dropped_set = set(corr_table.loc[corr_table["low_influence"], "feature"].tolist())
    active = tuple(col for col in all_features if col not in dropped_set)
    dropped = tuple(col for col in all_features if col in dropped_set)
    if not active:
        raise ValueError(
            "auto_drop_features removed all features. Lower correlation.low_influence_threshold or disable auto-drop."
        )
    return active, dropped


def _numeric_corr_matrix(frame: pd.DataFrame, stage1: Stage1DataContract) -> pd.DataFrame:
    """Compute Pearson correlation matrix over numeric, boolean, and target columns."""
    cols = list(stage1.numeric_columns) + list(stage1.boolean_columns) + [stage1.target_column]
    return frame[cols].astype(float).corr(method="pearson").fillna(0.0)


def _plot_stage3_correlation(
    corr_table: pd.DataFrame,
    numeric_matrix: pd.DataFrame,
    corr_config: CorrelationConfig,
    output_dir: Path,
    headless: bool,
) -> Path:
    """Plot unified feature influence bar chart alongside numeric correlation heatmap."""
    # Figure: Left panel ranks all features by unified influence score (max|r,rho|, eta, or
    #   multi-hot max|r|) with the low-influence threshold dashed line; right panel shows the
    #   pairwise Pearson correlation heatmap for numeric, boolean, and target columns.
    # Expected: True drivers sit well above the threshold while noise columns fall below it;
    #   off-diagonal feature-feature correlations stay moderate to avoid severe collinearity.
    # Watch for: High feature-feature |r| (>0.85, collinearity affecting linear models), or
    #   low linear r on a feature that actually has a strong U-shaped/quadratic effect on stress
    #   (verify with Stage 5 SHAP before dropping).
    plt = _get_pyplot(headless)
    fig, (ax_bar, ax_heat) = plt.subplots(1, 2, figsize=(13.6, 5.2), gridspec_kw={"width_ratios": [1.0, 1.15]})

    colors = ["#E45756" if flag else "#4C78A8" for flag in corr_table["low_influence"]]
    ax_bar.barh(corr_table["feature"], corr_table["influence_score"], color=colors, edgecolor="white")
    ax_bar.axvline(
        corr_config.low_influence_threshold,
        color="#222222",
        linestyle="--",
        linewidth=1.5,
        label=f"Threshold={corr_config.low_influence_threshold:.2f}",
    )
    ax_bar.set_xlabel("Influence Score (max|r,rho| / eta)")
    ax_bar.set_title("Stage 3: Feature Influence vs Target")
    ax_bar.set_xlim(0.0, 1.05)
    ax_bar.invert_yaxis()
    ax_bar.legend(frameon=False, loc="lower right")

    _draw_corr_heatmap(ax_heat, numeric_matrix)
    return _save_figure(plt, fig, output_dir / "stage3_correlation_analysis.png")


def _draw_corr_heatmap(ax: Any, matrix: pd.DataFrame) -> None:
    """Render annotated diverging Pearson correlation heatmap on the given axis."""
    values = matrix.to_numpy(dtype=float)
    image = ax.imshow(values, cmap="coolwarm", vmin=-1.0, vmax=1.0)
    names = list(matrix.columns)
    ax.set_xticks(range(len(names)))
    ax.set_yticks(range(len(names)))
    ax.set_xticklabels(names, rotation=35, ha="right", fontsize=8.5)
    ax.set_yticklabels(names, fontsize=8.5)
    ax.set_title("Stage 3: Numeric Pearson Correlation Matrix")
    for r_idx in range(len(names)):
        for c_idx in range(len(names)):
            ax.text(c_idx, r_idx, f"{values[r_idx, c_idx]:.2f}", ha="center", va="center", fontsize=7.5)
    ax.figure.colorbar(image, ax=ax, fraction=0.046, pad=0.04)


# =============================================================================
# Stage 4: Model Registry, Fold-Local Preprocessing, CV Evaluation & Residuals
# =============================================================================
def _build_preprocessor(
    numeric_cols: list[str],
    categorical_specs: tuple[ResolvedCategorySpec, ...],
    scale_numeric: bool,
    poly_degree: int | None,
) -> ColumnTransformer:
    """Create a fold-local ColumnTransformer with optional poly expansion and scaling."""
    transformers: list[tuple[str, Any, list[str]]] = []
    if numeric_cols:
        steps: list[tuple[str, Any]] = [("imputer", SimpleImputer(strategy="median"))]
        if poly_degree is not None:
            steps.append(("poly", PolynomialFeatures(degree=poly_degree, include_bias=False)))
        if scale_numeric:
            steps.append(("scaler", StandardScaler()))
        transformers.append(("numeric", Pipeline(steps), list(numeric_cols)))
    if categorical_specs:
        cat_cols = [spec.column for spec in categorical_specs]
        transformers.append(("categorical", CategoryHotEncoder(categorical_specs), cat_cols))
    return ColumnTransformer(transformers=transformers, remainder="drop", sparse_threshold=0.0)


def _get_transformed_names(preprocessor: ColumnTransformer, numeric_cols: list[str]) -> list[str]:
    """Return ordered transformed column names emitted by a fitted preprocessor."""
    names: list[str] = []
    if numeric_cols:
        num_pipe: Pipeline = preprocessor.named_transformers_["numeric"]
        if "poly" in num_pipe.named_steps:
            names.extend(num_pipe.named_steps["poly"].get_feature_names_out(numeric_cols).tolist())
        else:
            names.extend(numeric_cols)
    if "categorical" in preprocessor.named_transformers_:
        cat_enc: CategoryHotEncoder = preprocessor.named_transformers_["categorical"]
        names.extend(cat_enc.feature_names_)
    return names


def build_model_pipeline(
    model_name: ModelName,
    numeric_cols: list[str],
    categorical_specs: tuple[ResolvedCategorySpec, ...],
    models_config: ModelsConfig,
    random_seed: int,
) -> Pipeline:
    """Assemble preprocessing + deterministic CPU regressor pipeline for one model."""
    needs_scaling = model_name in ("elastic_net", "elastic_net_poly", "knn", "svr")
    poly_degree = models_config.elastic_net_poly.poly_degree if model_name == "elastic_net_poly" else None
    preprocessor = _build_preprocessor(numeric_cols, categorical_specs, needs_scaling, poly_degree)
    estimator = _create_estimator(model_name, models_config, random_seed)
    return Pipeline([("preprocessor", preprocessor), ("model", estimator)])


def _create_estimator(model_name: ModelName, cfg: ModelsConfig, seed: int) -> Any:
    """Instantiate one of the 8 supported regression estimators from validated config."""
    factories = {
        "elastic_net": lambda: _make_elastic_net(cfg.elastic_net, seed),
        "elastic_net_poly": lambda: _make_elastic_net(cfg.elastic_net_poly, seed),
        "knn": lambda: KNeighborsRegressor(
            n_neighbors=cfg.knn.n_neighbors, weights=cfg.knn.weights, p=cfg.knn.p, n_jobs=1
        ),
        "svr": lambda: SVR(C=cfg.svr.C, epsilon=cfg.svr.epsilon, kernel=cfg.svr.kernel, gamma=cfg.svr.gamma),
        "random_forest": lambda: RandomForestRegressor(
            n_estimators=cfg.random_forest.n_estimators,
            min_samples_leaf=cfg.random_forest.min_samples_leaf,
            max_depth=cfg.random_forest.max_depth,
            random_state=seed,
            n_jobs=1,
        ),
        "catboost": lambda: catboost.CatBoostRegressor(
            iterations=cfg.catboost.iterations,
            learning_rate=cfg.catboost.learning_rate,
            depth=cfg.catboost.depth,
            l2_leaf_reg=cfg.catboost.l2_leaf_reg,
            random_seed=seed,
            thread_count=1,
            verbose=0,
            allow_writing_files=False,
        ),
        "xgboost": lambda: xgb.XGBRegressor(
            n_estimators=cfg.xgboost.n_estimators,
            learning_rate=cfg.xgboost.learning_rate,
            max_depth=cfg.xgboost.max_depth,
            reg_alpha=cfg.xgboost.reg_alpha,
            reg_lambda=cfg.xgboost.reg_lambda,
            subsample=cfg.xgboost.subsample,
            colsample_bytree=cfg.xgboost.colsample_bytree,
            random_state=seed,
            n_jobs=1,
            verbosity=0,
        ),
        "lightgbm": lambda: lgb.LGBMRegressor(
            n_estimators=cfg.lightgbm.n_estimators,
            learning_rate=cfg.lightgbm.learning_rate,
            num_leaves=cfg.lightgbm.num_leaves,
            min_child_samples=cfg.lightgbm.min_child_samples,
            reg_alpha=cfg.lightgbm.reg_alpha,
            reg_lambda=cfg.lightgbm.reg_lambda,
            random_state=seed,
            n_jobs=1,
            verbose=-1,
        ),
    }
    return factories[model_name]()


def _make_elastic_net(params: ElasticNetParams, seed: int) -> ElasticNet:
    """Create a deterministic ElasticNet regressor from validated parameters."""
    return ElasticNet(
        alpha=params.alpha,
        l1_ratio=params.l1_ratio,
        max_iter=params.max_iter,
        tol=params.tol,
        random_state=seed,
    )


def run_stage4_training(
    stage1: Stage1DataContract,
    stage3: Stage3CorrelationContract,
    cv_config: CrossValidationConfig,
    models_config: ModelsConfig,
    output_dir: Path,
    headless: bool,
) -> Stage4TrainingContract:
    """Run K-Fold or LOO cross-validation for selected models, compute metrics, and plot diagnostics."""
    active_features = stage3.active_features
    all_numeric = list(stage1.numeric_columns) + list(stage1.boolean_columns)
    active_numeric = tuple(col for col in all_numeric if col in active_features)
    active_cats = tuple(spec for spec in stage1.categorical_specs if spec.column in active_features)
    X_all = stage1.dataframe[list(active_features)]
    y_all = stage1.dataframe[stage1.target_column].to_numpy(dtype=float)

    # Validate CV splitter and KNN neighborhood compatibility before fitting any model.
    splits = _build_cv_splits(len(y_all), cv_config)
    _validate_knn_fold_size(splits, models_config)

    # Evaluate every selected model on identical outer splits for fair comparison (MAE, RMSE, R^2).
    metric_rows: list[dict[str, Any]] = []
    oof_dict: dict[str, Any] = {"row_index": np.arange(len(y_all)), "y_true": y_all}
    residual_dict: dict[str, Any] = {"row_index": np.arange(len(y_all)), "y_true": y_all}
    for model_name in models_config.selected:
        y_oof, fold_maes, fold_rmses = _cross_validate_model(
            model_name, X_all, y_all, splits, active_numeric, active_cats, models_config, cv_config.random_seed
        )
        metric_rows.append(_summarize_cv_metrics(model_name, cv_config.method, y_all, y_oof, fold_maes, fold_rmses))
        oof_dict[model_name] = y_oof
        residual_dict[model_name] = y_oof - y_all

    # Select winner by lowest pooled OOF MAE and refit on all labeled rows for Stages 5 and 6.
    metrics_df = pd.DataFrame(metric_rows).sort_values("oof_mae", ascending=True).reset_index(drop=True)
    oof_df = pd.DataFrame(oof_dict)
    residuals_df = pd.DataFrame(residual_dict)
    best_name: ModelName = metrics_df.iloc[0]["model"]
    best_pipeline = build_model_pipeline(
        best_name, list(active_numeric), active_cats, models_config, cv_config.random_seed
    )
    best_pipeline.fit(X_all, y_all)

    # Save tables and emit both mandatory Stage 4 diagnostic figures.
    output_dir.mkdir(parents=True, exist_ok=True)
    metrics_df.to_csv(output_dir / "cv_metrics.csv", index=False)
    oof_df.to_csv(output_dir / "oof_predictions.csv", index=False)
    parity_path = _plot_stage4_parity(metrics_df, oof_df, stage1.target_column, output_dir, headless)
    residual_path = _plot_stage4_residuals(metrics_df, oof_df, residuals_df, output_dir, headless)
    LOGGER.info(
        "Stage 4 best model: %s (OOF MAE=%.4f, CV MAE=%.4f+/-%.4f, OOF RMSE=%.4f, OOF R^2=%s).",
        best_name,
        metrics_df.iloc[0]["oof_mae"],
        metrics_df.iloc[0]["cv_mae_mean"],
        metrics_df.iloc[0]["cv_mae_std"],
        metrics_df.iloc[0]["oof_rmse"],
        metrics_df.iloc[0]["oof_r2"],
    )
    return Stage4TrainingContract(
        cv_metrics_table=metrics_df,
        oof_predictions=oof_df,
        residuals=residuals_df,
        best_model_name=best_name,
        best_fitted_pipeline=best_pipeline,
        active_features=active_features,
        active_numeric_columns=active_numeric,
        active_categorical_specs=active_cats,
        parity_figure_path=parity_path,
        residual_figure_path=residual_path,
    )


def _build_cv_splits(
    n_samples: int,
    cv_config: CrossValidationConfig,
) -> list[tuple[NDArray[np.intp], NDArray[np.intp]]]:
    """Generate deterministic K-Fold or LOO train/validation index pairs."""
    if cv_config.method == "loo":
        return list(LeaveOneOut().split(np.arange(n_samples)))
    if cv_config.n_splits > n_samples:
        raise ValueError(
            f"n_splits={cv_config.n_splits} exceeds available sample count n_samples={n_samples}."
        )
    splitter = KFold(
        n_splits=cv_config.n_splits,
        shuffle=cv_config.shuffle,
        random_state=cv_config.random_seed if cv_config.shuffle else None,
    )
    return list(splitter.split(np.arange(n_samples)))


def _validate_knn_fold_size(
    splits: list[tuple[NDArray[np.intp], NDArray[np.intp]]],
    models_config: ModelsConfig,
) -> None:
    """Verify KNN n_neighbors fits inside the smallest CV training fold."""
    if "knn" not in models_config.selected:
        return
    min_train = min(len(train_idx) for train_idx, _ in splits)
    if models_config.knn.n_neighbors > min_train:
        raise ValueError(
            f"knn.n_neighbors={models_config.knn.n_neighbors} exceeds minimum CV train fold size {min_train}."
        )


def _cross_validate_model(
    model_name: ModelName,
    X_all: pd.DataFrame,
    y_all: NDArray[np.float64],
    splits: list[tuple[NDArray[np.intp], NDArray[np.intp]]],
    active_numeric: tuple[str, ...],
    active_cats: tuple[ResolvedCategorySpec, ...],
    models_config: ModelsConfig,
    seed: int,
) -> tuple[NDArray[np.float64], list[float], list[float]]:
    """Train one model across all folds and return OOF predictions and fold error lists."""
    y_oof = np.full(len(y_all), np.nan, dtype=float)
    fold_maes: list[float] = []
    fold_rmses: list[float] = []
    for train_idx, val_idx in splits:
        pipe = build_model_pipeline(model_name, list(active_numeric), active_cats, models_config, seed)
        pipe.fit(X_all.iloc[train_idx], y_all[train_idx])
        preds = np.asarray(pipe.predict(X_all.iloc[val_idx]), dtype=float)
        y_oof[val_idx] = preds
        fold_maes.append(float(mean_absolute_error(y_all[val_idx], preds)))
        fold_rmses.append(float(root_mean_squared_error(y_all[val_idx], preds)))
    return y_oof, fold_maes, fold_rmses


def _summarize_cv_metrics(
    model_name: ModelName,
    cv_method: str,
    y_true: NDArray[np.float64],
    y_oof: NDArray[np.float64],
    fold_maes: list[float],
    fold_rmses: list[float],
) -> dict[str, Any]:
    """Aggregate pooled OOF metrics and fold-level variation (no MAPE)."""
    r2_val = float(r2_score(y_true, y_oof, force_finite=False)) if np.var(y_true) > 0 else np.nan
    return {
        "model": model_name,
        "cv_method": cv_method,
        "n_folds": len(fold_maes),
        "oof_mae": float(mean_absolute_error(y_true, y_oof)),
        "cv_mae_mean": float(np.mean(fold_maes)),
        "cv_mae_std": float(np.std(fold_maes, ddof=1)) if len(fold_maes) > 1 else 0.0,
        "oof_rmse": float(root_mean_squared_error(y_true, y_oof)),
        "cv_rmse_mean": float(np.mean(fold_rmses)),
        "cv_rmse_std": float(np.std(fold_rmses, ddof=1)) if len(fold_rmses) > 1 else 0.0,
        "oof_r2": r2_val if np.isfinite(r2_val) else np.nan,
    }


def _grid_shape(n_items: int) -> tuple[int, int]:
    """Pick a compact subplot grid shape for n_items panels."""
    n_cols = min(4, max(1, int(np.ceil(np.sqrt(n_items)))))
    n_rows = int(np.ceil(n_items / n_cols))
    return n_rows, n_cols


def _plot_stage4_parity(
    metrics_df: pd.DataFrame,
    oof_df: pd.DataFrame,
    target_column: str,
    output_dir: Path,
    headless: bool,
) -> Path:
    """Render Truth vs OOF Predicted parity scatter plots for every selected model."""
    # Figure: One parity subplot per evaluated model showing held-out OOF predictions vs measured
    #   target stress, with the dashed y = x ideal diagonal and MAE +/- std, RMSE, and R^2 text.
    # Expected: Points hug the y = x line uniformly across the full negative-to-positive range,
    #   with high R^2 and small CV error std.
    # Watch for: Systematic flattening at the negative/positive tails (tree models cannot easily
    #   extrapolate extremes), large vertical outliers, or high fold-to-fold MAE std.
    plt = _get_pyplot(headless)
    n_models = len(metrics_df)
    n_rows, n_cols = _grid_shape(n_models)
    fig, axes = plt.subplots(n_rows, n_cols, figsize=(4.2 * n_cols, 4.0 * n_rows), squeeze=False)
    y_true = oof_df["y_true"].to_numpy(dtype=float)
    low, high = float(y_true.min()), float(y_true.max())
    pad = 0.06 * max(high - low, 1.0)

    for idx, row in metrics_df.iterrows():
        ax = axes[idx // n_cols][idx % n_cols]
        preds = oof_df[row["model"]].to_numpy(dtype=float)
        ax.scatter(y_true, preds, s=26, alpha=0.78, color="#4C78A8", edgecolors="white", linewidths=0.3)
        ax.plot([low - pad, high + pad], [low - pad, high + pad], "r--", linewidth=1.3, label="y = x")
        ax.set_title(
            f"{row['model']}\nMAE={row['oof_mae']:.3f}+/-{row['cv_mae_std']:.3f} | "
            f"RMSE={row['oof_rmse']:.3f} | R^2={row['oof_r2']:.3f}",
            fontsize=8.8,
        )
        ax.set_xlabel(f"True {target_column}")
        ax.set_ylabel(f"OOF Predicted {target_column}")
    _hide_unused_axes(axes, n_models)
    return _save_figure(plt, fig, output_dir / "stage4_truth_vs_predict.png")


def _plot_stage4_residuals(
    metrics_df: pd.DataFrame,
    oof_df: pd.DataFrame,
    residuals_df: pd.DataFrame,
    output_dir: Path,
    headless: bool,
) -> Path:
    """Render residual distribution histogram and residual-vs-predicted scatter per model."""
    # Figure: For each model, the top row plots the OOF residual (predicted - actual) histogram
    #   with a zero-error line and fitted Gaussian curve; the bottom row plots residuals vs
    #   predicted stress to expose bias and heteroscedasticity across the prediction range.
    # Expected: Symmetric bell-shaped residuals centered near zero with constant vertical spread
    #   across predicted stress values.
    # Watch for: Skewed/heavy-tailed histograms (unmodeled outliers or regime shifts), U-shaped
    #   residual bands (missing nonlinearity), or fanning spread (variance grows with stress).
    plt = _get_pyplot(headless)
    n_models = len(metrics_df)
    fig, axes = plt.subplots(2, n_models, figsize=(4.0 * n_models, 6.6), squeeze=False)
    for col_idx, row in metrics_df.iterrows():
        name = row["model"]
        resid = residuals_df[name].to_numpy(dtype=float)
        preds = oof_df[name].to_numpy(dtype=float)
        _draw_residual_pair(axes[0][col_idx], axes[1][col_idx], name, preds, resid)
    return _save_figure(plt, fig, output_dir / "stage4_residual_distribution.png")


def _draw_residual_pair(
    ax_hist: Any,
    ax_scat: Any,
    name: str,
    preds: NDArray[np.float64],
    resid: NDArray[np.float64],
) -> None:
    """Draw residual histogram with Gaussian fit and residual-vs-predicted scatter."""
    ax_hist.hist(resid, bins=min(20, max(7, len(resid) // 6)), density=True, color="#72B7B2", edgecolor="white")
    sigma = float(np.std(resid))
    if sigma > 1e-12:
        grid = np.linspace(float(resid.min()), float(resid.max()), 120)
        ax_hist.plot(grid, norm.pdf(grid, float(np.mean(resid)), sigma), color="#E45756", linewidth=1.6)
    ax_hist.axvline(0.0, color="#222222", linestyle="--", linewidth=1.2)
    ax_hist.set_title(f"{name}\nmean={np.mean(resid):.3f}, std={sigma:.3f}", fontsize=8.8)
    ax_hist.set_xlabel("Residual (Pred - True)")
    ax_hist.set_ylabel("Density")

    ax_scat.scatter(preds, resid, s=24, alpha=0.78, color="#F58518", edgecolors="white", linewidths=0.3)
    ax_scat.axhline(0.0, color="#222222", linestyle="--", linewidth=1.2)
    ax_scat.set_xlabel("OOF Predicted Stress")
    ax_scat.set_ylabel("Residual (Pred - True)")


def _hide_unused_axes(axes: Any, used_count: int) -> None:
    """Hide trailing empty subplot cells in a rectangular figure grid."""
    flat = axes.ravel()
    for axis in flat[used_count:]:
        axis.set_visible(False)


# =============================================================================
# Stage 5: Zero-Dependency SHAP Feature Importance Analysis
# =============================================================================
def run_stage5_shap(
    stage1: Stage1DataContract,
    stage4: Stage4TrainingContract,
    shap_config: ShapConfig,
    output_dir: Path,
    headless: bool,
) -> Stage5ShapContract:
    """Compute SHAP values for the winning model and aggregate back to original features."""
    rng = np.random.default_rng(shap_config.random_seed)
    X_all = stage1.dataframe[list(stage4.active_features)].reset_index(drop=True)
    bg_idx = _sample_indices(len(X_all), shap_config.max_background_samples, rng)
    ex_idx = _sample_indices(len(X_all), shap_config.max_explain_samples, rng)
    X_bg = X_all.iloc[bg_idx].reset_index(drop=True)
    X_ex = X_all.iloc[ex_idx].reset_index(drop=True)

    # Dispatch to exact native/linear SHAP where available, else coalition/permutation Shapley.
    shap_matrix, base_value, method = _dispatch_shap(stage4, X_bg, X_ex, shap_config, rng)
    shap_df = pd.DataFrame(shap_matrix, columns=list(stage4.active_features))
    summary_df = pd.DataFrame(
        {
            "feature": list(stage4.active_features),
            "mean_abs_shap": np.mean(np.abs(shap_matrix), axis=0),
            "mean_shap": np.mean(shap_matrix, axis=0),
            "std_shap": np.std(shap_matrix, axis=0),
        }
    ).sort_values("mean_abs_shap", ascending=False).reset_index(drop=True)

    output_dir.mkdir(parents=True, exist_ok=True)
    summary_df.to_csv(output_dir / "shap_importance.csv", index=False)
    figure_path = _plot_stage5_shap(summary_df, shap_df, stage4.best_model_name, method, output_dir, headless)
    LOGGER.info(
        "Stage 5 SHAP (%s, %s): top feature=%r (mean|SHAP|=%.4f).",
        stage4.best_model_name,
        method,
        summary_df.iloc[0]["feature"],
        summary_df.iloc[0]["mean_abs_shap"],
    )
    return Stage5ShapContract(shap_df, summary_df, float(base_value), method, figure_path)


def _sample_indices(n_total: int, max_count: int, rng: np.random.Generator) -> NDArray[np.intp]:
    """Return sorted reproducible indices capped at max_count."""
    if n_total <= max_count:
        return np.arange(n_total, dtype=np.intp)
    return np.sort(rng.choice(n_total, size=max_count, replace=False))


def _dispatch_shap(
    stage4: Stage4TrainingContract,
    X_bg: pd.DataFrame,
    X_ex: pd.DataFrame,
    shap_config: ShapConfig,
    rng: np.random.Generator,
) -> tuple[NDArray[np.float64], float, str]:
    """Select the exact or model-agnostic Shapley computation strategy for best_model_name."""
    name = stage4.best_model_name
    pipe = stage4.best_fitted_pipeline
    if name in ("xgboost", "lightgbm", "catboost", "elastic_net"):
        return _transformed_space_shap(name, pipe, stage4, X_bg, X_ex)
    return _original_space_shap(pipe, X_bg, X_ex, shap_config.mc_permutations, rng)


def _transformed_space_shap(
    model_name: ModelName,
    pipe: Pipeline,
    stage4: Stage4TrainingContract,
    X_bg: pd.DataFrame,
    X_ex: pd.DataFrame,
) -> tuple[NDArray[np.float64], float, str]:
    """Compute exact native TreeSHAP or linear SHAP and sum indicator columns to input names."""
    prep: ColumnTransformer = pipe.named_steps["preprocessor"]
    estimator = pipe.named_steps["model"]
    X_bg_t = np.asarray(prep.transform(X_bg), dtype=float)
    X_ex_t = np.asarray(prep.transform(X_ex), dtype=float)
    raw_shap, base_value, method = _compute_native_shap(model_name, estimator, X_bg_t, X_ex_t)
    groups = _transformed_feature_groups(prep, list(stage4.active_numeric_columns))
    aggregated = _aggregate_shap_by_group(raw_shap, groups, list(stage4.active_features))
    return aggregated, base_value, method


def _compute_native_shap(
    model_name: ModelName,
    estimator: Any,
    X_bg_t: NDArray[np.float64],
    X_ex_t: NDArray[np.float64],
) -> tuple[NDArray[np.float64], float, str]:
    """Run library-native SHAP (or exact linear formula) on transformed feature matrices."""
    if model_name == "xgboost":
        contribs = estimator.get_booster().predict(xgb.DMatrix(X_ex_t), pred_contribs=True)
        return contribs[:, :-1], float(np.mean(contribs[:, -1])), "xgboost_treeshap"
    if model_name == "lightgbm":
        contribs = np.asarray(estimator.predict(X_ex_t, pred_contrib=True), dtype=float)
        return contribs[:, :-1], float(np.mean(contribs[:, -1])), "lightgbm_treeshap"
    if model_name == "catboost":
        contribs = np.asarray(estimator.get_feature_importance(catboost.Pool(X_ex_t), type="ShapValues"), dtype=float)
        return contribs[:, :-1], float(np.mean(contribs[:, -1])), "catboost_treeshap"
    # Exact linear SHAP: phi_j(x) = w_j * (x_j - E[X_j]), base = b + w . E[X].
    bg_mean = np.mean(X_bg_t, axis=0)
    coef = np.asarray(estimator.coef_, dtype=float)
    return (X_ex_t - bg_mean) * coef, float(estimator.intercept_ + np.dot(coef, bg_mean)), "exact_linear_shap"


def _transformed_feature_groups(preprocessor: ColumnTransformer, numeric_cols: list[str]) -> list[str]:
    """Map every transformed column index back to its original input feature name."""
    groups = list(numeric_cols)
    if "categorical" in preprocessor.named_transformers_:
        cat_enc: CategoryHotEncoder = preprocessor.named_transformers_["categorical"]
        groups.extend(cat_enc.feature_groups_)
    return groups


def _aggregate_shap_by_group(
    raw_shap: NDArray[np.float64],
    groups: list[str],
    active_features: list[str],
) -> NDArray[np.float64]:
    """Sum encoded column SHAP values (e.g., one-hot / multi-hot) back to original columns."""
    out = np.zeros((raw_shap.shape[0], len(active_features)), dtype=float)
    feat_index = {name: idx for idx, name in enumerate(active_features)}
    for col_idx, group_name in enumerate(groups):
        out[:, feat_index[group_name]] += raw_shap[:, col_idx]
    return out


def _original_space_shap(
    pipe: Pipeline,
    X_bg: pd.DataFrame,
    X_ex: pd.DataFrame,
    mc_permutations: int,
    rng: np.random.Generator,
) -> tuple[NDArray[np.float64], float, str]:
    """Compute exact coalition (d<=7) or antithetic MC permutation Shapley in input space."""
    n_features = X_ex.shape[1]
    base_value = float(np.mean(pipe.predict(X_bg)))
    if n_features <= 7:
        values = _exact_coalition_shapley(pipe, X_bg, X_ex)
        return values, base_value, "exact_coalition_shapley"
    values = _antithetic_mc_shapley(pipe, X_bg, X_ex, mc_permutations, rng)
    return values, base_value, "antithetic_mc_shapley"


def _exact_coalition_shapley(pipe: Pipeline, X_bg: pd.DataFrame, X_ex: pd.DataFrame) -> NDArray[np.float64]:
    """Evaluate exact Shapley values over all 2^d subsets using background expectation."""
    d = X_ex.shape[1]
    n_ex = len(X_ex)
    subset_preds: dict[tuple[int, ...], NDArray[np.float64]] = {}
    for size in range(d + 1):
        for subset in itertools.combinations(range(d), size):
            subset_preds[subset] = _coalition_expectation(pipe, X_bg, X_ex, subset)
    return _combine_shapley_weights(subset_preds, n_ex, d)


def _coalition_expectation(
    pipe: Pipeline,
    X_bg: pd.DataFrame,
    X_ex: pd.DataFrame,
    subset: tuple[int, ...],
) -> NDArray[np.float64]:
    """Compute E_{bg}[f(x_subset, bg_complement)] for every row in X_ex."""
    n_bg, n_ex = len(X_bg), len(X_ex)
    tiled = pd.concat([X_bg] * n_ex, ignore_index=True)
    for col_idx in subset:
        col_name = X_ex.columns[col_idx]
        tiled[col_name] = np.repeat(X_ex[col_name].to_numpy(), n_bg)
    preds = np.asarray(pipe.predict(tiled), dtype=float).reshape(n_ex, n_bg)
    return preds.mean(axis=1)


def _combine_shapley_weights(
    subset_preds: dict[tuple[int, ...], NDArray[np.float64]],
    n_ex: int,
    n_features: int,
) -> NDArray[np.float64]:
    """Compute exact weighted marginal contributions from cached coalition expectations."""
    factorials = [_factorial(k) for k in range(n_features + 1)]
    shap_values = np.zeros((n_ex, n_features), dtype=float)
    for idx in range(n_features):
        others = [j for j in range(n_features) if j != idx]
        for size in range(n_features):
            weight = factorials[size] * factorials[n_features - size - 1] / factorials[n_features]
            for subset in itertools.combinations(others, size):
                with_idx = tuple(sorted(subset + (idx,)))
                shap_values[:, idx] += weight * (subset_preds[with_idx] - subset_preds[subset])
    return shap_values


def _factorial(n: int) -> float:
    """Compute n! cleanly without depending on deprecated numpy attributes."""
    result = 1.0
    for k in range(2, n + 1):
        result *= float(k)
    return result


def _antithetic_mc_shapley(
    pipe: Pipeline,
    X_bg: pd.DataFrame,
    X_ex: pd.DataFrame,
    mc_permutations: int,
    rng: np.random.Generator,
) -> NDArray[np.float64]:
    """Estimate Shapley values with antithetic paired permutations over background rows."""
    n_ex, n_features = X_ex.shape
    shap_values = np.zeros((n_ex, n_features), dtype=float)
    for _ in range(mc_permutations):
        perm = rng.permutation(n_features)
        shap_values += _accumulate_permutation(pipe, X_bg, X_ex, perm, rng)
        shap_values += _accumulate_permutation(pipe, X_bg, X_ex, perm[::-1], rng)
    return shap_values / (2.0 * mc_permutations)


def _accumulate_permutation(
    pipe: Pipeline,
    X_bg: pd.DataFrame,
    X_ex: pd.DataFrame,
    perm: NDArray[np.intp],
    rng: np.random.Generator,
) -> NDArray[np.float64]:
    """Walk one feature permutation and record marginal prediction changes per sample."""
    n_ex, n_features = X_ex.shape
    bg_rows = rng.integers(0, len(X_bg), size=n_ex)
    current = X_bg.iloc[bg_rows].reset_index(drop=True).copy()
    prev_pred = np.asarray(pipe.predict(current), dtype=float)
    contrib = np.zeros((n_ex, n_features), dtype=float)
    for col_idx in perm:
        col_name = X_ex.columns[col_idx]
        current[col_name] = X_ex[col_name].to_numpy()
        next_pred = np.asarray(pipe.predict(current), dtype=float)
        contrib[:, col_idx] = next_pred - prev_pred
        prev_pred = next_pred
    return contrib


def _plot_stage5_shap(
    summary_df: pd.DataFrame,
    shap_df: pd.DataFrame,
    model_name: str,
    method: str,
    output_dir: Path,
    headless: bool,
) -> Path:
    """Plot mean |SHAP| global importance bar chart and signed SHAP distribution scatter."""
    # Figure: Left panel ranks original input features by global mean |SHAP| contribution;
    #   right panel shows the signed SHAP value for each explained sample (positive raises stress,
    #   negative lowers stress toward the desired compressive regime).
    # Expected: True process drivers (temperature, thickness, key materials/treatments) dominate
    #   the top ranks, while noise features sit near zero on both panels.
    # Watch for: A supposedly physical driver ranking near zero (may indicate missed interactions
    #   or over-regularization), or a noise feature receiving large SHAP (possible overfitting).
    plt = _get_pyplot(headless)
    fig, (ax_bar, ax_dot) = plt.subplots(1, 2, figsize=(13.2, 5.2), gridspec_kw={"width_ratios": [1.0, 1.15]})

    ordered = summary_df["feature"].tolist()
    ax_bar.barh(ordered, summary_df["mean_abs_shap"], color="#4C78A8", edgecolor="white")
    ax_bar.set_xlabel("Mean |SHAP Value| (Stress Impact)")
    ax_bar.set_title(f"Stage 5: Global SHAP Importance ({model_name})")
    ax_bar.invert_yaxis()

    rng = np.random.default_rng(0)
    for row_idx, feat in enumerate(ordered):
        vals = shap_df[feat].to_numpy(dtype=float)
        jitter = rng.uniform(-0.22, 0.22, size=len(vals))
        ax_dot.scatter(vals, np.full(len(vals), row_idx) + jitter, s=22, alpha=0.68, color="#E45756")
    ax_dot.axvline(0.0, color="#222222", linestyle="--", linewidth=1.2)
    ax_dot.set_yticks(range(len(ordered)))
    ax_dot.set_yticklabels(ordered)
    ax_dot.invert_yaxis()
    ax_dot.set_xlabel("Signed SHAP Value (Shift in Predicted Stress)")
    ax_dot.set_title(f"Stage 5: Signed SHAP Spread ({method})")
    return _save_figure(plt, fig, output_dir / "stage5_shap_importance.png")


# =============================================================================
# Stage 6: Bayesian Optimization Inverse Search & Local Extremum Probe
# =============================================================================
@dataclass(frozen=True)
class _SearchSpace:
    """Internal numeric/categorical search domain and standardized data-distance reference."""

    active_features: tuple[str, ...]
    numeric_cols: tuple[str, ...]
    cat_specs: tuple[ResolvedCategorySpec, ...]
    numeric_bounds: dict[str, tuple[float, float]]
    fixed_features: dict[str, Any]
    free_numeric: tuple[str, ...]
    free_cats: tuple[ResolvedCategorySpec, ...]
    train_scaled: NDArray[np.float64]
    scaler_mean: NDArray[np.float64]
    scaler_std: NDArray[np.float64]
    distance_ref: float
    encoded_dim: int


def run_stage6_optimization(
    stage1: Stage1DataContract,
    stage4: Stage4TrainingContract,
    bo_config: BayesianOptConfig,
    output_dir: Path,
    headless: bool,
) -> Stage6OptimizationContract:
    """Search for minimum/target stress with drift penalty and verify local extremum."""
    if not bo_config.enabled:
        return _disabled_stage6_contract(output_dir)
    rng = np.random.default_rng(bo_config.random_seed)
    space = _build_search_space(stage1, stage4, bo_config)

    # Evaluate optional user seed recipe as Trial 0, then seeded Latin Hypercube exploration.
    history = _run_initial_trials(stage4.best_fitted_pipeline, space, bo_config, rng)

    # Iterative GP-EI optimization over penalized objective J(x).
    for _ in range(bo_config.n_iterations):
        next_point = _propose_next_bo_point(history, space, bo_config, rng)
        record = _evaluate_point(
            next_point, stage4.best_fitted_pipeline, space, bo_config, "bo_ei", len(history)
        )
        history.append(record)

    trials_df = _build_trials_dataframe(history, space.active_features)
    winner_row = min(history, key=lambda item: item["objective"])

    # Probe 1D numeric sweeps, categorical flips, and isotropic local cloud around the winner.
    probe_df, is_local_min, best_neighbor_delta = _probe_winner_neighborhood(
        winner_row, stage4.best_fitted_pipeline, space, bo_config, rng
    )
    best_solution = _build_best_solution(winner_row, stage4, bo_config, is_local_min, best_neighbor_delta)

    # Persist artifacts and generate both mandatory Stage 6 figures.
    output_dir.mkdir(parents=True, exist_ok=True)
    trials_df.to_csv(output_dir / "bo_trials.csv", index=False)
    probe_df.to_csv(output_dir / "bo_winner_neighborhood.csv", index=False)
    (output_dir / "bo_best_solution.json").write_text(json.dumps(best_solution, indent=2), encoding="utf-8")
    conv_path = _plot_stage6_convergence(trials_df, winner_row, bo_config, output_dir, headless)
    neigh_path = _plot_stage6_neighborhood(probe_df, winner_row, space, output_dir, headless)
    LOGGER.info(
        "Stage 6 BO winner: stress=%.4f, norm_dist=%.3f, objective=%.4f, local_minimum=%s.",
        winner_row["predicted_stress"],
        winner_row["normalized_distance"],
        winner_row["objective"],
        is_local_min,
    )
    return Stage6OptimizationContract(trials_df, best_solution, probe_df, is_local_min, conv_path, neigh_path)


def _disabled_stage6_contract(output_dir: Path) -> Stage6OptimizationContract:
    """Return an empty contract when Bayesian Optimization is disabled in config."""
    return Stage6OptimizationContract(
        trials_table=pd.DataFrame(),
        best_solution={"enabled": False},
        neighborhood_probe_table=pd.DataFrame(),
        is_local_minimum=False,
        convergence_figure_path=output_dir / "stage6_bo_convergence.png",
        neighborhood_figure_path=output_dir / "stage6_winner_neighborhood.png",
    )


def _build_search_space(
    stage1: Stage1DataContract,
    stage4: Stage4TrainingContract,
    bo_config: BayesianOptConfig,
) -> _SearchSpace:
    """Construct numeric bounds, free/fixed partitions, and standardized manifold reference."""
    frame = stage1.dataframe
    num_cols = stage4.active_numeric_columns
    cat_specs = stage4.active_categorical_specs
    bounds = _resolve_numeric_bounds(frame, num_cols, bo_config.feature_bounds)
    _validate_fixed_features(bo_config.fixed_features, stage4.active_features, bounds, cat_specs)
    free_num = tuple(col for col in num_cols if col not in bo_config.fixed_features)
    free_cats = tuple(spec for spec in cat_specs if spec.column not in bo_config.fixed_features)

    # Standardize training points so drift distance treats numeric and categorical axes evenly.
    raw_train = _encode_points_matrix(frame[list(stage4.active_features)], num_cols, cat_specs, bounds)
    scaler_mean = np.nanmean(raw_train, axis=0)
    raw_train = np.where(np.isnan(raw_train), scaler_mean, raw_train)
    scaler_std = np.where(np.std(raw_train, axis=0) > 1e-12, np.std(raw_train, axis=0), 1.0)
    train_scaled = (raw_train - scaler_mean) / scaler_std
    distance_ref = _median_nn_distance(train_scaled)
    encoded_dim = raw_train.shape[1]
    return _SearchSpace(
        stage4.active_features, num_cols, cat_specs, bounds, bo_config.fixed_features,
        free_num, free_cats, train_scaled, scaler_mean, scaler_std, distance_ref, encoded_dim,
    )


def _resolve_numeric_bounds(
    frame: pd.DataFrame,
    numeric_cols: tuple[str, ...],
    overrides: dict[str, tuple[float, float]],
) -> dict[str, tuple[float, float]]:
    """Derive [min, max] bounds from data, applying explicit user overrides where supplied."""
    bounds: dict[str, tuple[float, float]] = {}
    for col in numeric_cols:
        if col in overrides:
            bounds[col] = (float(overrides[col][0]), float(overrides[col][1]))
        else:
            vals = frame[col].dropna().to_numpy(dtype=float)
            lo, hi = float(vals.min()), float(vals.max())
            bounds[col] = (lo, hi if hi > lo else lo + 1.0)
    return bounds


def _validate_fixed_features(
    fixed: dict[str, Any],
    active_features: tuple[str, ...],
    bounds: dict[str, tuple[float, float]],
    cat_specs: tuple[ResolvedCategorySpec, ...],
) -> None:
    """Reject fixed_features entries pointing to unknown columns or out-of-range values."""
    cat_map = {spec.column: spec for spec in cat_specs}
    for name, value in fixed.items():
        if name not in active_features:
            raise ValueError(f"fixed_features[{name!r}] is not an active feature: {list(active_features)}.")
        if name in bounds:
            lo, hi = bounds[name]
            if not (lo <= float(value) <= hi):
                raise ValueError(f"fixed_features[{name!r}]={value} is outside bounds [{lo}, {hi}].")
        elif name in cat_map:
            _validate_category_value(name, value, cat_map[name])


def _validate_category_value(name: str, value: Any, spec: ResolvedCategorySpec) -> None:
    """Check one-hot or multi-hot string value against its resolved allowed categories."""
    if spec.encoding == "one_hot":
        if str(value).strip() not in spec.categories:
            raise ValueError(f"Feature {name!r}={value!r} not in allowed categories {list(spec.categories)}.")
        return
    if value is None or str(value).strip() == "":
        return
    tokens = [tok.strip() for tok in str(value).split(spec.delimiter or ";") if tok.strip()]
    unknown = sorted(set(tokens) - set(spec.categories))
    if unknown:
        raise ValueError(f"Feature {name!r} has unknown tokens {unknown}; allowed: {list(spec.categories)}.")


def _encode_points_matrix(
    frame: pd.DataFrame,
    numeric_cols: tuple[str, ...],
    cat_specs: tuple[ResolvedCategorySpec, ...],
    bounds: dict[str, tuple[float, float]],
) -> NDArray[np.float64]:
    """Encode feature rows into numeric [0,1] + indicator coordinates for GP and distance."""
    blocks: list[NDArray[np.float64]] = []
    if numeric_cols:
        scaled_cols = [
            (frame[col].to_numpy(dtype=float) - bounds[col][0]) / (bounds[col][1] - bounds[col][0])
            for col in numeric_cols
        ]
        blocks.append(np.column_stack(scaled_cols))
    for spec in cat_specs:
        blocks.append(_encode_spec_static(frame[spec.column], spec))
    return np.hstack(blocks)


def _encode_spec_static(series: pd.Series, spec: ResolvedCategorySpec) -> NDArray[np.float64]:
    """Encode one categorical column without needing a fitted encoder object."""
    if spec.encoding == "one_hot":
        return _encode_one_hot(series, spec.categories, spec.categories[0])
    return _encode_multi_hot(series, spec.categories, spec.delimiter or ";")


def _median_nn_distance(scaled_train: NDArray[np.float64]) -> float:
    """Compute median leave-one-out nearest-neighbor distance in standardized feature space."""
    if len(scaled_train) < 2:
        return 1.0
    dists = cdist(scaled_train, scaled_train)
    np.fill_diagonal(dists, np.inf)
    nn_dists = np.min(dists, axis=1)
    positive = nn_dists[nn_dists > 1e-12]
    return float(np.median(positive)) if len(positive) > 0 else 1.0


def _run_initial_trials(
    pipe: Pipeline,
    space: _SearchSpace,
    bo_config: BayesianOptConfig,
    rng: np.random.Generator,
) -> list[dict[str, Any]]:
    """Evaluate optional user seed point as Trial 0 plus Latin Hypercube random starts."""
    history: list[dict[str, Any]] = []
    if bo_config.initial_feature_point is not None:
        seed_point = _validate_seed_point(bo_config.initial_feature_point, space)
        history.append(_evaluate_point(seed_point, pipe, space, bo_config, "initial_seed", 0))
    for point in _sample_lhs_points(space, bo_config.n_initial_random, rng):
        history.append(_evaluate_point(point, pipe, space, bo_config, "lhs_random", len(history)))
    return history


def _validate_seed_point(raw_seed: dict[str, Any], space: _SearchSpace) -> dict[str, Any]:
    """Validate user-provided initial_feature_point and overlay fixed_features."""
    point = dict(raw_seed)
    point.update(space.fixed_features)
    missing = [col for col in space.active_features if col not in point]
    if missing:
        raise ValueError(f"initial_feature_point is missing active features: {missing}.")
    cat_map = {spec.column: spec for spec in space.cat_specs}
    for name in space.active_features:
        if name in space.numeric_bounds:
            lo, hi = space.numeric_bounds[name]
            point[name] = float(point[name])
            if not (lo <= point[name] <= hi):
                raise ValueError(f"initial_feature_point[{name!r}]={point[name]} outside bounds [{lo}, {hi}].")
        elif name in cat_map:
            _validate_category_value(name, point[name], cat_map[name])
    return {name: point[name] for name in space.active_features}


def _sample_lhs_points(
    space: _SearchSpace,
    n_points: int,
    rng: np.random.Generator,
) -> list[dict[str, Any]]:
    """Generate space-filling mixed numeric (LHS) + categorical candidate recipes."""
    n_num = len(space.free_numeric)
    unit = (
        qmc.LatinHypercube(d=n_num, seed=int(rng.integers(0, 2**31 - 1))).random(n_points)
        if n_num > 0
        else np.empty((n_points, 0))
    )
    points: list[dict[str, Any]] = []
    for row_idx in range(n_points):
        point = dict(space.fixed_features)
        for col_idx, name in enumerate(space.free_numeric):
            lo, hi = space.numeric_bounds[name]
            point[name] = float(lo + unit[row_idx, col_idx] * (hi - lo))
        for spec in space.free_cats:
            point[spec.column] = _sample_random_category(spec, rng)
        points.append({name: point[name] for name in space.active_features})
    return points


def _sample_random_category(spec: ResolvedCategorySpec, rng: np.random.Generator) -> str:
    """Sample one legal value for a one-hot or multi-hot categorical column."""
    if spec.encoding == "one_hot":
        return str(spec.categories[int(rng.integers(0, len(spec.categories)))])
    bits = rng.integers(0, 2, size=len(spec.categories))
    active = [cat for cat, bit in zip(spec.categories, bits) if bit == 1]
    return (spec.delimiter or ";").join(active)


def _evaluate_point(
    point: dict[str, Any],
    pipe: Pipeline,
    space: _SearchSpace,
    bo_config: BayesianOptConfig,
    source: str,
    trial_index: int,
) -> dict[str, Any]:
    """Predict stress, compute manifold drift penalty, and package one trial record."""
    row_df = pd.DataFrame([point], columns=list(space.active_features))
    pred = float(pipe.predict(row_df)[0])
    encoded = _encode_points_matrix(row_df, space.numeric_cols, space.cat_specs, space.numeric_bounds)[0]
    scaled = (encoded - space.scaler_mean) / space.scaler_std
    norm_dist = float(np.min(cdist(scaled[None, :], space.train_scaled)) / space.distance_ref)
    excess = max(0.0, norm_dist - bo_config.max_normalized_distance)
    penalty = float(bo_config.drift_penalty_weight * (excess ** 2))
    core = pred if bo_config.objective_mode == "minimize_stress" else abs(pred - float(bo_config.target_stress))
    return {
        "trial_index": trial_index,
        "source": source,
        "point": dict(point),
        "encoded": encoded,
        "predicted_stress": pred,
        "normalized_distance": norm_dist,
        "drift_penalty": penalty,
        "objective": float(core + penalty),
    }


def _propose_next_bo_point(
    history: list[dict[str, Any]],
    space: _SearchSpace,
    bo_config: BayesianOptConfig,
    rng: np.random.Generator,
) -> dict[str, Any]:
    """Fit Matern-5/2 GP surrogate and maximize Expected Improvement to choose next trial."""
    X_obs = np.vstack([item["encoded"] for item in history])
    y_obs = np.asarray([item["objective"] for item in history], dtype=float)
    kernel = ConstantKernel(1.0, (1e-3, 1e3)) * Matern(nu=2.5, length_scale=1.0, length_scale_bounds=(1e-2, 1e2))
    kernel = kernel + WhiteKernel(noise_level=1e-4, noise_level_bounds=(1e-8, 1e0))
    gp = GaussianProcessRegressor(
        kernel=kernel,
        normalize_y=True,
        random_state=int(rng.integers(0, 2**31 - 1)),
        n_restarts_optimizer=1,
    )
    gp.fit(X_obs, y_obs)

    # Screen a mixed candidate pool via EI, then polish top continuous candidates with L-BFGS-B.
    best_y = float(np.min(y_obs))
    pool = _sample_lhs_points(space, bo_config.candidate_pool_size, rng)
    pool_df = pd.DataFrame(pool, columns=list(space.active_features))
    X_pool = _encode_points_matrix(pool_df, space.numeric_cols, space.cat_specs, space.numeric_bounds)
    ei_scores = _expected_improvement(gp, X_pool, best_y, bo_config.exploration_xi)
    top_indices = np.argsort(ei_scores)[::-1][:5]
    return _refine_top_candidates(gp, pool, top_indices, ei_scores, space, best_y, bo_config.exploration_xi)


def _expected_improvement(
    gp: GaussianProcessRegressor,
    X_cand: NDArray[np.float64],
    best_y: float,
    xi: float,
) -> NDArray[np.float64]:
    """Compute minimization Expected Improvement EI(x) = E[max(0, best_y - xi - f(x))]."""
    mean, std = gp.predict(X_cand, return_std=True)
    safe_std = np.maximum(std, 1e-12)
    improvement = best_y - mean - xi
    z_score = improvement / safe_std
    ei = improvement * norm.cdf(z_score) + safe_std * norm.pdf(z_score)
    return np.where(std > 1e-12, np.maximum(ei, 0.0), 0.0)


def _refine_top_candidates(
    gp: GaussianProcessRegressor,
    pool: list[dict[str, Any]],
    top_indices: NDArray[np.intp],
    ei_scores: NDArray[np.float64],
    space: _SearchSpace,
    best_y: float,
    xi: float,
) -> dict[str, Any]:
    """Polish continuous coordinates of top EI candidates using bounded L-BFGS-B."""
    best_point = pool[int(top_indices[0])]
    best_ei = float(ei_scores[int(top_indices[0])])
    if not space.free_numeric:
        return best_point
    num_pos = [space.numeric_cols.index(name) for name in space.free_numeric]
    for idx in top_indices:
        cand = dict(pool[int(idx)])
        refined, score = _lbfgsb_polish(gp, cand, num_pos, space, best_y, xi)
        if score > best_ei:
            best_point, best_ei = refined, score
    return best_point


def _lbfgsb_polish(
    gp: GaussianProcessRegressor,
    candidate: dict[str, Any],
    num_pos: list[int],
    space: _SearchSpace,
    best_y: float,
    xi: float,
) -> tuple[dict[str, Any], float]:
    """Maximize EI over free numeric coordinates holding categorical choices fixed."""
    base_df = pd.DataFrame([candidate], columns=list(space.active_features))
    base_vec = _encode_points_matrix(base_df, space.numeric_cols, space.cat_specs, space.numeric_bounds)[0]

    def neg_ei(x_unit: NDArray[np.float64]) -> float:
        trial_vec = base_vec.copy()
        trial_vec[num_pos] = x_unit
        return -float(_expected_improvement(gp, trial_vec[None, :], best_y, xi)[0])

    result = minimize(neg_ei, base_vec[num_pos], method="L-BFGS-B", bounds=[(0.0, 1.0)] * len(num_pos))
    polished = dict(candidate)
    for local_idx, name in enumerate(space.free_numeric):
        lo, hi = space.numeric_bounds[name]
        polished[name] = float(lo + float(result.x[local_idx]) * (hi - lo))
    return polished, float(-result.fun)


def _build_trials_dataframe(history: list[dict[str, Any]], active_features: tuple[str, ...]) -> pd.DataFrame:
    """Flatten BO trial history dicts into a clean tabular DataFrame."""
    rows = []
    for item in history:
        row = {
            "trial_index": item["trial_index"],
            "source": item["source"],
            "predicted_stress": item["predicted_stress"],
            "normalized_distance": item["normalized_distance"],
            "drift_penalty": item["drift_penalty"],
            "objective": item["objective"],
        }
        row.update({name: item["point"][name] for name in active_features})
        rows.append(row)
    return pd.DataFrame(rows)


def _probe_winner_neighborhood(
    winner: dict[str, Any],
    pipe: Pipeline,
    space: _SearchSpace,
    bo_config: BayesianOptConfig,
    rng: np.random.Generator,
) -> tuple[pd.DataFrame, bool, float]:
    """Probe 1D numeric sweeps, categorical flips, and random cloud around the winner."""
    records: list[dict[str, Any]] = []
    # 1. 1D local sweeps across each free numeric feature.
    for name in space.free_numeric:
        records.extend(_sweep_numeric_feature(winner["point"], name, pipe, space, bo_config))
    # 2. Single categorical swaps/bit-flips across each free categorical feature.
    for spec in space.free_cats:
        records.extend(_flip_categorical_feature(winner["point"], spec, pipe, space, bo_config))
    # 3. Random isotropic multi-feature perturbations to check diagonal directions.
    records.extend(_sample_local_cloud(winner["point"], pipe, space, bo_config, rng))

    probe_df = pd.DataFrame(records)
    if probe_df.empty:
        return probe_df, True, 0.0
    deltas = probe_df["objective"].to_numpy(dtype=float) - float(winner["objective"])
    best_delta = float(np.min(deltas))
    return probe_df, bool(best_delta >= -1e-9), best_delta


def _sweep_numeric_feature(
    winner_point: dict[str, Any],
    name: str,
    pipe: Pipeline,
    space: _SearchSpace,
    bo_config: BayesianOptConfig,
) -> list[dict[str, Any]]:
    """Sweep one numeric feature within +/- neighborhood_fraction around the winner."""
    lo, hi = space.numeric_bounds[name]
    center = float(winner_point[name])
    half_width = bo_config.neighborhood_fraction * (hi - lo)
    grid = np.linspace(max(lo, center - half_width), min(hi, center + half_width), bo_config.neighborhood_grid_points)
    out = []
    for val in grid:
        pt = dict(winner_point)
        pt[name] = float(val)
        ev = _evaluate_point(pt, pipe, space, bo_config, "sweep_1d", -1)
        out.append(_probe_record("sweep_1d", name, float(val), ev))
    return out


def _flip_categorical_feature(
    winner_point: dict[str, Any],
    spec: ResolvedCategorySpec,
    pipe: Pipeline,
    space: _SearchSpace,
    bo_config: BayesianOptConfig,
) -> list[dict[str, Any]]:
    """Evaluate alternative one-hot categories or single-bit multi-hot flips."""
    current = str(winner_point[spec.column]).strip()
    candidates = _categorical_neighbors(current, spec)
    out = []
    for alt in candidates:
        pt = dict(winner_point)
        pt[spec.column] = alt
        ev = _evaluate_point(pt, pipe, space, bo_config, "cat_flip", -1)
        out.append(_probe_record("cat_flip", spec.column, alt, ev))
    return out


def _categorical_neighbors(current: str, spec: ResolvedCategorySpec) -> list[str]:
    """Enumerate alternate values for one-hot or single-toggle values for multi-hot."""
    if spec.encoding == "one_hot":
        return [cat for cat in spec.categories if cat != current]
    delim = spec.delimiter or ";"
    active = {tok.strip() for tok in current.split(delim) if tok.strip()}
    neighbors = []
    for cat in spec.categories:
        toggled = active ^ {cat}
        neighbors.append(delim.join(c for c in spec.categories if c in toggled))
    return neighbors


def _sample_local_cloud(
    winner_point: dict[str, Any],
    pipe: Pipeline,
    space: _SearchSpace,
    bo_config: BayesianOptConfig,
    rng: np.random.Generator,
) -> list[dict[str, Any]]:
    """Draw isotropic multi-feature numeric perturbations around the winner."""
    if not space.free_numeric:
        return []
    out = []
    for idx in range(bo_config.neighborhood_random_samples):
        pt = dict(winner_point)
        for name in space.free_numeric:
            lo, hi = space.numeric_bounds[name]
            step = rng.uniform(-bo_config.neighborhood_fraction, bo_config.neighborhood_fraction) * (hi - lo)
            pt[name] = float(np.clip(float(winner_point[name]) + step, lo, hi))
        ev = _evaluate_point(pt, pipe, space, bo_config, "local_cloud", -1)
        out.append(_probe_record("local_cloud", "multi_feature", idx, ev))
    return out


def _probe_record(probe_type: str, feature: str, value: Any, evaluation: dict[str, Any]) -> dict[str, Any]:
    """Build one row for bo_winner_neighborhood.csv."""
    return {
        "probe_type": probe_type,
        "varied_feature": feature,
        "varied_value": value,
        "predicted_stress": evaluation["predicted_stress"],
        "normalized_distance": evaluation["normalized_distance"],
        "drift_penalty": evaluation["drift_penalty"],
        "objective": evaluation["objective"],
    }


def _build_best_solution(
    winner: dict[str, Any],
    stage4: Stage4TrainingContract,
    bo_config: BayesianOptConfig,
    is_local_min: bool,
    best_neighbor_delta: float,
) -> dict[str, Any]:
    """Build serializable JSON summary for the winning inverse-search recipe."""
    return {
        "enabled": True,
        "model_used": stage4.best_model_name,
        "objective_mode": bo_config.objective_mode,
        "target_stress": bo_config.target_stress,
        "winner_trial_index": int(winner["trial_index"]),
        "winner_source": winner["source"],
        "predicted_stress": _safe_float(winner["predicted_stress"]),
        "normalized_distance": _safe_float(winner["normalized_distance"]),
        "drift_penalty": _safe_float(winner["drift_penalty"]),
        "objective": _safe_float(winner["objective"]),
        "is_local_minimum": bool(is_local_min),
        "best_neighbor_objective_delta": _safe_float(best_neighbor_delta),
        "features": {
            key: (float(val) if isinstance(val, (int, float, np.floating)) else val)
            for key, val in winner["point"].items()
        },
    }


def _plot_stage6_convergence(
    trials_df: pd.DataFrame,
    winner: dict[str, Any],
    bo_config: BayesianOptConfig,
    output_dir: Path,
    headless: bool,
) -> Path:
    """Plot BO best-so-far convergence and predicted-stress vs data-drift trade-off."""
    # Figure: Left panel tracks best-so-far penalized objective J(x) and raw predicted stress
    #   across trial index; right panel maps every trial by normalized distance to training data
    #   versus predicted stress, marking the drift limit d_max and highlighting the winner.
    # Expected: Objective decreases and plateaus as BO converges, while the winning point attains
    #   strongly negative (or target-matching) stress inside or near the d_max threshold.
    # Watch for: Winners with normalized_distance >> d_max (extrapolation risk where model error
    #   grows sharply), or steadily falling curves at the final iteration (increase n_iterations).
    plt = _get_pyplot(headless)
    fig, (ax_conv, ax_trade) = plt.subplots(1, 2, figsize=(13.2, 5.0))
    idx = trials_df["trial_index"].to_numpy()
    best_obj = np.minimum.accumulate(trials_df["objective"].to_numpy(dtype=float))
    ax_conv.plot(idx, best_obj, color="#4C78A8", linewidth=2.0, marker="o", markersize=4, label="Best Objective J(x)")
    ax_conv.scatter(idx, trials_df["predicted_stress"], color="#72B7B2", alpha=0.65, s=26, label="Trial Stress")
    ax_conv.set_xlabel("Trial Index")
    ax_conv.set_ylabel("Value (Objective / Stress)")
    ax_conv.set_title(f"Stage 6: BO Convergence ({bo_config.objective_mode})")
    ax_conv.legend(frameon=False)

    ax_trade.scatter(
        trials_df["normalized_distance"],
        trials_df["predicted_stress"],
        color="#4C78A8",
        alpha=0.65,
        s=34,
        label="Trials",
    )
    ax_trade.scatter(
        [winner["normalized_distance"]], [winner["predicted_stress"]],
        color="#E45756", marker="*", s=220, zorder=5, label="Winner",
    )
    ax_trade.axvline(
        bo_config.max_normalized_distance, color="#222222", linestyle="--", linewidth=1.4,
        label=f"d_max={bo_config.max_normalized_distance:.2f}",
    )
    ax_trade.set_xlabel("Normalized Distance to Training Data (d / d_ref)")
    ax_trade.set_ylabel("Predicted Stress")
    ax_trade.set_title("Stage 6: Stress vs Data-Drift Trade-Off")
    ax_trade.legend(frameon=False)
    return _save_figure(plt, fig, output_dir / "stage6_bo_convergence.png")


def _plot_stage6_neighborhood(
    probe_df: pd.DataFrame,
    winner: dict[str, Any],
    space: _SearchSpace,
    output_dir: Path,
    headless: bool,
) -> Path:
    """Plot 1D local sweeps and categorical/cloud checks around the BO winner."""
    # Figure: 1D sweep panels plot predicted stress and penalized objective J(x) as each free
    #   numeric feature moves locally around the winner (starred). The final panel compares the
    #   winner against categorical flips and multi-feature random local perturbations.
    # Expected: The winner sits at the bottom (U-shape or bounded valley) of each 1D curve and
    #   beats or ties the categorical flips and local perturbation cloud on J(x).
    # Watch for: Steep downward slope at the edge of a sweep (winner is still improving toward a
    #   lower point) or cloud/flip dots lying below the winner line (not yet a true local minimum).
    plt = _get_pyplot(headless)
    sweep_cols = list(space.free_numeric)[:5]
    n_panels = len(sweep_cols) + 1
    n_rows, n_cols = _grid_shape(n_panels)
    fig, axes = plt.subplots(n_rows, n_cols, figsize=(4.4 * n_cols, 3.8 * n_rows), squeeze=False)
    for idx, feat in enumerate(sweep_cols):
        ax = axes[idx // n_cols][idx % n_cols]
        sub = probe_df[(probe_df["probe_type"] == "sweep_1d") & (probe_df["varied_feature"] == feat)]
        _draw_numeric_sweep(ax, sub, feat, winner)
    summary_ax = axes[len(sweep_cols) // n_cols][len(sweep_cols) % n_cols]
    _draw_neighbor_summary(summary_ax, probe_df, winner)
    _hide_unused_axes(axes, n_panels)
    return _save_figure(plt, fig, output_dir / "stage6_winner_neighborhood.png")


def _draw_numeric_sweep(ax: Any, sub: pd.DataFrame, feat: str, winner: dict[str, Any]) -> None:
    """Draw one 1D perturbation curve around the winner for a numeric feature."""
    x_vals = sub["varied_value"].to_numpy(dtype=float)
    ax.plot(x_vals, sub["predicted_stress"], color="#4C78A8", linewidth=1.8, label="Predicted Stress")
    ax.plot(x_vals, sub["objective"], color="#F58518", linestyle="--", linewidth=1.6, label="Objective J(x)")
    ax.scatter([float(winner["point"][feat])], [winner["objective"]], color="#E45756", marker="*", s=150, zorder=5)
    ax.set_xlabel(feat)
    ax.set_ylabel("Stress / Objective")
    ax.set_title(f"1D Probe: {feat}", fontsize=9.2)
    ax.legend(frameon=False, fontsize=7.5)


def _draw_neighbor_summary(ax: Any, probe_df: pd.DataFrame, winner: dict[str, Any]) -> None:
    """Compare winner objective against categorical flips and multi-feature local cloud."""
    flips = probe_df[probe_df["probe_type"] == "cat_flip"]
    cloud = probe_df[probe_df["probe_type"] == "local_cloud"]
    if not flips.empty:
        ax.scatter(np.zeros(len(flips)), flips["objective"], color="#9C755F", s=44, label="Cat Flips")
    if not cloud.empty:
        ax.scatter(np.ones(len(cloud)), cloud["objective"], color="#54A24B", alpha=0.7, s=30, label="Local Cloud")
    ax.axhline(winner["objective"], color="#E45756", linestyle="--", linewidth=1.6, label="Winner J(x)")
    ax.set_xticks([0.0, 1.0])
    ax.set_xticklabels(["Cat Flips", "Local Cloud"])
    ax.set_ylabel("Penalized Objective J(x)")
    ax.set_title("Off-Axis & Categorical Checks", fontsize=9.2)
    ax.legend(frameon=False, fontsize=7.5)


# =============================================================================
# Pipeline Orchestration & CLI Entrypoint
# =============================================================================
def load_side_config(config_path: Path | None, csv_override: str | None, out_override: str | None) -> SideConfig:
    """Load SIDE_CONFIG (or external YAML/JSON override), apply CLI overrides, and validate."""
    raw = json.loads(json.dumps(SIDE_CONFIG))
    if config_path is not None:
        text = config_path.read_text(encoding="utf-8")
        raw = yaml.safe_load(text) if config_path.suffix.lower() in (".yaml", ".yml") else json.loads(text)
    if csv_override is not None:
        raw["data"]["csv_path"] = csv_override
    if out_override is not None:
        raw["output"]["directory"] = out_override
    return SideConfig.model_validate(raw)


def run_pipeline(config: SideConfig, headless: bool = True) -> dict[str, Any]:
    """Execute Stages 1 through 6 via explicit contracts and return all emitted contracts."""
    output_dir = Path(config.output.directory)
    output_dir.mkdir(parents=True, exist_ok=True)
    stage1 = run_stage1_data(config.data, output_dir, headless)
    stage2 = run_stage2_pca(stage1, config.pca, output_dir, headless)
    stage3 = run_stage3_correlation(stage1, config.correlation, output_dir, headless)
    stage4 = run_stage4_training(stage1, stage3, config.cross_validation, config.models, output_dir, headless)
    stage5 = run_stage5_shap(stage1, stage4, config.shap, output_dir, headless)
    stage6 = run_stage6_optimization(stage1, stage4, config.bayesian_optimization, output_dir, headless)
    return {
        "stage1": stage1,
        "stage2": stage2,
        "stage3": stage3,
        "stage4": stage4,
        "stage5": stage5,
        "stage6": stage6,
    }


def _parse_args(argv: list[str] | None = None) -> argparse.Namespace:
    """Parse optional CLI overrides for running side.py."""
    parser = argparse.ArgumentParser(description="Standalone tabular regression, SHAP, and BO inverse search.")
    parser.add_argument("--headless", action="store_true", help="Suppress interactive plot windows (Agg backend).")
    parser.add_argument("--csv", type=str, default=None, help="Override data.csv_path from config.")
    parser.add_argument("--output-dir", type=str, default=None, help="Override output.directory from config.")
    parser.add_argument("--config", type=Path, default=None, help="Optional YAML or JSON config file override.")
    return parser.parse_args(argv)


def main(argv: list[str] | None = None) -> dict[str, Any]:
    """CLI entrypoint validating configuration and executing all 6 pipeline stages."""
    logging.basicConfig(level=logging.INFO, format="%(asctime)s [%(levelname)s] %(message)s")
    args = _parse_args(argv)
    if args.headless:
        matplotlib.use("Agg", force=True)
    config = load_side_config(args.config, args.csv, args.output_dir)
    LOGGER.info("Running side.py pipeline -> %s (headless=%s)", config.output.directory, args.headless)
    return run_pipeline(config, headless=args.headless)


if __name__ == "__main__":
    main()
