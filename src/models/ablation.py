"""
src/models/ablation.py
=======================
Controlled ablation experiment runner.

Trains three regression algorithms (LinearRegression, RandomForest, GBT)
across three feature conditions (bts_only, bts_weather, full) and two
prediction targets — departure minutes late (early = 0, see
src/models/targets.py) and signed arrival delay — plus zero, median and
mean constant baselines for each target.

Each algorithm is tuned chronologically over a parameter grid (see
LR_PARAM_GRID / RF_PARAM_GRID / GBT_PARAM_GRID in config.settings): every
setting is trained on the train months (Jan-Aug) and scored on the
validation months (Sep-Oct); the setting with the lowest validation MAE is
refit on train + validation (Jan-Oct), evaluated on the test months
(Nov-Dec) and saved to disk.

Metrics reported: MAE, RMSE, R².  Val_* come from the train-only model of
the best setting; Test_* come from the refit model.

Public API
----------
  run_ablation(spark, paths, bts_feature_cols, weather_feature_cols) -> pd.DataFrame
"""

import pandas as pd
from pyspark.ml.evaluation import RegressionEvaluator
from pyspark.ml.regression import GBTRegressor, LinearRegression, RandomForestRegressor
from pyspark.ml.tuning import ParamGridBuilder
from pyspark.sql import DataFrame, SparkSession
from pyspark.sql import functions as F

from config.settings import (
    BTS_FEATURE_COLS,
    FULL_FEATURE_COLS,
    GBT_PARAM_GRID,
    GBT_PARAMS,
    LR_PARAM_GRID,
    LR_PARAMS,
    PATHS,
    RF_PARAM_GRID,
    RF_PARAMS,
    WEATHER_FEATURE_COLS,
)
from src.models.pipeline import build_pipeline
from src.models.targets import TARGET_COL, add_target, target_label
from src.utils.logger import get_logger

logger = get_logger(__name__)

# ---------------------------------------------------------------------------
# Evaluators (re-used across all runs)
# ---------------------------------------------------------------------------
_eval_mae  = RegressionEvaluator(metricName="mae")
_eval_rmse = RegressionEvaluator(metricName="rmse")
_eval_r2   = RegressionEvaluator(metricName="r2")


# ---------------------------------------------------------------------------
# Helpers
# ---------------------------------------------------------------------------

def _score(preds: DataFrame, target_col: str) -> tuple:
    """Return (MAE, RMSE, R²) of the 'prediction' column against *target_col*."""
    mae  = _eval_mae.setLabelCol(target_col).evaluate(preds)
    rmse = _eval_rmse.setLabelCol(target_col).evaluate(preds)
    r2   = _eval_r2.setLabelCol(target_col).evaluate(preds)
    return mae, rmse, r2


def _build_param_grid(estimator, grid: dict) -> list:
    """
    Turn a {param_name: [values…]} dict into a ParamGridBuilder grid bound to
    *estimator*.
    """
    builder = ParamGridBuilder()
    for name, values in grid.items():
        builder = builder.addGrid(getattr(estimator, name), list(values))
    return builder.build()


def _result_row(task, condition, algo, test_metrics, val_metrics) -> dict:
    return {
        "Task":          task,
        "Condition":     condition,
        "Target":        target_label(task),
        "Algorithm":     algo,
        "Test_MAE_min":  round(test_metrics[0], 2),
        "Test_RMSE_min": round(test_metrics[1], 2),
        "Test_R2":       round(test_metrics[2], 4),
        "Val_MAE_min":   round(val_metrics[0], 2),
        "Val_RMSE_min":  round(val_metrics[1], 2),
        "Val_R2":        round(val_metrics[2], 4),
    }


def _constant_baselines(
    train_df: DataFrame,
    test_df: DataFrame,
    val_df: DataFrame,
    target_col: str,
) -> list:
    """
    Constant predictions every model must beat, as (name, test, val) tuples:
      ZeroBaseline   — 0 min for every flight ("always on time")
      MedianBaseline — train median (the best constant under MAE)
      MeanBaseline   — train mean   (the best constant under RMSE)
    """
    mean_val = float(train_df.agg(F.avg(target_col)).first()[0])
    median_val = float(train_df.approxQuantile(target_col, [0.5], 0.001)[0])
    logger.info("    Baselines: train mean of %s = %.3f, median = %.3f",
                target_col, mean_val, median_val)
    out = []
    for name, value in [("ZeroBaseline", 0.0), ("MedianBaseline", median_val),
                        ("MeanBaseline", mean_val)]:
        test_metrics = _score(test_df.withColumn("prediction", F.lit(value)), target_col)
        val_metrics = _score(val_df.withColumn("prediction", F.lit(value)), target_col)
        out.append((name, test_metrics, val_metrics))
    return out


# ---------------------------------------------------------------------------
# Main function
# ---------------------------------------------------------------------------

def run_ablation(
    spark: SparkSession,
    paths: dict = PATHS,
    bts_feature_cols: list = BTS_FEATURE_COLS,
    weather_feature_cols: list = WEATHER_FEATURE_COLS,
    full_feature_cols: list = FULL_FEATURE_COLS,
) -> pd.DataFrame:
    """
    Run the full ablation matrix and return a summary DataFrame.

    The summary is also saved to results/controlled_ablation_summary.csv.
    """
    # Factories so every (task, condition) gets a fresh, unshared estimator.
    ablation_models = {
        "LinearRegression": (lambda: LinearRegression(**LR_PARAMS),        LR_PARAM_GRID),
        "RandomForest":     (lambda: RandomForestRegressor(**RF_PARAMS),   RF_PARAM_GRID),
        "GBTRegressor":     (lambda: GBTRegressor(**GBT_PARAMS),           GBT_PARAM_GRID),
    }

    results: list = []

    # Departure: minutes late (early = 0); arrival: signed ArrDelay.
    target_col = TARGET_COL
    for task in ["departure", "arrival"]:
        for condition, p_cols in [
            ("bts_only",    bts_feature_cols),
            ("bts_weather", weather_feature_cols),
            ("full",        full_feature_cols),
        ]:
            dataset_name = f"{task}_{condition}"
            ds = add_target(spark.read.parquet(str(paths["features"] / dataset_name)), task)
            logger.info("  %s | %s | target = %s", task.upper(), condition, target_label(task))

            train_df = ds.filter(F.col("data_split") == "train").cache()
            val_df   = ds.filter(F.col("data_split") == "validation").cache()
            test_df  = ds.filter(F.col("data_split") == "test").cache()

            # ----- Constant baselines (before any ML model) -----
            logger.info("  %s | %s | baselines…", task.upper(), condition)
            for name, base_test, base_val in _constant_baselines(
                    train_df, test_df, val_df, target_col):
                results.append(_result_row(task, condition, name, base_test, base_val))

            # ----- ML models with CV + hyper-parameter tuning -----
            for algo_name, (make_estimator, param_grid) in ablation_models.items():
                logger.info("  %s | %s | %s…", task.upper(), condition, algo_name)

                estimator = make_estimator()
                estimator.setLabelCol(target_col).setFeaturesCol("features")

                pipe = build_pipeline(p_cols, estimator, df=train_df)
                grid = _build_param_grid(estimator, param_grid)

                # Chronological tuning: fit each grid setting on train
                # (Jan-Aug), score MAE on validation (Sep-Oct), keep the best.
                # Val_* metrics therefore come from a model that never saw
                # the validation months.
                best_params, best_val_metrics = None, None
                for params in grid:
                    val_metrics_i = _score(
                        pipe.fit(train_df, params).transform(val_df), target_col
                    )
                    logger.info(
                        "    params=%s  val MAE=%.3f",
                        {p.name: v for p, v in params.items()}, val_metrics_i[0],
                    )
                    if best_val_metrics is None or val_metrics_i[0] < best_val_metrics[0]:
                        best_params, best_val_metrics = params, val_metrics_i
                logger.info(
                    "    best val MAE=%.3f params=%s",
                    best_val_metrics[0], {p.name: v for p, v in best_params.items()},
                )

                # Refit the best setting on train + validation (Jan-Oct) and
                # evaluate once on the untouched test months (Nov-Dec).
                model = pipe.fit(train_df.union(val_df), best_params)

                test_metrics = _score(model.transform(test_df), target_col)
                val_metrics  = best_val_metrics
                results.append(
                    _result_row(task, condition, algo_name, test_metrics, val_metrics)
                )

                # Persist the best model (task is included so departure and
                # arrival models do not overwrite each other).
                model_path = str(
                    paths["models"] / f"{task}_{condition}_{algo_name}"
                )
                model.write().overwrite().save(model_path)
                logger.info("    model saved → %s", model_path)

            train_df.unpersist()
            val_df.unpersist()
            test_df.unpersist()

    summary = pd.DataFrame(results)
    out = paths["results"] / "controlled_ablation_summary.csv"
    summary.to_csv(out, index=False)
    logger.info("Ablation summary saved → %s", out)
    return summary
