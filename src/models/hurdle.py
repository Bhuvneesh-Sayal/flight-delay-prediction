"""
src/models/hurdle.py
=====================
Two-stage hurdle model for skew-aware delay prediction, plus a 15-minute
delay-risk classifier.

Stage 1 (classifier)
    Logistic Regression: P(delay > DELAY_BINARY_THRESHOLD)

Stage 2 (regressor, trained on delayed flights only)
    GBT Regressor on log1p(delay), trained on rows where
    delay > DELAY_POSITIVE_THRESHOLD

Combined prediction
    E[minutes late] = P(delayed) × (exp(stage2_prediction) − 1)

    With both thresholds at 0 this is E[max(delay, 0)]: never negative.
    Departures are scored against max(DepDelay, 0) (early = 0, see
    src/models/targets.py); arrivals against the signed ArrDelay.

Delay-risk classifier
    Logistic Regression: P(delay >= 15 min) on DEP_DEL15 / ARR_DEL15 — the
    US DOT definition of a late flight, shown in the UI and the stream.

Metrics (test partition):
    Stage-1 ROC-AUC; combined MAE / RMSE / R²; MAE of "always on time" (0);
    15-min classifier ROC-AUC, PR-AUC, Brier score and base rate.
All fitted models are saved under paths["models"].

Public API
----------
  run_hurdle(spark, paths, weather_feature_cols) -> pd.DataFrame
"""

import pandas as pd
from pyspark.ml.classification import LogisticRegression
from pyspark.ml.evaluation import BinaryClassificationEvaluator, RegressionEvaluator
from pyspark.ml.functions import vector_to_array
from pyspark.ml.regression import GBTRegressor
from pyspark.sql import SparkSession
from pyspark.sql import functions as F

from config.settings import (
    DELAY_BINARY_THRESHOLD,
    DELAY_POSITIVE_THRESHOLD,
    FULL_FEATURE_COLS,
    GBT_PARAMS,
    PATHS,
    WEATHER_FEATURE_COLS,
)
from src.models.pipeline import build_pipeline
from src.models.targets import TARGET_COL, TASK_COLUMNS, add_target, target_label
from src.utils.logger import get_logger

logger = get_logger(__name__)

# Name of the on-the-fly binary label column
_CLS_LABEL = "delay_positive"


def _prob1(col: str = "probability"):
    """P(class = 1) from a probability vector column (no Python UDF)."""
    return vector_to_array(col)[1]


# ---------------------------------------------------------------------------
# Single-task hurdle
# ---------------------------------------------------------------------------

def _run_single_task(
    spark: SparkSession,
    task: str,
    paths: dict,
    weather_feature_cols: list,
    condition: str = "bts_weather",
) -> dict:
    """Train and evaluate the hurdle model and the 15-min classifier for one task."""
    raw_target, log_target, del15_col = TASK_COLUMNS[task]
    logger.info("Training hurdle model: %s (%s), target %s…",
                task.upper(), condition, target_label(task))

    def _reg_metric(df, name, pred_col):
        return RegressionEvaluator(metricName=name, labelCol=TARGET_COL,
                                   predictionCol=pred_col).evaluate(df)

    ds = add_target(spark.read.parquet(str(paths["features"] / f"{task}_{condition}")), task)
    ds = ds.withColumn(
        _CLS_LABEL,
        F.when(F.col(raw_target) > DELAY_BINARY_THRESHOLD, 1.0).otherwise(0.0),
    )
    train_data = ds.filter(F.col("data_split") == "train").cache()
    test_data  = ds.filter(F.col("data_split") == "test").cache()

    # ----- Stage 1: binary classifier, P(delay > 0) -----
    clf = LogisticRegression(labelCol=_CLS_LABEL, featuresCol="features", maxIter=25)
    clf_model = build_pipeline(weather_feature_cols, clf, df=train_data).fit(train_data)
    clf_preds = clf_model.transform(test_data)
    stage1_auc = BinaryClassificationEvaluator(
        labelCol=_CLS_LABEL, metricName="areaUnderROC").evaluate(clf_preds)

    clf_path = str(paths["models"] / f"hurdle_{task}_{condition}_classifier")
    clf_model.write().overwrite().save(clf_path)
    logger.info("  classifier saved → %s", clf_path)

    # ----- Stage 2: regressor on the delayed subset -----
    train_delayed = train_data.filter(F.col(raw_target) > DELAY_POSITIVE_THRESHOLD)
    reg = GBTRegressor(labelCol=log_target, featuresCol="features", **GBT_PARAMS)
    # Choose imputed columns from all training rows (the delayed subset may
    # miss the few weather gaps); the medians are still fitted on train_delayed.
    reg_model = build_pipeline(weather_feature_cols, reg, df=train_data).fit(train_delayed)

    reg_path = str(paths["models"] / f"hurdle_{task}_{condition}_regressor")
    reg_model.write().overwrite().save(reg_path)
    logger.info("  regressor saved → %s", reg_path)

    # ----- Combine: E[minutes late] = P(delayed) × E[delay | delayed] -----
    length = reg_model.transform(test_data).select(
        "flight_key", TARGET_COL,
        F.expm1(F.greatest(F.col("prediction"), F.lit(0.0))).alias("raw_pred_delay"))
    final = (
        length
        .join(clf_preds.select("flight_key", _prob1().alias("p_delayed")), on="flight_key")
        .withColumn("final_prediction", F.col("p_delayed") * F.col("raw_pred_delay"))
        .withColumn("zero_prediction", F.lit(0.0))
        .cache()
    )
    two_stage_mae  = _reg_metric(final, "mae",  "final_prediction")
    two_stage_rmse = _reg_metric(final, "rmse", "final_prediction")
    two_stage_r2   = _reg_metric(final, "r2",   "final_prediction")
    zero_mae       = _reg_metric(final, "mae",  "zero_prediction")
    final.unpersist()

    # ----- 15-minute delay-risk classifier, P(delay >= 15 min) -----
    d15 = LogisticRegression(labelCol=del15_col, featuresCol="features", maxIter=25)
    d15_model = build_pipeline(weather_feature_cols, d15, df=train_data).fit(train_data)
    d15_path = str(paths["models"] / f"hurdle_{task}_{condition}_del15")
    d15_model.write().overwrite().save(d15_path)
    logger.info("  15-min classifier saved → %s", d15_path)

    d15_preds = d15_model.transform(test_data).withColumn("p_late15", _prob1()).cache()
    d15_roc = BinaryClassificationEvaluator(
        labelCol=del15_col, metricName="areaUnderROC").evaluate(d15_preds)
    d15_pr = BinaryClassificationEvaluator(
        labelCol=del15_col, metricName="areaUnderPR").evaluate(d15_preds)
    brier, base_rate = d15_preds.agg(
        F.avg((F.col("p_late15") - F.col(del15_col)) ** 2),
        F.avg(del15_col),
    ).first()
    d15_preds.unpersist()

    train_data.unpersist()
    test_data.unpersist()

    logger.info("  %s %s: hurdle MAE %.2f vs always-on-time %.2f | 15-min ROC-AUC %.3f "
                "PR-AUC %.3f (base rate %.3f)", task, condition, two_stage_mae, zero_mae,
                d15_roc, d15_pr, base_rate)
    return {
        "Task":               task,
        "Condition":          condition,
        "Target":             target_label(task),
        "Stage1_ROC_AUC":     round(stage1_auc,     4),
        "TwoStage_MAE_min":   round(two_stage_mae,  2),
        "TwoStage_RMSE_min":  round(two_stage_rmse, 2),
        "TwoStage_R2":        round(two_stage_r2,   4),
        "AlwaysOnTime_MAE_min": round(zero_mae,     2),
        "Late15_ROC_AUC":     round(d15_roc,        4),
        "Late15_PR_AUC":      round(d15_pr,         4),
        "Late15_Brier":       round(float(brier),   4),
        "Late15_BaseRate":    round(float(base_rate), 4),
    }


# ---------------------------------------------------------------------------
# Public entry point
# ---------------------------------------------------------------------------

def run_hurdle(
    spark: SparkSession,
    paths: dict = PATHS,
    weather_feature_cols: list = WEATHER_FEATURE_COLS,
    full_feature_cols: list = FULL_FEATURE_COLS,
) -> pd.DataFrame:
    """
    Train and evaluate hurdle models and 15-min classifiers for departure and
    arrival, across both the bts_weather and full feature conditions.
    Returns a summary DataFrame; also saves to results/two_stage_hurdle_results.csv.
    """
    summary_rows: list = []

    conditions = [
        ("bts_weather", weather_feature_cols),
        ("full",        full_feature_cols),
    ]

    for task in ["departure", "arrival"]:
        for condition, feat_cols in conditions:
            ds_path = paths["features"] / f"{task}_{condition}"
            if not ds_path.exists():
                logger.info("Feature set %s not found — skipping.", ds_path)
                continue
            summary_rows.append(_run_single_task(
                spark,
                task=task,
                paths=paths,
                weather_feature_cols=feat_cols,
                condition=condition,
            ))

    summary = pd.DataFrame(summary_rows)
    out = paths["results"] / "two_stage_hurdle_results.csv"
    summary.to_csv(out, index=False)
    logger.info("Hurdle results saved → %s", out)
    return summary
