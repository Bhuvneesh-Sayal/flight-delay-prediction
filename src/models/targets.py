"""
src/models/targets.py
=====================
Model target definitions shared by ablation, hurdle and evaluation.

Departure : minutes late = max(DepDelay, 0)  (if CLIP_EARLY_DEPARTURES)
Arrival   : ArrDelay as recorded (negative = arrived early)

The hurdle model predicts E[max(delay, 0)] by construction, so for
departures its output and the target now measure the same thing.
"""

from pyspark.sql import DataFrame
from pyspark.sql import functions as F

from config.settings import CLIP_EARLY_DEPARTURES

TARGET_COL = "target_min"

# task -> (raw delay column, log1p(positive delay) column, 15-min label column)
TASK_COLUMNS = {
    "departure": ("DepDelay", "log_DepDelay", "DEP_DEL15"),
    "arrival":   ("ArrDelay", "log_ArrDelay", "ARR_DEL15"),
}


def clips_early(task: str) -> bool:
    return task == "departure" and CLIP_EARLY_DEPARTURES


def target_label(task: str) -> str:
    """Human-readable name of the target, for result tables."""
    raw = TASK_COLUMNS[task][0]
    return f"max({raw},0)" if clips_early(task) else raw


def add_target(df: DataFrame, task: str) -> DataFrame:
    """Add TARGET_COL (double) for *task* to *df*."""
    raw = F.col(TASK_COLUMNS[task][0]).cast("double")
    return df.withColumn(TARGET_COL, F.greatest(raw, F.lit(0.0)) if clips_early(task) else raw)
