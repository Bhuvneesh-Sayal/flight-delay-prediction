"""
app/streamlit_app.py
====================
Flight delay demo built on the real 2025 test split (Nov–Dec flights the
models never trained on).

  Tab 1 — Test flights
    Pick a date / route / airline from the test set, see the actual flights
    with their real model inputs, score them with the saved hurdle model
    (local Spark) and compare predicted vs actual delay.

  Tab 2 — Live stream
    Start the Spark cluster, Kafka and the Structured Streaming job from the
    UI, replay a test day into Kafka (flights + airport ops events, the same
    messages as `main.py --steps produce`), and watch the scores arrive on
    `delay-predictions` next to the actual delays.

Data and models are read from FDP_DATA_ROOT, else FDP_VOLUMES in
spark_docker/.env (the folders the Docker cluster trains into), else
spark_docker/volumes, else the repo root.
Kafka is reached at FDP_KAFKA_BOOTSTRAP (default 127.0.0.1:9094, the host
listener of spark_docker's broker).

Run with:
    streamlit run app/streamlit_app.py
"""

from __future__ import annotations

import json
import os
import sys
import time
import uuid
from datetime import date
from pathlib import Path

import numpy as np
import pandas as pd
import streamlit as st

_REPO_ROOT = Path(__file__).resolve().parent.parent
if str(_REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(_REPO_ROOT))

from app import stream_control as sc  # noqa: E402
from config.settings import (  # noqa: E402
    BTS_FEATURE_COLS,
    DELAY_AGG_FEATURE_COLS,
    KAFKA_FLIGHT_TOPIC,
    KAFKA_SCORES_TOPIC,
    PATHS,
    STREAMING_MODEL_CONDITION,
)
from src.models.targets import clips_early  # noqa: E402

# ---------------------------------------------------------------------------
# Locations
# ---------------------------------------------------------------------------
def _compose_volumes() -> Path | None:
    """FDP_VOLUMES from spark_docker/.env — where the Docker cluster keeps data/models."""
    env_file = _REPO_ROOT / "spark_docker" / ".env"
    if env_file.exists():
        for line in env_file.read_text().splitlines():
            key, sep, value = line.strip().partition("=")
            if sep and key == "FDP_VOLUMES" and value.strip():
                return Path(value.strip()).expanduser().resolve()
    return None


def _data_root() -> Path:
    env = os.environ.get("FDP_DATA_ROOT", "").strip()
    if env:
        return Path(env).expanduser().resolve()
    vols = _compose_volumes()
    if vols is not None and (vols / "data" / "features").exists():
        return vols
    docker_root = _REPO_ROOT / "spark_docker" / "volumes"
    if (docker_root / "data" / "features" / "departure_full").exists():
        return docker_root
    return _REPO_ROOT


DATA_ROOT = _data_root()
FEATURES_DIR = DATA_ROOT / "data" / "features"
MODELS_DIR = DATA_ROOT / "models"
# Paths dict for the producer (it reads features/ and airport_ops_events/)
UI_PATHS = {**PATHS, "features": FEATURES_DIR, "models": MODELS_DIR,
            "processed": DATA_ROOT / "data" / "processed"}

# 127.0.0.1, not "localhost": macOS resolves localhost to IPv6 ::1 first, but
# Docker publishes the broker on IPv4 only and kafka-python's producer then
# stalls on metadata.
KAFKA_BOOTSTRAP = os.environ.get("FDP_KAFKA_BOOTSTRAP", "127.0.0.1:9094")
KAFKA_API_VERSION = (2, 5, 0)   # skip broker version negotiation

TASKS = {
    "departure": {"label": "Departure delay", "target": "DepDelay"},
    "arrival":   {"label": "Arrival delay",   "target": "ArrDelay"},
}
ACTUAL_LATE = "Minutes late (early = 0)"


def scored_actual(task: str, values: pd.Series) -> pd.Series:
    """The actual delay as the models are scored: departures early = 0 (see src/models/targets.py)."""
    return values.clip(lower=0) if clips_early(task) else values
CONDITIONS = {
    "full":        "Full (weather + same-day airport + storms + holidays)",
    "bts_weather": "BTS + weather",
}
AIRLINE_NAMES = {
    "AA": "American", "AS": "Alaska", "B6": "JetBlue", "DL": "Delta",
    "F9": "Frontier", "MQ": "Envoy", "NK": "Spirit", "OH": "PSA",
    "OO": "SkyWest", "UA": "United", "WN": "Southwest", "YX": "Republic",
}
ALL = "All"

st.set_page_config(page_title="Flight Delay Predictor", page_icon="✈️", layout="wide")


# ---------------------------------------------------------------------------
# Test data
# ---------------------------------------------------------------------------
@st.cache_data(show_spinner="Loading test flights…")
def load_test_set(task: str, condition: str) -> pd.DataFrame:
    path = FEATURES_DIR / f"{task}_{condition}"
    df = pd.read_parquet(path, filters=[("data_split", "=", "test")])
    df = df.drop(columns=["data_split"])
    df["FlightDate"] = pd.to_datetime(df["FlightDate"]).dt.date
    df["sched_utc"] = pd.to_datetime(df["scheduled_departure_utc"])
    df["local_hour"] = df["scheduled_departure_hour"].astype(int)
    return df.sort_values(["sched_utc", "flight_key"]).reset_index(drop=True)


@st.cache_data
def worst_days(task: str, condition: str, n: int = 3) -> pd.DataFrame:
    df = load_test_set(task, condition)
    target = TASKS[task]["target"]
    actual = scored_actual(task, df[target]).rename(target)
    return (actual.groupby(df["FlightDate"]).mean().sort_values(ascending=False)
            .head(n).round(1).reset_index())


def _airline_label(code: str) -> str:
    return f"{code} — {AIRLINE_NAMES[code]}" if code in AIRLINE_NAMES else code


# ---------------------------------------------------------------------------
# Local Spark scoring (Tab 1)
# ---------------------------------------------------------------------------
@st.cache_resource(show_spinner="Starting local Spark…")
def get_spark():
    from pyspark.sql import SparkSession
    spark = (
        SparkSession.builder
        .appName("StreamlitInference")
        .master("local[2]")
        .config("spark.driver.memory", "2g")
        .config("spark.sql.shuffle.partitions", "4")
        # Security: no Spark UI, and bind to loopback only.
        .config("spark.ui.enabled", "false")
        .config("spark.driver.bindAddress", "127.0.0.1")
        .config("spark.driver.host", "127.0.0.1")
        .getOrCreate()
    )
    spark.sparkContext.setLogLevel("ERROR")
    return spark


def _spark_alive(spark) -> bool:
    """True if the session's JVM is still reachable and its context not stopped."""
    try:
        return not spark.sparkContext._jsc.sc().isStopped()
    except Exception:
        return False


def ensure_spark():
    """
    Return a working local SparkSession, rebuilding it if the JVM has died
    (e.g. the executor exits after the laptop sleeps and misses heartbeats).
    The cached models hold references into the old JVM, so they are dropped too.
    """
    spark = get_spark()
    if _spark_alive(spark):
        return spark
    from pyspark import SparkContext
    from pyspark.sql import SparkSession
    try:
        spark.stop()
    except Exception:
        pass
    # Forget the dead gateway so getOrCreate launches a fresh JVM
    SparkContext._active_spark_context = None
    SparkContext._gateway = None
    SparkContext._jvm = None
    SparkSession._instantiatedSession = None
    SparkSession._activeSession = None
    get_spark.clear()
    load_hurdle.clear()
    return get_spark()


@st.cache_resource(show_spinner="Loading hurdle model…")
def load_hurdle(task: str, condition: str):
    """(classifier, regressor, 15-min classifier or None), or None if missing."""
    from pyspark.ml import PipelineModel
    base = MODELS_DIR / f"hurdle_{task}_{condition}"
    clf_dir, reg_dir, d15_dir = (Path(f"{base}_{s}") for s in ("classifier", "regressor", "del15"))
    if not clf_dir.exists() or not reg_dir.exists():
        return None
    get_spark()
    d15 = PipelineModel.load(str(d15_dir)) if d15_dir.exists() else None
    return PipelineModel.load(str(clf_dir)), PipelineModel.load(str(reg_dir)), d15


def score_flights(task: str, condition: str, flight_keys: list) -> pd.DataFrame:
    """Score test flights by key with the hurdle model, exactly as in training."""
    from pyspark.ml.functions import vector_to_array
    from pyspark.sql import functions as F

    spark = ensure_spark()
    clf, reg, d15 = load_hurdle(task, condition)
    rows = (spark.read.parquet(str(FEATURES_DIR / f"{task}_{condition}"))
            .filter(F.col("data_split") == "test")
            .filter(F.col("flight_key").isin([int(k) for k in flight_keys]))
            .cache())
    p = clf.transform(rows).select(
        "flight_key", vector_to_array("probability")[1].alias("p_delayed"))
    length = reg.transform(rows).select(
        "flight_key", F.expm1(F.greatest("prediction", F.lit(0.0))).alias("delay_if_delayed"))
    out = p.join(length, "flight_key")
    if d15 is not None:
        out = out.join(d15.transform(rows).select(
            "flight_key", vector_to_array("probability")[1].alias("p_late15")), "flight_key")
    out = out.toPandas()
    rows.unpersist()
    out["expected_delay"] = out["p_delayed"] * out["delay_if_delayed"]
    if "p_late15" not in out:
        out["p_late15"] = float("nan")
    return out


# ---------------------------------------------------------------------------
# Shared widgets
# ---------------------------------------------------------------------------
def _flight_filters(df: pd.DataFrame, key: str, with_route: bool = True) -> pd.DataFrame:
    """Date / origin / destination / airline / hour filters built from the test data."""
    dmin, dmax = df["FlightDate"].min(), df["FlightDate"].max()
    c1, c2, c3, c4 = st.columns([1.2, 1, 1, 1.4])
    with c1:
        day = st.date_input("Flight date (test period)", value=date(2025, 11, 26),
                            min_value=dmin, max_value=dmax, key=f"{key}_date",
                            help=f"The test split covers {dmin:%d %b} – {dmax:%d %b %Y}.")
    sel = df[df["FlightDate"] == day]
    if not with_route:
        return sel
    with c2:
        origins = [ALL] + sorted(sel["Origin"].unique())
        origin = st.selectbox("Origin", origins, key=f"{key}_origin")
    if origin != ALL:
        sel = sel[sel["Origin"] == origin]
    with c3:
        dests = [ALL] + sorted(sel["Dest"].unique())
        dest = st.selectbox("Destination", dests, key=f"{key}_dest")
    if dest != ALL:
        sel = sel[sel["Dest"] == dest]
    with c4:
        airlines = [ALL] + sorted(sel["Reporting_Airline"].unique())
        airline = st.selectbox("Airline", airlines, key=f"{key}_airline",
                               format_func=lambda c: c if c == ALL else _airline_label(c))
    if airline != ALL:
        sel = sel[sel["Reporting_Airline"] == airline]
    hours = st.slider("Scheduled departure, local hour", 0, 23, (0, 23), key=f"{key}_hours")
    return sel[sel["local_hour"].between(*hours)]


def _flight_table(df: pd.DataFrame, task: str, scores: pd.DataFrame | None = None) -> pd.DataFrame:
    """
    One row per flight. Hidden helper columns (prefixed "_") hold the scored
    actual and the 15-min outcome for metrics; they are dropped before display.
    """
    raw = TASKS[task]["target"]
    view = pd.DataFrame({
        "flight_key": df["flight_key"].values,
        "Sched (UTC)": df["sched_utc"].dt.strftime("%H:%M").values,
        "Local hour": df["local_hour"].values,
        "Route": (df["Origin"] + " → " + df["Dest"]).values,
        "Airline": df["Reporting_Airline"].values,
        "Prior leg delay": df["prior_leg_delay"].round(0).values,
        f"Actual {raw} (min)": df[raw].round(0).values,
    })
    view["_actual"] = scored_actual(task, df[raw]).values
    if clips_early(task):
        view[ACTUAL_LATE] = view["_actual"].round(0)
    view["_late15"] = (df[raw] >= 15).values
    view["Late 15+ (actual)"] = np.where(view["_late15"], "yes", "no")
    if scores is not None:
        view = view.merge(scores[["flight_key", "p_delayed", "p_late15", "expected_delay"]],
                          on="flight_key", how="left")
        view = view.rename(columns={"p_delayed": "P(delayed)", "p_late15": "P(15+ late)",
                                    "expected_delay": "Predicted (min)"})
        view["P(delayed)"] = view["P(delayed)"].round(3)
        view["P(15+ late)"] = view["P(15+ late)"].round(3)
        view["Predicted (min)"] = view["Predicted (min)"].round(1)
    return view


def _score_metrics(table: pd.DataFrame, task: str) -> None:
    """MAE vs the "always on time" baseline, and the 15-min call vs its baseline."""
    scored = table.dropna(subset=["Predicted (min)"])
    if scored.empty:
        return
    mae = (scored["Predicted (min)"] - scored["_actual"]).abs().mean()
    zero_mae = scored["_actual"].abs().mean()
    s1, s2, s3 = st.columns(3)
    s1.metric("MAE on these flights", f"{mae:.1f} min",
              delta=f"{mae - zero_mae:+.1f} vs always on time", delta_color="inverse",
              help=f"Error against {'minutes late (early = 0)' if clips_early(task) else 'the actual delay'}.")
    s2.metric("Always-on-time MAE", f"{zero_mae:.1f} min",
              help="Baseline: predict 0 minutes for every flight.")
    s3.metric("Mean predicted vs actual", f"{scored['Predicted (min)'].mean():.1f} min",
              delta=f"actual {scored['_actual'].mean():.1f} min", delta_color="off")
    has15 = scored["P(15+ late)"].notna()
    if has15.any():
        s = scored[has15]
        t1, t2, _ = st.columns(3)
        t1.metric("Mean P(15+ late)", f"{s['P(15+ late)'].mean():.1%}",
                  delta=f"actual {s['_late15'].mean():.0%}", delta_color="off")
        t2.metric("Mean P(delayed > 0)", f"{s['P(delayed)'].mean():.1%}")


def _display(table: pd.DataFrame) -> pd.DataFrame:
    return table.drop(columns=[c for c in table.columns if c.startswith("_") or c == "flight_key"])


def _assessment(expected: float) -> None:
    if expected < 5:
        st.success("Likely on time (expected delay under 5 min).")
    elif expected < 15:
        st.info("Minor delay possible (5–15 min).")
    elif expected < 45:
        st.warning("Moderate delay expected (15–45 min).")
    else:
        st.error("Significant delay likely (45+ min).")


def _fmt(v) -> str:
    """Round numbers to 1 dp; show missing values (imputed by the model) as 'missing'."""
    if isinstance(v, str):
        return v
    if v is None or pd.isna(v):
        return "missing (imputed)"
    return f"{float(v):.1f}"


def _feature_details(row: pd.Series, condition: str) -> None:
    """Show the actual model inputs of one test flight."""
    st.markdown("**Model inputs for this flight** (as known at T−2h)")
    sched = {
        "Route": f"{row['Origin']} → {row['Dest']}",
        "Airline": _airline_label(row["Reporting_Airline"]),
        "Scheduled (UTC)": row["sched_utc"].strftime("%Y-%m-%d %H:%M"),
        "Local hour": int(row["local_hour"]),
        "Duration (min)": int(row["CRSElapsedTime"]) if pd.notna(row["CRSElapsedTime"]) else "n/a",
        "Departures in past 2h": int(row["origin_congestion_2h"]),
        "Prior leg delay (min)": round(float(row["prior_leg_delay"]), 1),
    }
    wx = {
        "Temperature (°C)": row.get("w_temp"),
        "Dew point (°C)": row.get("w_dew"),
        "Wind speed (m/s)": row.get("w_wspeed"),
        "Pressure (hPa)": row.get("w_slp"),
        "Crosswind (m/s)": row.get("weather_crosswind"),
        "Headwind (m/s)": row.get("weather_headwind"),
        "IFR conditions": "yes" if row.get("weather_ifr_conditions") == 1 else "no",
        "Icing risk": "yes" if row.get("weather_icing_risk") == 1 else "no",
        "Observation age (min)": row.get("weather_age_minutes"),
    }
    wx = {k: _fmt(v) for k, v in wx.items()}
    c1, c2, c3 = st.columns(3)
    c1.dataframe(pd.Series(sched, name="Schedule").astype(str))
    c2.dataframe(pd.Series(wx, name="Weather at origin").astype(str))
    if condition == "full":
        ctx = {c.replace("airport_", "").replace("_", " "): round(float(row[c]), 2)
               for c in DELAY_AGG_FEATURE_COLS}
        ctx["storm events 6h"] = int(row["storm_events_6h"])
        ctx["storm events 24h"] = int(row["storm_events_24h"])
        ctx["holiday"] = "yes" if row["is_holiday"] == 1 else "no"
        ctx["holiday ±1 day"] = "yes" if row["is_holiday_adjacent"] == 1 else "no"
        c3.dataframe(pd.Series(ctx, name="Same-day airport & context").astype(str))
    else:
        c3.caption("The BTS + weather model does not use same-day airport, storm or holiday inputs.")


# ---------------------------------------------------------------------------
# Tab 1 — Test flights
# ---------------------------------------------------------------------------
def render_test_flights_tab(task: str, condition: str) -> None:
    target = TASKS[task]["target"]
    df = load_test_set(task, condition)

    hard = worst_days(task, condition)
    st.caption(("Most minutes late on average" if clips_early(task) else "Highest average delay")
               + " in the test period: " + ", ".join(
        f"{d:%a %d %b} ({v:.0f} min)" for d, v in zip(hard["FlightDate"], hard[target])))

    sel = _flight_filters(df, "t1")
    if sel.empty:
        st.info("No test flights match these filters.")
        return

    m1, m2, m3, m4 = st.columns(4)
    m1.metric("Matching flights", f"{len(sel):,}")
    if clips_early(task):
        m2.metric("Actual mean minutes late", f"{scored_actual(task, sel[target]).mean():.1f} min",
                  help="Early departures count as 0.")
    else:
        m2.metric(f"Actual mean {target}", f"{sel[target].mean():.1f} min")
    m3.metric("Late (> 0 min)", f"{(sel[target] > 0).mean():.0%}")
    m4.metric("Late 15+ min", f"{(sel[target] >= 15).mean():.0%}")

    max_score = 500
    scores_key = (task, condition, tuple(sel["flight_key"].head(max_score)))
    if load_hurdle(task, condition) is None:
        st.warning(f"Hurdle model `{task}_{condition}` not found under {MODELS_DIR}. "
                   "Run `--steps hurdle` first.")
        scores = None
    else:
        label = (f"Score these {min(len(sel), max_score):,} flights" +
                 (f" (first {max_score})" if len(sel) > max_score else ""))
        if st.button(label, type="primary", key="t1_score"):
            with st.spinner("Scoring with the hurdle model…"):
                try:
                    st.session_state["t1_scores"] = (scores_key, score_flights(
                        task, condition, list(sel["flight_key"].head(max_score))))
                except Exception:
                    import logging
                    logging.getLogger(__name__).exception("Scoring failed")
                    st.error("Scoring failed. Check the terminal running Streamlit for details.")
        cached = st.session_state.get("t1_scores")
        scores = cached[1] if cached and cached[0] == scores_key else None

    table = _flight_table(sel.head(max_score), task, scores)
    if scores is not None:
        _score_metrics(table, task)

    st.caption("Select a row to see its model inputs."
               + (" Departures are scored on minutes late: leaving early counts as 0."
                  if clips_early(task) else ""))
    event = st.dataframe(_display(table), hide_index=True, on_select="rerun",
                         selection_mode="single-row", key="t1_table", height=320)
    picked = event.selection.rows if event and event.selection else []
    if not picked:
        return
    row_key = table.iloc[picked[0]]["flight_key"]
    row = sel[sel["flight_key"] == row_key].iloc[0]

    st.divider()
    actual = float(row[target])
    scored = float(scored_actual(task, pd.Series([actual])).iloc[0])
    c1, c2, c3, c4 = st.columns(4)
    if clips_early(task):
        c1.metric("Minutes late", f"{scored:.0f} min",
                  delta=f"{target} {actual:+.0f} min", delta_color="off")
    else:
        c1.metric(f"Actual {target}", f"{actual:.0f} min")
    if scores is not None and row_key in set(scores["flight_key"]):
        s = scores[scores["flight_key"] == row_key].iloc[0]
        c2.metric("P(delayed > 0)", f"{s['p_delayed']:.1%}")
        if pd.notna(s["p_late15"]):
            c3.metric("P(15+ min late)", f"{s['p_late15']:.1%}",
                      delta="late 15+: yes" if actual >= 15 else "late 15+: no", delta_color="off")
        c4.metric("Predicted", f"{s['expected_delay']:.1f} min",
                  delta=f"{s['expected_delay'] - scored:+.1f} min vs actual", delta_color="off")
        _assessment(float(s["expected_delay"]))
    else:
        c2.caption("Score the flights above to see the prediction.")
    _feature_details(row, condition)


# ---------------------------------------------------------------------------
# Tab 2 — Live stream
# ---------------------------------------------------------------------------
def _scores_consumer():
    """Consumer assigned to every partition of the scores topic, positioned at the end."""
    from kafka import KafkaConsumer, TopicPartition
    c = KafkaConsumer(
        bootstrap_servers=KAFKA_BOOTSTRAP, api_version=KAFKA_API_VERSION,
        group_id=None, enable_auto_commit=False,
        value_deserializer=lambda b: json.loads(b.decode("utf-8")),
    )
    c.topics()   # forces a metadata fetch so partitions_for_topic is populated
    parts = c.partitions_for_topic(KAFKA_SCORES_TOPIC)
    if not parts:
        c.close()
        raise RuntimeError(f"Topic '{KAFKA_SCORES_TOPIC}' not found. Start the stream job first.")
    tps = [TopicPartition(KAFKA_SCORES_TOPIC, p) for p in sorted(parts)]
    c.assign(tps)
    c.seek_to_end(*tps)
    for tp in tps:
        c.position(tp)   # resolve the end offset now, before anything is published
    return c


def _status_badge(ok: bool | None, text: str) -> str:
    icon = {True: "🟢", False: "🔴", None: "🟡"}[ok]
    return f"{icon} {text}"


@st.fragment(run_every=5)
def _infra_panel() -> None:
    st.markdown("#### 1 · Infrastructure")
    if not sc.docker_ok():
        st.error("Docker is not running. Start Docker Desktop, then refresh.")
        return
    workers = sc.alive_workers()
    k_status, k_health = sc.container_state(sc.KAFKA_CONTAINER)
    kafka_ok = k_status == "running" and k_health in ("healthy", "")
    stream = sc.stream_status()

    c1, c2, c3 = st.columns(3)
    with c1:
        st.markdown(_status_badge(workers > 0 if workers >= 0 else False,
                                  f"Spark cluster: {workers} worker(s) alive" if workers >= 0
                                  else "Spark cluster: not running"))
        if workers <= 0 and st.button("Start cluster", key="btn_cluster"):
            with st.spinner("Starting Spark master and workers…"):
                ok, msg = sc.start_cluster()
            (st.success if ok else st.error)(msg)
    with c2:
        st.markdown(_status_badge(kafka_ok if k_status != "absent" else False,
                                  f"Kafka: {k_status}" + (f" ({k_health})" if k_health else "")))
        if k_status != "running" and st.button("Start Kafka", key="btn_kafka"):
            with st.spinner("Starting Kafka…"):
                ok, msg = sc.start_kafka()
            (st.success if ok else st.error)(msg)
    with c3:
        state_ok = {"running": True, "starting": None}.get(stream.state, False)
        label = f"Stream job: {stream.state}"
        if stream.state in ("running", "starting"):
            label += f" · {stream.batches} batch(es) scored"
        st.markdown(_status_badge(state_ok, label))
        if stream.state in ("running", "starting"):
            if st.button("Stop stream", key="btn_stop"):
                with st.spinner("Stopping the stream job…"):
                    ok, msg = sc.stop_stream()
                (st.success if ok else st.error)(msg)
                st.session_state.pop("replay", None)
        else:
            ready = workers > 0 and kafka_ok
            if st.button("Start stream", key="btn_stream", disabled=not ready,
                         help=None if ready else "Start the cluster and Kafka first."):
                run_id = time.strftime("%Y%m%d_%H%M%S")
                with st.spinner("Submitting the streaming job…"):
                    ok, msg = sc.start_stream(run_id)
                (st.success if ok else st.error)(msg)
                st.session_state["stream_run_id"] = run_id
                st.session_state.pop("replay", None)
    if stream.detail or stream.last_line:
        st.caption(f"{stream.detail} Last log: {stream.last_line}")
    with st.expander("Stream job log (last 60 lines)"):
        st.code(sc.stream_logs(60) or "No log yet.", language="text")
    ready = stream.state == "running" and kafka_ok
    if ready != st.session_state.get("stream_ready", False):
        # The replay panel lives outside this fragment: rerun the whole app
        # so its button picks up the new state.
        st.session_state["stream_ready"] = ready
        st.rerun()


def _replay_panel() -> None:
    st.markdown("#### 2 · Replay a test day into Kafka")
    df = load_test_set("departure", STREAMING_MODEL_CONDITION)
    st.caption(
        f"The stream scores each flight's departure and arrival delay with the "
        f"`{STREAMING_MODEL_CONDITION}` hurdle models. "
        "Each flight is sent at its prediction time (T−2h), after the airport events "
        "(departures, arrivals, flights waiting) its same-day features depend on, "
        "the same messages as `main.py --steps produce`."
    )
    day_df = _flight_filters(df, "t2", with_route=False)
    c1, c2 = st.columns(2)
    with c1:
        limit = st.number_input("Flights to replay (earliest first)", min_value=10,
                                max_value=max(10, len(day_df)), value=min(300, len(day_df)),
                                step=50, key="t2_limit",
                                help=f"{len(day_df):,} test flights on this day.")
    with c2:
        rate = st.select_slider("Publish rate (messages/s)", [50, 100, 200, 500, 1000, 0],
                                value=500, key="t2_rate",
                                format_func=lambda r: "unthrottled" if r == 0 else str(r))

    ready = st.session_state.get("stream_ready", False)
    if not ready:
        st.info("Start the stream job above. Replay unlocks once it reports **running**.")
    if st.button("▶ Replay to Kafka", type="primary", disabled=not ready, key="t2_go"):
        from src.streaming.producer import replay_flights
        flights = day_df.head(int(limit))
        try:
            consumer = _scores_consumer()
        except Exception as exc:
            st.error(f"Cannot read `{KAFKA_SCORES_TOPIC}`: {exc}")
            return
        old = st.session_state.get("replay")
        if old and old.get("consumer") is not None:
            old["consumer"].close()
        bar = st.progress(0.0, text="Publishing…")
        try:
            n_f, n_ops = replay_flights(
                flights, paths=UI_PATHS, bootstrap_servers=KAFKA_BOOTSTRAP,
                topic=KAFKA_FLIGHT_TOPIC, rate_per_sec=int(rate),
                progress_cb=lambda s, t: bar.progress(s / max(t, 1), text=f"Published {s:,} / {t:,} messages"),
            )
        except Exception as exc:
            consumer.close()
            st.error(f"Publishing failed: {exc}")
            return
        st.session_state["replay"] = {
            "id": uuid.uuid4().hex[:8],
            "consumer": consumer,
            "keys": set(int(k) for k in flights["flight_key"]),
            "actual": flights.set_index("flight_key")["DepDelay"].to_dict(),
            # Actual arrival delay of the same flights (arrival feature set)
            "actual_arr": (load_test_set("arrival", STREAMING_MODEL_CONDITION)
                           .set_index("flight_key")["ArrDelay"]
                           .reindex(flights["flight_key"]).dropna().to_dict()),
            "n_flights": n_f, "n_ops": n_ops,
            "sent_at": time.time(),
            "scores": {},
        }
        st.success(f"Published {n_f:,} flights + {n_ops:,} airport events to `{KAFKA_FLIGHT_TOPIC}`.")


@st.fragment(run_every=2)
def _results_panel() -> None:
    st.markdown("#### 3 · Live scores from `delay-predictions`")
    rep = st.session_state.get("replay")
    if not rep:
        st.caption("Scores appear here after a replay.")
        return
    try:
        polled = rep["consumer"].poll(timeout_ms=500, max_records=5000)
    except Exception as exc:
        st.error(f"Kafka read failed: {exc}")
        return
    for records in polled.values():
        for rec in records:
            v = rec.value
            key = v.get("flight_key")
            if key in rep["keys"]:
                rep["scores"][key] = v

    n_scored = len(rep["scores"])
    elapsed = time.time() - rep["sent_at"]
    c1, c2, c3, c4 = st.columns(4)
    c1.metric("Flights sent", f"{rep['n_flights']:,}")
    c2.metric("Scored so far", f"{n_scored:,}", delta=f"{n_scored / max(rep['n_flights'], 1):.0%}",
              delta_color="off")
    if n_scored == 0:
        c3.metric("Waiting", f"{elapsed:.0f} s")
        st.caption("The stream triggers every 5 s; the first batch can take longer while Spark warms up.")
        return
    res = pd.DataFrame(rep["scores"].values())
    for c in ("p_late15", "arr_p_delayed", "arr_expected_delay", "arr_p_late15"):
        if c not in res:
            res[c] = np.nan
    res = res.dropna(subset=["expected_delay"])
    # Departure: minutes late (early = 0). Arrival: signed delay.
    res["dep_raw"] = res["flight_key"].map(rep["actual"])
    res["dep_actual"] = scored_actual("departure", res["dep_raw"])
    res["arr_raw"] = res["flight_key"].map(rep.get("actual_arr", {}))
    res["arr_actual"] = scored_actual("arrival", res["arr_raw"])
    has_arr = res["arr_expected_delay"].notna().any()
    c3.metric("Departure scored", f"{res['expected_delay'].notna().sum():,}")
    c4.metric("Arrival scored", f"{res['arr_expected_delay'].notna().sum():,}" if has_arr else "not in stream",
              help=None if has_arr else "The running stream job has no arrival models. "
                                        "Stop and start the stream to load them.")

    def _task_metrics(label, pred, actual, raw, p15, note):
        ok = res[pred].notna() & res[actual].notna()
        if not ok.any():
            return
        r = res[ok]
        mae = (r[pred] - r[actual]).abs().mean()
        zero_mae = r[actual].abs().mean()
        st.markdown(f"**{label}**")
        m1, m2, m3, m4 = st.columns(4)
        m1.metric("MAE vs actual", f"{mae:.1f} min",
                  delta=f"{mae - zero_mae:+.1f} vs always on time", delta_color="inverse", help=note)
        m2.metric("Always-on-time MAE", f"{zero_mae:.1f} min")
        if r[p15].notna().any():
            m3.metric("Mean P(15+ late)", f"{r[p15].mean():.1%}",
                      delta=f"actual {(r[raw] >= 15).mean():.0%}", delta_color="off")
        m4.metric("Mean predicted vs actual", f"{r[pred].mean():.1f} min",
                  delta=f"actual {r[actual].mean():.1f} min", delta_color="off")

    _task_metrics("🛫 Departure delay", "expected_delay", "dep_actual", "dep_raw", "p_late15",
                  "Early departures count as 0.")
    if has_arr:
        _task_metrics("🛬 Arrival delay", "arr_expected_delay", "arr_actual", "arr_raw", "arr_p_late15",
                      "Signed arrival delay (early arrivals are negative).")

    cols = {
        "Sched (UTC)": pd.to_datetime(res["scheduled_departure_utc"]).dt.strftime("%m-%d %H:%M"),
        "Route": res["Origin"] + " → " + res["Dest"],
        "Airline": res["Reporting_Airline"],
        "Dep P(15+ late)": res["p_late15"].round(3),
        "Dep predicted (min)": res["expected_delay"].round(1),
        "Dep actual, early = 0": res["dep_actual"].round(0),
    }
    if has_arr:
        cols.update({
            "Arr P(15+ late)": res["arr_p_late15"].round(3),
            "Arr predicted (min)": res["arr_expected_delay"].round(1),
            "Arr actual (min)": res["arr_raw"].round(0),
        })
    cols["Scored at"] = res["scored_at"].str.slice(11, 19)
    view = pd.DataFrame(cols).sort_values("Sched (UTC)", ascending=False)
    st.dataframe(view, hide_index=True, height=360)

    agg = dict(flights=("flight_key", "size"),
               dep_predicted=("expected_delay", "mean"), dep_actual=("dep_actual", "mean"),
               dep_MAE=("dep_err", "mean"), dep_p_late15=("p_late15", "mean"))
    if has_arr:
        agg.update(arr_predicted=("arr_expected_delay", "mean"), arr_actual=("arr_raw", "mean"),
                   arr_MAE=("arr_err", "mean"), arr_p_late15=("arr_p_late15", "mean"))
    by_origin = (res.assign(dep_err=(res["expected_delay"] - res["dep_actual"]).abs(),
                            arr_err=(res["arr_expected_delay"] - res["arr_actual"]).abs())
                 .groupby("Origin").agg(**agg).round(2).reset_index())
    with st.expander("By origin airport"):
        st.dataframe(by_origin, hide_index=True)


def render_stream_tab() -> None:
    st.caption(
        f"Kafka at `{KAFKA_BOOTSTRAP}` · flights → `{KAFKA_FLIGHT_TOPIC}` → "
        f"Spark Structured Streaming on the Docker cluster → `{KAFKA_SCORES_TOPIC}`."
    )
    _infra_panel()
    st.divider()
    _replay_panel()
    st.divider()
    _results_panel()


# ---------------------------------------------------------------------------
# Main
# ---------------------------------------------------------------------------
def main() -> None:
    st.title("✈️ Flight Delay Predictor")
    st.caption("Two-stage hurdle model · trained Jan–Aug 2025 · tested on Nov–Dec 2025 "
               "flights between 10 US hub airports")

    with st.sidebar:
        st.header("Model")
        task = st.radio("Predict", list(TASKS), format_func=lambda t: TASKS[t]["label"], key="task")
        condition = st.radio("Feature set", list(CONDITIONS), format_func=CONDITIONS.get,
                             key="condition")
        shown = DATA_ROOT.relative_to(_REPO_ROOT) if DATA_ROOT.is_relative_to(_REPO_ROOT) else DATA_ROOT
        st.caption(f"Data and models: `{shown}`")
        st.caption(f"Inputs: {len(BTS_FEATURE_COLS)} schedule features + weather"
                   + (" + same-day airport, storms, holidays" if condition == "full" else ""))
        st.caption("The live stream scores departure and arrival delay for every flight with the "
                   f"`{STREAMING_MODEL_CONDITION}` models.")

    tab1, tab2 = st.tabs(["🔎 Test flights", "📡 Live stream"])
    with tab1:
        render_test_flights_tab(task, condition)
    with tab2:
        render_stream_tab()


if __name__ == "__main__":
    main()
