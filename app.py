from datetime import datetime, timedelta
from pathlib import Path
import io
import json
import os
import random

import pandas as pd
import plotly.express as px
import streamlit as st
from sklearn.ensemble import RandomForestClassifier
from sklearn.metrics import accuracy_score
from sklearn.model_selection import train_test_split
from sqlalchemy import Column, DateTime, Float, Integer, MetaData, String, Table, Text, insert, inspect, select, text

from production_utils import (
    apply_named_migration,
    configure_logging,
    create_app_engine,
    ensure_authorized_session,
    ensure_core_tables,
    load_audit_events,
    load_settings,
    record_audit_event,
    render_shell,
    seed_admin_user,
    validate_runtime_settings,
)

BASE_DIR = Path(__file__).resolve().parent
APP_SLUG = "predictive-maintenance-dashboard"
APP_NAME = "Predictive Maintenance Dashboard"
ACCENT = "#2b8cda"
SETTINGS = load_settings(APP_SLUG, APP_NAME, BASE_DIR, "predictive_maintenance.db")
ENGINE = create_app_engine(SETTINGS.database_url)

METADATA = MetaData()

condition_events = Table(
    "condition_events",
    METADATA,
    Column("id", Integer, primary_key=True, autoincrement=True),
    Column("machine", String(128), nullable=False),
    Column("recorded_at", DateTime(timezone=True), nullable=False),
    Column("vibration", Float, nullable=False),
    Column("temperature", Float, nullable=False),
    Column("runtime", Float, nullable=False),
    Column("pressure", Float, nullable=False),
    Column("load", Float, nullable=False),
    Column("health", String(32), nullable=False),
    Column("source", String(32), nullable=False, default="seed"),
)

model_runs = Table(
    "model_training_runs",
    METADATA,
    Column("id", Integer, primary_key=True, autoincrement=True),
    Column("machine", String(128), nullable=False),
    Column("trained_at", DateTime(timezone=True), nullable=False),
    Column("accuracy", Float, nullable=False),
    Column("sample_count", Integer, nullable=False),
    Column("lookback_days", Integer, nullable=False),
    Column("data_source", String(128), nullable=False),
    Column("feature_importance_json", Text, nullable=False),
    Column("created_by", String(128), nullable=False),
)

CONDITION_DATA_PATH = os.getenv("APP_CONDITION_DATA_PATH", "").strip()
REQUIRED_COLUMNS = ["machine", "recorded_at", "vibration", "temperature", "runtime", "pressure", "load"]


def classify(vibration: float, temperature: float, load: float) -> str:
    score = 0
    score += 2 if vibration > 6.2 else 1 if vibration > 4.8 else 0
    score += 2 if temperature > 78 else 1 if temperature > 66 else 0
    score += 2 if load > 86 else 1 if load > 72 else 0
    if score >= 4:
        return "Critical"
    if score >= 2:
        return "Warning"
    return "Normal"


def run_migrations() -> bool:
    applied = apply_named_migration(
        ENGINE,
        "001_initial",
        "Create predictive maintenance base schema",
        lambda engine: METADATA.create_all(engine),
    )
    applied_source = apply_named_migration(
        ENGINE,
        "002_condition_source_and_model_runs",
        "Add condition source tracking and model training history",
        migrate_source_and_model_runs,
    )
    return applied or applied_source


def migrate_source_and_model_runs(engine) -> None:
    inspector = inspect(engine)
    columns = {column["name"] for column in inspector.get_columns("condition_events")}
    with engine.begin() as conn:
        if "source" not in columns:
            conn.execute(text("ALTER TABLE condition_events ADD COLUMN source VARCHAR(32) NOT NULL DEFAULT 'seed'"))
    model_runs.create(engine, checkfirst=True)


def normalize_condition_frame(frame: pd.DataFrame, source_label: str) -> pd.DataFrame:
    missing = [column for column in REQUIRED_COLUMNS if column not in frame.columns]
    if missing:
        raise ValueError(f"Condition data is missing columns: {', '.join(missing)}")
    normalized = frame.copy()
    normalized["machine"] = normalized["machine"].astype(str).str.strip()
    normalized["recorded_at"] = pd.to_datetime(normalized["recorded_at"], utc=True, errors="coerce")
    if normalized["recorded_at"].isna().any():
        raise ValueError("Every row must include a valid recorded_at timestamp.")
    for column in ["vibration", "temperature", "runtime", "pressure", "load"]:
        normalized[column] = pd.to_numeric(normalized[column], errors="coerce")
        if normalized[column].isna().any():
            raise ValueError(f"Column '{column}' contains invalid numeric values.")
        if (normalized[column] < 0).any():
            raise ValueError(f"Column '{column}' cannot contain negative values.")

    if "health" not in normalized.columns:
        normalized["health"] = normalized.apply(
            lambda row: classify(row["vibration"], row["temperature"], row["load"]),
            axis=1,
        )
    else:
        normalized["health"] = normalized["health"].astype(str).str.strip()
        missing_health = normalized["health"].isin(["", "nan", "None"])
        normalized.loc[missing_health, "health"] = normalized.loc[missing_health].apply(
            lambda row: classify(row["vibration"], row["temperature"], row["load"]),
            axis=1,
        )

    normalized["source"] = source_label
    normalized = normalized.drop_duplicates(subset=["machine", "recorded_at"], keep="last")
    return normalized[REQUIRED_COLUMNS + ["health", "source"]]


def store_condition_events(frame: pd.DataFrame) -> int:
    rows = frame.copy()
    rows["recorded_at"] = rows["recorded_at"].apply(lambda value: pd.Timestamp(value).to_pydatetime())
    with ENGINE.begin() as conn:
        conn.execute(insert(condition_events), rows.to_dict(orient="records"))
    return int(len(rows.index))


def import_condition_dataset(csv_bytes: bytes, source_label: str) -> int:
    frame = pd.read_csv(io.BytesIO(csv_bytes))
    normalized = normalize_condition_frame(frame, source_label)
    return store_condition_events(normalized)


def setup_database() -> None:
    run_migrations()
    with ENGINE.begin() as conn:
        existing = conn.execute(select(condition_events.c.id)).first()
        if existing is not None:
            return
        if CONDITION_DATA_PATH:
            imported = import_condition_dataset(Path(CONDITION_DATA_PATH).read_bytes(), "mounted-csv")
            if imported:
                return
        if not SETTINGS.seed_demo_data:
            return
        random.seed(23)
        machines = ["Compressor A", "Rotor Cell 2", "Hydraulic Press", "Bench Drive 5"]
        rows = []
        now = datetime.now().astimezone()
        for index in range(220):
            machine = random.choice(machines)
            vibration = round(random.uniform(2.4, 7.4), 2)
            temperature = round(random.uniform(48, 88), 2)
            runtime = round(random.uniform(120, 980), 2)
            pressure = round(random.uniform(3.6, 8.2), 2)
            load = round(random.uniform(45, 96), 2)
            rows.append(
                {
                    "machine": machine,
                    "recorded_at": now - timedelta(hours=index * 4),
                    "vibration": vibration,
                    "temperature": temperature,
                    "runtime": runtime,
                    "pressure": pressure,
                    "load": load,
                    "health": classify(vibration, temperature, load),
                    "source": "seed",
                }
            )
        conn.execute(insert(condition_events), rows)


def load_data() -> pd.DataFrame:
    with ENGINE.begin() as conn:
        data = pd.read_sql(select(condition_events).order_by(condition_events.c.recorded_at), conn)
    if not data.empty:
        data["recorded_at"] = pd.to_datetime(data["recorded_at"], utc=True)
    return data


def load_model_runs() -> pd.DataFrame:
    with ENGINE.begin() as conn:
        data = pd.read_sql(select(model_runs).order_by(model_runs.c.trained_at.desc()), conn)
    if not data.empty:
        data["trained_at"] = pd.to_datetime(data["trained_at"], utc=True)
    return data


def train_model(data: pd.DataFrame) -> tuple[RandomForestClassifier, float]:
    features = data[["vibration", "temperature", "runtime", "pressure", "load"]]
    target = data["health"]
    model = RandomForestClassifier(n_estimators=160, random_state=42)
    if len(data.index) < 12 or target.nunique() < 2 or target.value_counts().min() < 2:
        model.fit(features, target)
        return model, 1.0
    x_train, x_test, y_train, y_test = train_test_split(features, target, test_size=0.25, random_state=42, stratify=target)
    model.fit(x_train, y_train)
    accuracy = accuracy_score(y_test, model.predict(x_test))
    return model, accuracy


def record_model_run(machine: str, accuracy: float, sample_count: int, lookback_days: int, actor: str, data_source: str, model: RandomForestClassifier) -> None:
    with ENGINE.begin() as conn:
        conn.execute(
            insert(model_runs).values(
                machine=machine,
                trained_at=datetime.now().astimezone(),
                accuracy=accuracy,
                sample_count=sample_count,
                lookback_days=lookback_days,
                data_source=data_source,
                feature_importance_json=json.dumps(
                    {
                        "vibration": round(float(model.feature_importances_[0]), 5),
                        "temperature": round(float(model.feature_importances_[1]), 5),
                        "runtime": round(float(model.feature_importances_[2]), 5),
                        "pressure": round(float(model.feature_importances_[3]), 5),
                        "load": round(float(model.feature_importances_[4]), 5),
                    }
                ),
                created_by=actor,
            )
        )


def main() -> None:
    configure_logging(SETTINGS)
    validate_runtime_settings(SETTINGS)
    render_shell(
        SETTINGS,
        ACCENT,
        APP_NAME,
        "Condition monitoring with health-class estimation, train/test model scoring, and operator-facing maintenance recommendations.",
        eyebrow="Industrial Condition Monitoring",
    )
    ensure_core_tables(ENGINE)
    seed_admin_user(ENGINE, SETTINGS)
    current_user = ensure_authorized_session(ENGINE, SETTINGS, {"viewer", "operator", "engineer", "manager", "admin"})
    setup_database()
    data = load_data()
    can_import = current_user.role in {"engineer", "manager", "admin"}

    with st.sidebar:
        st.subheader("Filter Scope")
        machine = st.selectbox("Machine", sorted(data["machine"].unique().tolist())) if not data.empty else "No machine data"
        lookback_days = st.slider("Lookback window (days)", 3, 30, 14)
        upload = st.file_uploader("Import condition CSV", type=["csv"])
        if upload is not None and st.button("Import condition data", use_container_width=True, disabled=not can_import):
            try:
                imported = import_condition_dataset(upload.getvalue(), "uploaded-csv")
                record_audit_event(
                    ENGINE,
                    SETTINGS,
                    current_user.username,
                    "condition_data.imported",
                    "condition_event",
                    machine,
                    {"rows": imported, "filename": upload.name},
                )
                st.success(f"Imported {imported} condition records.")
                st.rerun()
            except Exception as exc:  # pragma: no cover
                st.error(str(exc))
        refresh_snapshot = st.button("Refresh training snapshot", use_container_width=True)
        if CONDITION_DATA_PATH:
            st.caption(f"Mounted source: {CONDITION_DATA_PATH}")

    if data.empty:
        st.warning("No condition data is available yet. Import a CSV file or mount APP_CONDITION_DATA_PATH.")
        return

    filtered = data[
        (data["machine"] == machine)
        & (data["recorded_at"] >= pd.Timestamp.now(tz="UTC").floor("min") - pd.Timedelta(days=lookback_days))
    ].copy()
    if filtered.empty:
        filtered = data[data["machine"] == machine].tail(30).copy()

    model, accuracy = train_model(data)
    if refresh_snapshot:
        record_model_run(
            machine=machine,
            accuracy=accuracy,
            sample_count=len(data.index),
            lookback_days=lookback_days,
            actor=current_user.username,
            data_source=", ".join(sorted(data["source"].astype(str).unique().tolist())),
            model=model,
        )
        record_audit_event(
            ENGINE,
            SETTINGS,
            current_user.username,
            "model.refreshed",
            "predictive_model",
            machine,
            {"lookback_days": lookback_days, "sample_count": len(data.index), "accuracy": round(float(accuracy), 4)},
        )
        st.success("Training snapshot stored.")
    latest = filtered.iloc[-1]
    latest_features = latest[["vibration", "temperature", "runtime", "pressure", "load"]].to_frame().T
    prediction = model.predict(latest_features)[0]

    metric_1, metric_2, metric_3, metric_4 = st.columns(4)
    metric_1.metric("Machine", machine)
    metric_2.metric("Latest health", prediction)
    metric_3.metric("Warning events", int(filtered["health"].eq("Warning").sum()))
    metric_4.metric("Model accuracy", f"{accuracy * 100:.1f}%")

    trend_fig = px.line(
        filtered,
        x="recorded_at",
        y=["vibration", "temperature", "load"],
        title="Condition trend view",
        color_discrete_sequence=["#2b8cda", "#73afe6", "#194f7a"],
    )
    trend_fig.update_layout(plot_bgcolor="rgba(0,0,0,0)", paper_bgcolor="rgba(0,0,0,0)")

    health_counts = filtered.groupby("health", as_index=False).size()
    health_fig = px.bar(
        health_counts,
        x="health",
        y="size",
        title="Health class distribution",
        color="health",
        color_discrete_map={"Normal": "#8cc4f1", "Warning": "#4c9bdd", "Critical": "#16548b"},
    )
    health_fig.update_layout(plot_bgcolor="rgba(0,0,0,0)", paper_bgcolor="rgba(0,0,0,0)")

    feature_fig = px.bar(
        pd.DataFrame({"feature": ["vibration", "temperature", "runtime", "pressure", "load"], "importance": model.feature_importances_}),
        x="importance",
        y="feature",
        orientation="h",
        title="Model feature importance",
        color_discrete_sequence=[ACCENT],
    )
    feature_fig.update_layout(plot_bgcolor="rgba(0,0,0,0)", paper_bgcolor="rgba(0,0,0,0)")

    col_a, col_b = st.columns([1.15, 0.85])
    with col_a:
        st.plotly_chart(trend_fig, use_container_width=True)
    with col_b:
        st.plotly_chart(health_fig, use_container_width=True)
        recommendation = {
            "Normal": "Keep the current maintenance interval and continue monitoring.",
            "Warning": "Schedule inspection during the next planned stop and review trending sensors.",
            "Critical": "Escalate to maintenance immediately and prepare condition-based intervention.",
        }[prediction]
        st.info(f"Recommendation: {recommendation}")

    training_runs = load_model_runs()
    tab_log, tab_model, tab_history, tab_audit = st.tabs(["Condition Log", "Model Review", "Training History", "Audit Trail"])
    with tab_log:
        st.dataframe(filtered.sort_values("recorded_at", ascending=False), use_container_width=True, hide_index=True)
    with tab_model:
        st.plotly_chart(feature_fig, use_container_width=True)
        st.caption("The model can train from uploaded or mounted datasets, and refresh events are persisted in the training history.")
    with tab_history:
        st.dataframe(training_runs, use_container_width=True, hide_index=True)
    with tab_audit:
        st.dataframe(load_audit_events(ENGINE, SETTINGS, 40), use_container_width=True, hide_index=True)


if __name__ == "__main__":
    main()
