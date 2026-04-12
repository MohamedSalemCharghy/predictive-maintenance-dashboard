from dataclasses import replace

import app
import production_utils


def build_isolated_app(tmp_path, monkeypatch):
    settings = replace(
        app.SETTINGS,
        database_url=f"sqlite:///{tmp_path / 'predictive_test.db'}",
        require_login=False,
        seed_demo_data=True,
        base_dir=tmp_path,
    )
    engine = production_utils.create_app_engine(settings.database_url)
    monkeypatch.setattr(app, "SETTINGS", settings)
    monkeypatch.setattr(app, "ENGINE", engine)
    return engine


def test_classify_thresholds():
    assert app.classify(3.0, 55.0, 60.0) == "Normal"
    assert app.classify(5.1, 67.0, 70.0) == "Warning"
    assert app.classify(6.8, 81.0, 90.0) == "Critical"


def test_train_model_on_seeded_data(tmp_path, monkeypatch):
    engine = build_isolated_app(tmp_path, monkeypatch)
    app.setup_database()
    data = app.load_data()
    model, accuracy = app.train_model(data)
    assert len(model.feature_importances_) == 5
    assert 0.0 <= accuracy <= 1.0
    app.METADATA.drop_all(engine)


def test_import_condition_dataset_records_source(tmp_path, monkeypatch):
    engine = build_isolated_app(tmp_path, monkeypatch)
    app.run_migrations()
    inserted = app.import_condition_dataset(
        (
            b"machine,recorded_at,vibration,temperature,runtime,pressure,load\n"
            b"Compressor A,2026-04-11T08:00:00Z,4.9,69.0,310,5.8,71\n"
        ),
        "uploaded-csv",
    )
    data = app.load_data()
    assert inserted == 1
    assert data["source"].iloc[0] == "uploaded-csv"
    app.METADATA.drop_all(engine)
