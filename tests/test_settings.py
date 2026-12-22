from pathlib import Path

import pytest
from pydantic import ValidationError

from app.settings import PROJECT_ROOT, Settings


@pytest.fixture(autouse=True)
def clean_environment(monkeypatch):
    for field in Settings.model_fields:
        monkeypatch.delenv(field.upper(), raising=False)


def test_settings_defaults():
    settings = Settings(_env_file=None)
    assert not settings.auth_enabled
    assert not settings.export_debug_image
    assert settings.api_keys == []
    assert settings.predictions_ttl_seconds == 3600
    assert settings.max_concurrent_inferences == 2
    assert settings.signature_model_path == PROJECT_ROOT / "models/signature_v3_seg.pt"
    assert len(settings.cors_allowed_origins) == 4
    assert settings.db_password.get_secret_value() == ""


def test_csv_lists_and_relative_paths(monkeypatch):
    monkeypatch.setenv("API_KEYS", " one, two, ,")
    monkeypatch.setenv("CORS_ALLOWED_ORIGINS", " http://localhost:3000, http://example.test ")
    monkeypatch.setenv("ANALYZE_ALLOWED_DIRS", "assets, models")
    settings = Settings(_env_file=None)
    assert [key.get_secret_value() for key in settings.api_keys] == ["one", "two"]
    assert settings.cors_allowed_origins == ["http://localhost:3000", "http://example.test"]
    assert settings.analyze_allowed_dirs == [PROJECT_ROOT / "assets", PROJECT_ROOT / "models"]
    assert Settings(_env_file=None, output_dir=Path("out")).output_dir == PROJECT_ROOT / "out"


def test_empty_variables_use_defaults(monkeypatch):
    for name in ("AUTH_ENABLED", "API_KEYS", "PREDICTIONS_TTL_SECONDS", "CORS_ALLOWED_ORIGINS"):
        monkeypatch.setenv(name, "")
    settings = Settings(_env_file=None)
    assert settings.auth_enabled is False
    assert settings.api_keys == []
    assert settings.predictions_ttl_seconds == 3600
    assert len(settings.cors_allowed_origins) == 4


def test_auth_requires_nonempty_keys(monkeypatch):
    monkeypatch.setenv("AUTH_ENABLED", "true")
    with pytest.raises(ValidationError, match="API_KEYS"):
        Settings(_env_file=None)
    monkeypatch.setenv("API_KEYS", " , ")
    with pytest.raises(ValidationError, match="API_KEYS"):
        Settings(_env_file=None)
    monkeypatch.setenv("API_KEYS", "test-key")
    assert Settings(_env_file=None).auth_enabled


@pytest.mark.parametrize(
    "kwargs", [{"max_concurrent_inferences": 0}, {"predictions_ttl_seconds": -1}]
)
def test_invalid_limits(kwargs):
    with pytest.raises(ValidationError):
        Settings(_env_file=None, **kwargs)


@pytest.mark.parametrize(
    "kwargs",
    [
        {"max_upload_size_bytes": 0},
        {"max_total_files": 0},
        {"max_pdf_pages": 0},
        {"pdf_dpi": 10},
        {"pdf_max_dimension": 10},
        {"detection_confidence": 1.5},
        {"detection_confidence": -0.1},
        {"support_detection_confidence": 2},
        {"decision_score_threshold": 1.01},
        {"live_acta_confidence": -1},
        {"live_stability_window": 0},
        {"live_stability_iou_threshold": 3},
        {"db_port": 0},
        {"db_port": 70000},
        {"db_timeout": 0},
    ],
)
def test_out_of_range_values_are_rejected(kwargs):
    with pytest.raises(ValidationError):
        Settings(_env_file=None, **kwargs)


def test_range_boundaries_are_accepted():
    settings = Settings(_env_file=None, detection_confidence=0, decision_score_threshold=1)
    assert settings.detection_confidence == 0
    assert settings.decision_score_threshold == 1


def test_stability_required_cannot_exceed_window():
    with pytest.raises(ValidationError, match="LIVE_STABILITY_REQUIRED"):
        Settings(_env_file=None, live_stability_window=5, live_stability_required=6)
    settings = Settings(_env_file=None, live_stability_window=5, live_stability_required=5)
    assert settings.live_stability_required == 5


def test_stability_rule_applies_to_environment(monkeypatch):
    monkeypatch.setenv("LIVE_STABILITY_REQUIRED", "6")
    with pytest.raises(ValidationError, match="LIVE_STABILITY_REQUIRED"):
        Settings(_env_file=None)


def test_validation_errors_never_echo_secrets(monkeypatch):
    secret = "FICTITIOUS-db-secret-7f3a"
    key = "FICTITIOUS-api-key-91bc"
    monkeypatch.setenv("AUTH_ENABLED", "true")
    monkeypatch.setenv("DB_SERVER", "db.example.test")
    monkeypatch.setenv("DB_DATABASE", "erp")
    monkeypatch.setenv("DB_USER", "svc")
    monkeypatch.setenv("DB_PASSWORD", secret)
    with pytest.raises(ValidationError) as caught:
        Settings(_env_file=None)  # AUTH_ENABLED without API_KEYS fails in the model validator
    assert "API_KEYS" in str(caught.value)
    assert secret not in str(caught.value)
    assert secret not in repr(caught.value)
    monkeypatch.setenv("API_KEYS", key)
    monkeypatch.setenv("MAX_TOTAL_FILES", "0")
    with pytest.raises(ValidationError) as caught:
        Settings(_env_file=None)
    for text in (str(caught.value), repr(caught.value)):
        assert secret not in text
        assert key not in text


def test_secrets_are_masked_in_repr():
    settings = Settings(_env_file=None, db_password="FICTITIOUS-pw", api_keys=["FICTITIOUS-k"])
    assert "FICTITIOUS" not in repr(settings)


def test_operational_config_normalization_and_validation(monkeypatch):
    monkeypatch.setenv("LOG_LEVEL", " debug ")
    monkeypatch.setenv("DB_ENCRYPT", " NO ")
    monkeypatch.setenv("DB_TRUST_SERVER_CERTIFICATE", " Yes ")
    settings = Settings(_env_file=None)
    assert settings.log_level == "DEBUG"
    assert settings.db_encrypt == "no"
    assert settings.db_trust_server_certificate == "yes"

    for field, bad_value in (
        ("log_level", "VERBOSE"),
        ("db_encrypt", "yes;TrustServerCertificate=yes"),
        ("db_trust_server_certificate", "true"),
        ("cors_allowed_origins", ["*"]),
    ):
        with pytest.raises(ValidationError):
            Settings(_env_file=None, **{field: bad_value})
