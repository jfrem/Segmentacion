"""Validated environment configuration; all paths are rooted in the project."""

from functools import lru_cache
from pathlib import Path
from tempfile import gettempdir
from typing import Annotated, Literal, Self

from pydantic import Field, SecretStr, field_validator, model_validator
from pydantic_settings import BaseSettings, NoDecode, SettingsConfigDict

PROJECT_ROOT = Path(__file__).resolve().parents[1]


class Settings(BaseSettings):
    model_config = SettingsConfigDict(
        env_file=PROJECT_ROOT / ".env",
        env_ignore_empty=True,
        extra="ignore",
        validate_default=True,
        # A failed validation must never echo input values such as DB_PASSWORD or API_KEYS.
        hide_input_in_errors=True,
    )

    auth_enabled: bool = False
    api_keys: Annotated[list[SecretStr], NoDecode] = Field(default_factory=list)
    # Optional key for derived document ids; unset means a random key per process.
    id_hash_secret: SecretStr = SecretStr("")
    cors_allowed_origins: Annotated[list[str], NoDecode] = Field(
        default_factory=lambda: [
            "http://localhost:3000",
            "http://127.0.0.1:3000",
            "http://localhost:8000",
            "http://127.0.0.1:8000",
        ]
    )
    log_level: Literal["CRITICAL", "ERROR", "WARNING", "INFO", "DEBUG", "NOTSET"] = "INFO"
    signature_model_path: Path = Path("models/signature_v3_seg.pt")
    doc_classifier_model_path: Path = Path("models/doc_classifier_v1.pt")
    ink_separator_model_path: Path = Path("models/ink_separator_unet.pt")
    warmup_models: bool = True
    max_concurrent_inferences: int = Field(default=2, ge=1)
    output_dir: Path = Path("predictions/pipeline")
    predictions_ttl_seconds: int = Field(default=3600, ge=0)
    export_debug_image: bool = False
    analyze_allowed_dirs: Annotated[list[Path], NoDecode] = Field(
        default_factory=lambda: [PROJECT_ROOT, Path(gettempdir())]
    )
    max_upload_size_bytes: int = Field(default=26214400, ge=1, le=268435456)
    max_total_files: int = Field(default=10, ge=1, le=100)
    max_pdf_pages: int = Field(default=10, ge=1, le=200)
    pdf_dpi: int = Field(default=200, ge=72, le=600)
    pdf_max_dimension: int = Field(default=2800, ge=256, le=8000)
    signature_max_export_dimension: int = Field(default=1600, ge=64, le=8000)
    doc_classifier_image_size: int = Field(default=512, ge=32, le=2048)
    doc_classifier_min_confidence: float = Field(default=0.75, ge=0, le=1)
    doc_classifier_rotation_rescue_confidence: float = Field(default=0.80, ge=0, le=1)
    detection_confidence: float = Field(default=0.15, ge=0, le=1)
    support_detection_confidence: float = Field(default=0.10, ge=0, le=1)
    webcam_detection_confidence: float = Field(default=0.45, ge=0, le=1)
    decision_score_threshold: float = Field(default=0.60, ge=0, le=1)
    duplicate_iou_threshold: float = Field(default=0.50, ge=0, le=1)
    duplicate_containment_threshold: float = Field(default=0.75, ge=0, le=1)
    form_min_confidence: float = Field(default=0.60, ge=0, le=1)
    form_min_containment: float = Field(default=0.70, ge=0, le=1)
    form_margin_ratio: float = Field(default=0.03, ge=0, le=0.5)
    form_lower_band: float = Field(default=0.88, ge=0, le=1)
    live_acta_confidence: float = Field(default=0.80, ge=0, le=1)
    live_firma_confidence: float = Field(default=0.70, ge=0, le=1)
    live_min_quality_score: float = Field(default=0.55, ge=0, le=1)
    live_stability_window: int = Field(default=5, ge=1, le=100)
    live_stability_required: int = Field(default=3, ge=1, le=100)
    live_stability_iou_threshold: float = Field(default=0.35, ge=0, le=1)
    db_server: str = ""
    db_database: str = ""
    db_user: str = ""
    db_password: SecretStr = SecretStr("")
    db_port: int = Field(default=1433, ge=1, le=65535)
    db_driver: str = "ODBC Driver 18 for SQL Server"
    db_encrypt: Literal["yes", "no"] = "yes"
    db_trust_server_certificate: Literal["yes", "no"] = "yes"
    db_timeout: int = Field(default=10, ge=1, le=600)
    erp_soap_url: str = "https://mantisficc.discolmets.com.co:8439/FiccReportes/agetappdocumentos"

    @field_validator("api_keys", "cors_allowed_origins", "analyze_allowed_dirs", mode="before")
    @classmethod
    def split_csv(cls, value):
        if isinstance(value, str):
            return [item.strip() for item in value.split(",") if item.strip()]
        return value

    @field_validator(
        "signature_model_path",
        "doc_classifier_model_path",
        "ink_separator_model_path",
        "output_dir",
    )
    @classmethod
    def resolve_path(cls, value: Path) -> Path:
        return (PROJECT_ROOT / value).resolve()

    @field_validator("analyze_allowed_dirs")
    @classmethod
    def resolve_directories(cls, values: list[Path]) -> list[Path]:
        return [(PROJECT_ROOT / value).resolve() for value in values]

    @field_validator("log_level", mode="before")
    @classmethod
    def normalize_log_level(cls, value):
        return value.strip().upper() if isinstance(value, str) else value

    @field_validator("db_encrypt", "db_trust_server_certificate", mode="before")
    @classmethod
    def normalize_odbc_flag(cls, value):
        return value.strip().lower() if isinstance(value, str) else value

    @model_validator(mode="after")
    def validate_auth(self) -> Self:
        self.api_keys = [key for key in self.api_keys if key.get_secret_value().strip()]
        if self.auth_enabled and not self.api_keys:
            raise ValueError("AUTH_ENABLED requiere API_KEYS")
        if "*" in self.cors_allowed_origins:
            raise ValueError("CORS_ALLOWED_ORIGINS no puede incluir '*' con credenciales activas")
        if self.live_stability_required > self.live_stability_window:
            raise ValueError("LIVE_STABILITY_REQUIRED no puede superar LIVE_STABILITY_WINDOW")
        return self


@lru_cache
def get_settings() -> Settings:
    return Settings()
