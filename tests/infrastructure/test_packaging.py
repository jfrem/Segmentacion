"""M-6 y B-9: el empaquetado desactiva la telemetria de Ultralytics y falla ante un 404."""

import re
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]


def test_dockerfile_disables_ultralytics_telemetry_and_autoinstall():
    dockerfile = (ROOT / "Dockerfile").read_text(encoding="utf-8")

    assert re.search(r"YOLO_OFFLINE=true", dockerfile)
    assert re.search(r"YOLO_AUTOINSTALL=false", dockerfile)
    # Las variables deben estar antes de CMD (entorno del proceso).
    assert dockerfile.index("YOLO_OFFLINE=true") < dockerfile.index("\nCMD ")


def test_dockerfile_curl_fails_on_http_errors():
    dockerfile = (ROOT / "Dockerfile").read_text(encoding="utf-8")

    assert "curl -fsSL" in dockerfile
    assert "curl -sSL" not in dockerfile


def test_env_example_documents_yolo_flags():
    lines = (ROOT / ".env.example").read_text(encoding="utf-8").splitlines()

    assert "YOLO_OFFLINE=true" in lines
    assert "YOLO_AUTOINSTALL=false" in lines


def test_readme_mentions_ultralytics_telemetry_note():
    readme = (ROOT / "README.md").read_text(encoding="utf-8")

    assert "YOLO_OFFLINE" in readme
    assert "YOLO_AUTOINSTALL" in readme
