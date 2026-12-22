"""M-5 y B-7: el benchmark usa los mismos ids que la API, avisa de colisiones y precalienta."""

import importlib.util
import json
import re
import sys
import types
from pathlib import Path

import pytest

from app.application.identifiers import document_id_from_filename

SCRIPT = Path(__file__).resolve().parents[2] / "scripts" / "benchmark_golden_set.py"
VALID_ID = re.compile(r"[A-Za-z0-9_-]{1,80}")


@pytest.fixture(scope="module")
def bench():
    spec = importlib.util.spec_from_file_location("benchmark_golden_set_under_test", SCRIPT)
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


@pytest.mark.parametrize(
    "name",
    [
        "D14261007021.pdf",
        "D14261007021 (copia).pdf",
        "acta firmada con espacios.pdf",
        "Pérez Núñez 2024.pdf",
        "reporte.v2.final.pdf",
        "a" * 200 + ".pdf",
        "CON.pdf",
        "...pdf",
    ],
)
def test_document_id_matches_api_and_is_valid_for_the_pipeline(bench, name):
    document_id = bench.document_id_from_path(Path(name))

    assert document_id == document_id_from_filename(name)
    assert VALID_ID.fullmatch(document_id), document_id


def _record(bench, doc_id, file_name, status="SIGNATURE_FOUND"):
    return {
        "document_id": bench.log_label(doc_id),
        "status": status,
        "signatures": 1,
        "out_of_form_region": 0,
        "processing_time_ms": 10,
        "_document_id": doc_id,
        "_file_stem": Path(file_name).stem,
        "_file_name": file_name,
    }


def test_collisions_are_reported_without_leaking_names(bench):
    records = [
        _record(bench, "D14261007021", "D14261007021.pdf"),
        _record(bench, "D14261007021", "D14261007021 (copia).pdf"),
        _record(bench, "otro_documento", "otro documento.pdf"),
    ]

    assert bench.find_id_collisions(records) == {"D14261007021": 2}
    report = bench.build_report(records)
    assert report["document_id_collisions"] == {"D14261007021": 2}
    assert "copia" not in json.dumps(report)


def test_report_has_no_collision_key_when_ids_are_unique(bench):
    records = [_record(bench, "D14261007021", "a.pdf"), _record(bench, "D14261007022", "b.pdf")]
    assert "document_id_collisions" not in bench.build_report(records)


def test_main_warms_models_up_before_processing_and_warns_on_collisions(
    bench, tmp_path, monkeypatch, capsys
):
    for name in ("D14261007021.pdf", "D14261007021 (copia).pdf"):
        (tmp_path / name).write_bytes(b"%PDF-1.4")
    events: list[str] = []

    class FakeResult:
        status = "NO_SIGNATURE"
        extracted_signatures: tuple = ()
        rejected_extractions: tuple = ()
        processing_time_ms = 5

    class FakeProcess:
        def process(self, path, document_id, correlation_id):
            events.append(f"process:{document_id}")
            return FakeResult()

    class FakeContainer:
        process_document = FakeProcess()

        def warm_up(self):
            events.append("warm_up")
            return {"modelo": "loaded"}

    container_module = types.ModuleType("app.interfaces.container")
    container_module.build_container = lambda settings: FakeContainer()
    settings_module = types.ModuleType("app.settings")
    settings_module.get_settings = lambda: object()
    monkeypatch.setitem(sys.modules, "app.interfaces.container", container_module)
    monkeypatch.setitem(sys.modules, "app.settings", settings_module)

    output = tmp_path / "out" / "report.json"
    code = bench.main(["--input-dir", str(tmp_path), "--output", str(output)])

    assert code == 0
    assert events[0] == "warm_up"
    assert events[1:] == ["process:D14261007021", "process:D14261007021"]
    captured = capsys.readouterr()
    assert "AVISO" in captured.err
    assert "D14261007021" in captured.err
    assert json.loads(output.read_text(encoding="utf-8"))["document_id_collisions"] == {
        "D14261007021": 2
    }
