"""Benchmark del conjunto dorado: procesa PDFs y resume estados, aciertos y latencias.

Uso:
    python scripts/benchmark_golden_set.py --input-dir <carpeta con PDFs> \
        [--manifest manifiesto.csv] [--baseline batch_summary.json] \
        [--output predictions/benchmark.json] [--limit N]

El manifiesto es un CSV con columnas `document_id,expected_status,expected_signatures`.
Sale con codigo 1 si falla alguna expectativa del manifiesto.

Los PDFs de entrada pueden contener datos de pacientes: el informe solo incluye identificadores
de dispensacion o un hash corto del nombre, nunca texto del documento.
"""

from __future__ import annotations

import argparse
import csv
import json
import math
import sys
import time
from collections import Counter
from pathlib import Path
from typing import Any

PROJECT_ROOT = Path(__file__).resolve().parents[1]
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

from app.application.identifiers import document_id_from_filename  # noqa: E402
from app.infrastructure.logging import loggable_document_id as log_label  # noqa: E402

OUT_OF_FORM_REGION = "out_of_form_region"


def parse_args(argv: list[str] | None = None) -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description="Benchmark del pipeline de extraccion sobre un conjunto de PDFs."
    )
    parser.add_argument("--input-dir", required=True, type=Path, help="Carpeta con los PDFs.")
    parser.add_argument(
        "--manifest",
        type=Path,
        default=None,
        help="CSV opcional: document_id,expected_status,expected_signatures.",
    )
    parser.add_argument(
        "--output",
        type=Path,
        default=Path("predictions/benchmark.json"),
        help="Archivo JSON del informe (por defecto predictions/benchmark.json).",
    )
    parser.add_argument(
        "--limit", type=int, default=0, help="Maximo de PDFs a procesar (0 = todos)."
    )
    parser.add_argument(
        "--baseline",
        type=Path,
        default=None,
        help="batch_summary.json opcional del legado (scripts/run_batch.py).",
    )
    return parser.parse_args(argv)


def document_id_from_path(pdf_path: Path) -> str:
    """Mismo identificador que usa la API (`document_id_from_filename`): valido para el pipeline.

    El nombre sin extension no sirve tal cual: el pipeline solo admite `[A-Za-z0-9_-]{1,80}`.
    """
    return document_id_from_filename(pdf_path.name)


def find_id_collisions(records: list[dict[str, Any]]) -> dict[str, int]:
    """Identificadores compartidos por varios PDFs (se pisan entre si y en el manifiesto)."""
    counts = Counter(record["_document_id"] for record in records)
    return {log_label(doc_id): count for doc_id, count in sorted(counts.items()) if count > 1}


def percentile(values: list[float], pct: float) -> float:
    """Percentil por rango mas cercano; 0.0 si no hay valores."""
    if not values:
        return 0.0
    ordered = sorted(values)
    rank = max(1, math.ceil(pct / 100.0 * len(ordered)))
    return float(ordered[rank - 1])


def load_manifest(path: Path) -> dict[str, dict[str, Any]]:
    """Lee el manifiesto. Las columnas esperadas vacias no se comprueban."""
    expectations: dict[str, dict[str, Any]] = {}
    with path.open(newline="", encoding="utf-8-sig") as handle:
        for row in csv.DictReader(handle):
            doc_id = (row.get("document_id") or "").strip()
            if not doc_id:
                continue
            status = (row.get("expected_status") or "").strip() or None
            raw_count = (row.get("expected_signatures") or "").strip()
            expectations[doc_id] = {
                "expected_status": status,
                "expected_signatures": int(raw_count) if raw_count else None,
            }
    return expectations


def load_baseline(path: Path) -> dict[str, dict[str, Any]]:
    """Indexa los resultados del `batch_summary.json` legado por nombre de archivo y por id."""
    data = json.loads(path.read_text(encoding="utf-8"))
    indexed: dict[str, dict[str, Any]] = {}
    for item in data.get("results", []):
        name = str(item.get("document", ""))
        if not name:
            continue
        entry = {"status": item.get("status"), "signatures": item.get("extracted_count")}
        indexed[name] = entry
        indexed[document_id_from_path(Path(name))] = entry
    return indexed


def check_expectations(
    records: list[dict[str, Any]], manifest: dict[str, dict[str, Any]]
) -> list[dict[str, Any]]:
    """Compara cada registro con el manifiesto; devuelve los fallos."""
    failures: list[dict[str, Any]] = []
    by_key = {}
    for record in records:
        by_key[record["_document_id"]] = record
        by_key[record["_file_stem"]] = record
    for doc_id, expected in manifest.items():
        record = by_key.get(doc_id)
        label = log_label(doc_id)
        if record is None:
            failures.append({"document_id": label, "problem": "no procesado"})
            continue
        want_status = expected["expected_status"]
        want_count = expected["expected_signatures"]
        if want_status is not None and record["status"] != want_status:
            failures.append(
                {
                    "document_id": label,
                    "problem": "estado",
                    "expected": want_status,
                    "actual": record["status"],
                }
            )
        if want_count is not None and record["signatures"] != want_count:
            failures.append(
                {
                    "document_id": label,
                    "problem": "firmas",
                    "expected": want_count,
                    "actual": record["signatures"],
                }
            )
    return failures


def compare_baseline(
    records: list[dict[str, Any]], baseline: dict[str, dict[str, Any]]
) -> list[dict[str, Any]]:
    """Diferencias de estado o numero de firmas frente a la linea base."""
    differences: list[dict[str, Any]] = []
    for record in records:
        base = baseline.get(record["_file_name"]) or baseline.get(record["_document_id"])
        if base is None:
            continue
        if base["status"] != record["status"] or base["signatures"] != record["signatures"]:
            differences.append(
                {
                    "document_id": record["document_id"],
                    "baseline_status": base["status"],
                    "status": record["status"],
                    "baseline_signatures": base["signatures"],
                    "signatures": record["signatures"],
                }
            )
    return differences


def build_report(
    records: list[dict[str, Any]],
    *,
    manifest: dict[str, dict[str, Any]] | None = None,
    baseline: dict[str, dict[str, Any]] | None = None,
) -> dict[str, Any]:
    """Arma el informe a partir de los registros ya procesados."""
    latencies = [float(record["processing_time_ms"]) for record in records]
    report: dict[str, Any] = {
        "total_documents": len(records),
        "status_distribution": dict(Counter(record["status"] for record in records)),
        "out_of_form_region_total": sum(record["out_of_form_region"] for record in records),
        "latency_ms": {
            "p50": percentile(latencies, 50),
            "p95": percentile(latencies, 95),
        },
        "results": [
            {key: value for key, value in record.items() if not key.startswith("_")}
            for record in records
        ],
    }
    collisions = find_id_collisions(records)
    if collisions:
        report["document_id_collisions"] = collisions
    if manifest is not None:
        failures = check_expectations(records, manifest)
        report["manifest"] = {
            "expected": len(manifest),
            "hits": len(manifest) - len({item["document_id"] for item in failures}),
            "failures": failures,
        }
    if baseline is not None:
        report["baseline_differences"] = compare_baseline(records, baseline)
    return report


def run_one(process_document: Any, pdf_path: Path, index: int) -> dict[str, Any]:
    document_id = document_id_from_path(pdf_path)
    started = time.perf_counter()
    try:
        result = process_document.process(
            pdf_path, document_id=document_id, correlation_id=f"bench-{index:06d}"
        )
    except Exception as exc:  # un PDF problematico no debe detener el lote
        return {
            "document_id": log_label(document_id),
            "status": "ERROR",
            "signatures": 0,
            "out_of_form_region": 0,
            "processing_time_ms": int((time.perf_counter() - started) * 1000),
            "error_type": type(exc).__name__,
            "_document_id": document_id,
            "_file_stem": pdf_path.stem,
            "_file_name": pdf_path.name,
        }
    return {
        "document_id": log_label(document_id),
        "status": str(result.status),
        "signatures": len(result.extracted_signatures),
        "out_of_form_region": sum(
            1
            for item in result.rejected_extractions
            if str(item.rejection_reason) == OUT_OF_FORM_REGION
        ),
        "processing_time_ms": int(result.processing_time_ms),
        "_document_id": document_id,
        "_file_stem": pdf_path.stem,
        "_file_name": pdf_path.name,
    }


def main(argv: list[str] | None = None) -> int:
    args = parse_args(argv)

    input_dir = args.input_dir
    if not input_dir.is_dir():
        print(f"No existe la carpeta de entrada: {input_dir}", file=sys.stderr)
        return 2
    pdf_files = sorted(input_dir.glob("*.pdf"))
    if args.limit and args.limit > 0:
        pdf_files = pdf_files[: args.limit]
    manifest = load_manifest(args.manifest) if args.manifest else None
    baseline = load_baseline(args.baseline) if args.baseline else None

    # Se importa aqui para que `--help` y las pruebas funcionen sin el contenedor completo.
    from app.interfaces.container import build_container
    from app.settings import get_settings

    container = build_container(get_settings())
    process_document = container.process_document

    # Carga los modelos antes de medir: la primera latencia no debe incluir la carga.
    print(f"Modelos: {container.warm_up()}")

    records: list[dict[str, Any]] = []
    for index, pdf_path in enumerate(pdf_files, 1):
        record = run_one(process_document, pdf_path, index)
        records.append(record)
        print(
            f"[{index:>3}/{len(pdf_files):>3}] {record['document_id']} -> {record['status']} "
            f"| firmas: {record['signatures']} ({record['processing_time_ms']} ms)"
        )

    report = build_report(records, manifest=manifest, baseline=baseline)
    args.output.parent.mkdir(parents=True, exist_ok=True)
    args.output.write_text(json.dumps(report, indent=2, ensure_ascii=False), encoding="utf-8")

    if "document_id_collisions" in report:
        print(
            "AVISO: varios PDFs comparten identificador y se pisan entre si "
            f"(manifiesto y artefactos): {report['document_id_collisions']}",
            file=sys.stderr,
        )
    print(f"Estados: {report['status_distribution']}")
    print(f"out_of_form_region total: {report['out_of_form_region_total']}")
    print(f"Latencia P50/P95: {report['latency_ms']['p50']} / {report['latency_ms']['p95']} ms")
    if "manifest" in report:
        print(f"Manifiesto: {report['manifest']['hits']}/{report['manifest']['expected']} aciertos")
    if "baseline_differences" in report:
        print(f"Diferencias contra la linea base: {len(report['baseline_differences'])}")
    print(f"Informe: {args.output}")

    if manifest is not None and report["manifest"]["failures"]:
        return 1
    return 0


if __name__ == "__main__":
    sys.exit(main())
