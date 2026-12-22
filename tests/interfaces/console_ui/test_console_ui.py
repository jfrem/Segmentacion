"""Console behaviour driven through a fake DOM in Node (skipped when Node is not installed)."""

import json
import os
import shutil
import subprocess
from pathlib import Path

import pytest

HARNESS = Path(__file__).with_name("harness.cjs")
SKIPPED_LOOKUP = "No se consultaron las facturas: el registro no tiene DisId."

# Locally a missing Node skips these tests; CI sets REQUIRE_NODE=1 so that they cannot
# disappear silently (a green run without them would hide console regressions).
_NODE_MISSING = shutil.which("node") is None
# Parsed, not tested for truthiness: REQUIRE_NODE=0 or "false" must mean "not required".
_NODE_REQUIRED = os.environ.get("REQUIRE_NODE", "").strip().lower() in {"1", "true", "yes"}
pytestmark = pytest.mark.skipif(
    _NODE_MISSING and not _NODE_REQUIRED, reason="Node.js not installed"
)


def test_node_is_available_when_required():
    if _NODE_REQUIRED:
        assert not _NODE_MISSING, "REQUIRE_NODE is set but Node.js is not installed"


def run_console(tmp_path, groups):
    scenario = {
        "disDetNro": "D92261000140",
        "responses": {
            "/api/v1/erp/dispensaciones/D92261000140/completa": {
                "DisDetNro": "D92261000140",
                "total": len(groups),
                "data": groups,
            }
        },
    }
    path = tmp_path / "scenario.json"
    path.write_text(json.dumps(scenario), encoding="utf-8")
    done = subprocess.run(
        ["node", str(HARNESS), str(path)], capture_output=True, text=True, timeout=30, check=False
    )
    assert done.returncode == 0, done.stderr
    return json.loads(done.stdout)


def group(**extra):
    base = {
        "DisId": "DIS1",
        "DisDetId": 1,
        "adjuntos": [{"AdjDisNom": "DISPENSA", "AdjDisDoc": None, "AdjDisDocUrl": None}],
        "facturas": [],
    }
    return base | extra


def test_skipped_invoice_lookup_is_not_presented_as_no_invoices(tmp_path):
    ui = run_console(tmp_path, [group(DisId=None, FacturasError=SKIPPED_LOOKUP)])
    assert ui["soapBadge"] == "Consulta omitida"
    assert SKIPPED_LOOKUP in ui["soapViewer"]
    assert "No existen facturas" not in ui["soapViewer"]
    assert SKIPPED_LOOKUP in ui["table"]  # also shown in the table row
    # A warning, not a success banner.
    assert ui["status"] == "Consulta completada con advertencias en uno de los documentos."


def test_group_without_invoices_still_says_so(tmp_path):
    ui = run_console(tmp_path, [group()])
    assert ui["soapBadge"] == "Sin factura"
    assert "No existen facturas asociadas al registro." in ui["soapViewer"]
    assert "Sin factura" in ui["table"]
