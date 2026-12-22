import base64
from unittest.mock import Mock

import pytest

from app.application.erp_use_cases import QueryDispensacionUseCase, RegisterSignatureInErpUseCase
from app.domain.errors import IntegrationError, InvalidInputError, RecordNotFoundError


@pytest.mark.parametrize(
    "signature", ["", " ", "data:image/png;base64,", "not-valid-base64!!!", "ñ"]
)
def test_registration_rejects_empty_and_invalid_base64(signature):
    repository = Mock()
    with pytest.raises(InvalidInputError):
        RegisterSignatureInErpUseCase(repository).execute("DIS1", 1, "DIS1-1", signature)
    repository.update_firma.assert_not_called()


PNG = b"\x89PNG\r\n\x1a\n" + b"payload"
PNG_B64 = base64.b64encode(PNG).decode()


def test_registration_trims_prefix_and_fields():
    repository = Mock()
    repository.update_firma.return_value = 1
    result = RegisterSignatureInErpUseCase(repository).execute(
        " DIS1 ", 2, " DIS1-2-1 ", f" data:image/png;base64,{PNG_B64} "
    )
    repository.update_firma.assert_called_once_with("DIS1", 2, "DIS1-2-1", PNG_B64, PNG, "UserIA")
    assert result == {"updated": 1, "DisId": "DIS1", "DisDetId": 2, "DisDetFacFacSec": "DIS1-2-1"}


@pytest.mark.parametrize("rows", [0, -1])
def test_zero_or_unknown_rowcount_raises_not_found(rows):
    # pyodbc returns -1 when NOCOUNT/triggers hide the count: never report that as success.
    repository = Mock()
    repository.update_firma.return_value = rows
    with pytest.raises(RecordNotFoundError):
        RegisterSignatureInErpUseCase(repository).execute("DIS1", 1, "DIS1-1", PNG_B64)


def test_registration_rejects_non_image_payload():
    repository = Mock()
    junk = base64.b64encode(b"hello").decode()
    with pytest.raises(InvalidInputError):
        RegisterSignatureInErpUseCase(repository).execute("DIS1", 1, "DIS1-1", junk)
    repository.update_firma.assert_not_called()


def test_registration_rejects_oversized_image():
    repository = Mock()
    big = base64.b64encode(b"\x89PNG\r\n\x1a\n" + b"0" * (2 * 1024 * 1024)).decode()
    with pytest.raises(InvalidInputError):
        RegisterSignatureInErpUseCase(repository).execute("DIS1", 1, "DIS1-1", big)
    repository.update_firma.assert_not_called()


@pytest.mark.parametrize("user", ["x'; DROP TABLE t;--", "a" * 51, "bad\nuser"])
def test_registration_rejects_unsafe_audit_user(user):
    repository = Mock()
    with pytest.raises(InvalidInputError):
        RegisterSignatureInErpUseCase(repository).execute("DIS1", 1, "DIS1-1", PNG_B64, user)
    repository.update_firma.assert_not_called()


def test_completa_queries_numeric_and_padded_keys_as_text():
    repository, soap = Mock(), Mock()
    repository.get_adjuntos.return_value = [
        {"DisId": 123, "DisDetId": 1},
        {"DisId": " DIS2 ", "DisDetId": 2},
    ]
    repository.get_facturas.return_value = []
    result = QueryDispensacionUseCase(repository, soap).completa("DISP1")
    assert len(result) == 2
    assert [c.args for c in repository.get_facturas.call_args_list] == [("123", 1), ("DIS2", 2)]


@pytest.mark.parametrize(
    "dis_id,dis_det_id,missing",
    [(None, 1, "DisId"), ("", 1, "DisId"), ("   ", 1, "DisId"), ("DIS1", None, "DisDetId")],
)
def test_completa_skips_invoice_lookup_for_missing_key_but_keeps_attachments(
    dis_id, dis_det_id, missing, caplog
):
    repository, soap = Mock(), Mock()
    repository.get_adjuntos.return_value = [
        {"DisId": dis_id, "DisDetId": dis_det_id, "AdjDisNom": "X"}
    ]
    with caplog.at_level("WARNING"):
        result = QueryDispensacionUseCase(repository, soap).completa(" D92261000140 ")
    repository.get_facturas.assert_not_called()  # never queries 'None' or NULL
    assert len(result) == 1
    assert result[0]["adjuntos"] == [{"AdjDisNom": "X"}]
    assert result[0]["facturas"] == []
    # The group says the lookup was skipped, so [] is not read as "no invoices".
    assert missing in result[0]["FacturasError"]
    (record,) = [r for r in caplog.records if r.message == "invoice_lookup_skipped_missing_key"]
    # Traceable to the dispensation and to the missing column, without a "service" tag.
    assert record.missing_key == missing
    assert record.document_id == "D92261000140"
    assert not hasattr(record, "service")


def test_completa_blank_dis_id_variants_share_one_group_reported_as_none():
    repository, soap = Mock(), Mock()
    rows = [
        {"DisId": "  ", "DisDetId": 1, "AdjDisNom": "A"},
        {"DisId": None, "DisDetId": 1, "AdjDisNom": "B"},
        {"DisId": "", "DisDetId": 1, "AdjDisNom": "C"},
    ]
    for order in (rows, rows[::-1]):
        repository.get_adjuntos.return_value = order
        result = QueryDispensacionUseCase(repository, soap).completa("DISP1")
        assert len(result) == 1
        assert result[0]["DisId"] is None  # deterministic, whatever the row order


def test_completa_logs_one_warning_per_missing_key_with_group_count(caplog):
    repository, soap = Mock(), Mock()
    repository.get_adjuntos.return_value = [
        {"DisId": None, "DisDetId": n, "AdjDisNom": "X"} for n in range(1, 41)
    ] + [
        {"DisId": "DIS1", "DisDetId": None, "AdjDisNom": "Y"},
        {"DisId": "DIS2", "DisDetId": None, "AdjDisNom": "Z"},
    ]
    with caplog.at_level("WARNING"):
        result = QueryDispensacionUseCase(repository, soap).completa("DISP1")
    assert len(result) == 42
    assert all("FacturasError" in group for group in result)
    records = [r for r in caplog.records if r.message == "invoice_lookup_skipped_missing_key"]
    # 42 affected groups, but two records: one value per field so alerts can match it.
    assert {(r.missing_key, r.groups_skipped) for r in records} == {("DisId", 40), ("DisDetId", 2)}


def test_completa_reports_every_missing_key_of_a_group(caplog):
    repository, soap = Mock(), Mock()
    repository.get_adjuntos.return_value = [{"DisId": None, "DisDetId": None, "AdjDisNom": "X"}]
    with caplog.at_level("WARNING"):
        result = QueryDispensacionUseCase(repository, soap).completa("DISP1")
    repository.get_facturas.assert_not_called()
    assert result[0]["FacturasError"] == (
        "No se consultaron las facturas: el registro no tiene DisId ni DisDetId."
    )
    records = [r for r in caplog.records if r.message == "invoice_lookup_skipped_missing_key"]
    assert {(r.missing_key, r.groups_skipped) for r in records} == {("DisId", 1), ("DisDetId", 1)}


def test_completa_does_not_flag_groups_with_complete_keys():
    repository, soap = Mock(), Mock()
    repository.get_adjuntos.return_value = [{"DisId": "DIS1", "DisDetId": 1}]
    repository.get_facturas.return_value = []
    assert "FacturasError" not in QueryDispensacionUseCase(repository, soap).completa("D1")[0]


def test_completa_merges_char_padded_dis_id_into_one_group():
    # CHAR columns pad with spaces: 'DIS2' and 'DIS2 ' are the same dispensation.
    repository, soap = Mock(), Mock()
    repository.get_adjuntos.return_value = [
        {"DisId": "DIS2", "DisDetId": 1, "AdjDisNom": "A"},
        {"DisId": "DIS2 ", "DisDetId": 1, "AdjDisNom": "B"},
    ]
    repository.get_facturas.return_value = [{"FacNro": "F1"}]
    soap.fetch_document_url.return_value = "https://x/f1"
    result = QueryDispensacionUseCase(repository, soap).completa("DISP1")
    assert len(result) == 1
    assert result[0]["DisId"] == "DIS2"
    assert [a["AdjDisNom"] for a in result[0]["adjuntos"]] == ["A", "B"]
    repository.get_facturas.assert_called_once_with("DIS2", 1)
    assert len(result[0]["facturas"]) == 1


def test_registration_rejects_huge_base64_before_decoding(monkeypatch):
    repository = Mock()
    decode = Mock(side_effect=AssertionError("must not decode an oversized payload"))
    monkeypatch.setattr("app.application.erp_use_cases.base64.b64decode", decode)
    huge = "A" * (4 * 1024 * 1024)
    with pytest.raises(InvalidInputError):
        RegisterSignatureInErpUseCase(repository).execute("DIS1", 1, "DIS1-1", huge)
    decode.assert_not_called()
    repository.update_firma.assert_not_called()


@pytest.mark.parametrize("separator", ["\n", "\r\n", " "])
def test_registration_rejects_base64_with_embedded_whitespace(separator):
    # Strict decoding means the stored text always equals the validated bytes.
    repository = Mock()
    spaced = PNG_B64[:8] + separator + PNG_B64[8:]
    with pytest.raises(InvalidInputError):
        RegisterSignatureInErpUseCase(repository).execute("DIS1", 1, "DIS1-1", spaced)
    repository.update_firma.assert_not_called()


def test_soap_call_receives_only_the_remaining_budget():
    now = [0.0]
    budgets = []

    def fetch(number, timeout=None):
        budgets.append(timeout)
        now[0] += 10.0
        return f"https://x/{number}"

    repository, soap = _grouped_repository(["A", "B"]), Mock()
    soap.fetch_document_url.side_effect = fetch
    QueryDispensacionUseCase(
        repository, soap, soap_deadline_seconds=30.0, clock=lambda: now[0]
    ).completa("DISP1")
    assert budgets == [30.0, 20.0]


def test_completa_caches_each_invoice_across_groups_and_isolates_soap_errors():
    repository, soap = Mock(), Mock()
    repository.get_adjuntos.return_value = [
        {"DisId": "DIS1", "DisDetId": 2, "AdjDisNom": "DISPENSA"},
        {"DisId": "DIS1", "DisDetId": 2, "AdjDisNom": "SECOND"},
        {"DisId": "DIS2", "DisDetId": 3, "AdjDisNom": "DISPENSA"},
    ]
    repository.get_facturas.return_value = [
        {"DisId": "DIS1", "DisDetId": 2, "FacNro": " SAME "},
        {"DisId": "DIS1", "DisDetId": 2, "FacNro": "FAIL"},
        {"FacNro": ""},
    ]
    soap.fetch_document_url.side_effect = [
        "https://example.test/doc.pdf",
        IntegrationError("SOAP timeout", service="soap"),
    ]
    result = QueryDispensacionUseCase(repository, soap).completa(" DISP1 ")
    assert len(result) == 2
    assert len(result[0]["adjuntos"]) == 2
    assert soap.fetch_document_url.call_count == 2
    assert repository.get_facturas.call_count == 2
    for group in result:
        assert group["facturas"][0]["DocumentoUrl"] == "https://example.test/doc.pdf"
        assert group["facturas"][1]["DocumentoError"] == "SOAP timeout"
        assert group["facturas"][1]["DocumentoUrl"] is None
        assert group["facturas"][2]["DocumentoUrl"] is None
        assert "DisId" not in group["facturas"][0]
        assert "DisDetId" not in group["adjuntos"][0]


def test_empty_completa_does_not_query_invoices_or_soap():
    repository, soap = Mock(), Mock()
    repository.get_adjuntos.return_value = []
    assert QueryDispensacionUseCase(repository, soap).completa("NOEXISTE") == []
    repository.get_facturas.assert_not_called()
    soap.fetch_document_url.assert_not_called()


def _grouped_repository(invoices):
    repository = Mock()
    repository.get_adjuntos.return_value = [{"DisId": "DIS1", "DisDetId": 1, "AdjDisNom": "X"}]
    repository.get_facturas.return_value = [{"FacNro": number} for number in invoices]
    return repository


def test_completa_reads_all_sql_and_releases_before_soap():
    events = []
    repository, soap = Mock(), Mock()
    repository.get_adjuntos.return_value = [
        {"DisId": "DIS1", "DisDetId": 1},
        {"DisId": "DIS2", "DisDetId": 2},
    ]
    repository.get_facturas.side_effect = lambda *a: events.append("sql") or [
        {"FacNro": f"F{a[0]}"}
    ]
    soap.fetch_document_url.side_effect = lambda n, timeout=None: (
        events.append(f"soap-{n}") or "https://x/y"
    )
    use_case = QueryDispensacionUseCase(
        repository, soap, release_repository=lambda: events.append("release")
    )
    use_case.completa("DISP1")
    assert events == ["sql", "sql", "release", "soap-FDIS1", "soap-FDIS2"]


def test_completa_stops_soap_after_first_timeout():
    class ReadTimeout(Exception):
        pass

    timeout = IntegrationError("SOAP timeout", service="soap")
    timeout.__cause__ = ReadTimeout()
    repository, soap = _grouped_repository(["A", "B", "C"]), Mock()
    soap.fetch_document_url.side_effect = timeout
    result = QueryDispensacionUseCase(repository, soap).completa("DISP1")
    assert soap.fetch_document_url.call_count == 1
    facturas = result[0]["facturas"]
    assert facturas[0]["DocumentoError"] == "SOAP timeout"
    assert all(f["DocumentoUrl"] is None and f["DocumentoError"] for f in facturas)


def test_completa_keeps_querying_after_non_timeout_failure():
    repository, soap = _grouped_repository(["A", "B"]), Mock()
    soap.fetch_document_url.side_effect = [
        IntegrationError("Fault", service="soap"),
        "https://x/b",
    ]
    result = QueryDispensacionUseCase(repository, soap).completa("DISP1")
    assert soap.fetch_document_url.call_count == 2
    assert result[0]["facturas"][1]["DocumentoUrl"] == "https://x/b"


def test_completa_total_soap_deadline_skips_remaining_invoices():
    now = [0.0]

    def fetch(number, timeout=None):
        now[0] += 10.0
        return f"https://x/{number}"

    repository, soap = _grouped_repository(["A", "B", "C"]), Mock()
    soap.fetch_document_url.side_effect = fetch
    use_case = QueryDispensacionUseCase(
        repository, soap, soap_deadline_seconds=15.0, clock=lambda: now[0]
    )
    facturas = use_case.completa("DISP1")[0]["facturas"]
    assert soap.fetch_document_url.call_count == 2
    assert facturas[1]["DocumentoUrl"] == "https://x/B"
    assert facturas[2]["DocumentoUrl"] is None
    assert facturas[2]["DocumentoError"]
