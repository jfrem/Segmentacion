import hashlib
import re

import pytest

from app.application.identifiers import (
    configure_id_hash_secret,
    document_id_from_filename,
    new_correlation_id,
    new_run_id,
)


@pytest.mark.parametrize(
    "filename,expected",
    [
        ("D14261007021_DISPENSA.pdf", "D14261007021"),
        ("AA12345678901234_file.pdf", "AA12345678901234"),
        (r"C:\uploads\D14261007021.pdf", "D14261007021"),
    ],
)
def test_filename_identifier(filename, expected):
    assert document_id_from_filename(filename) == expected


@pytest.mark.parametrize(
    "filename",
    ["../../some file.pdf", "name..number.pdf", "D1426100702112345_file.pdf", "NOMBRE_CEDULA.pdf"],
)
def test_non_dispensation_names_never_leak_into_the_identifier(filename):
    # D-26: the sanitized name could carry the patient's name; only a stable hash is kept.
    result = document_id_from_filename(filename)
    assert re.fullmatch(r"doc-[a-f0-9]{10}", result)
    assert document_id_from_filename(filename) == result


def test_hash_is_keyed_so_names_cannot_be_confirmed_by_dictionary():
    plain = "doc-" + hashlib.sha256(b"JUAN PEREZ").hexdigest()[:10]
    try:
        configure_id_hash_secret("secret-one")
        first = document_id_from_filename("JUAN PEREZ.pdf")
        configure_id_hash_secret("secret-two")
        second = document_id_from_filename("JUAN PEREZ.pdf")
        configure_id_hash_secret("secret-one")
        assert document_id_from_filename("JUAN PEREZ.pdf") == first
    finally:
        configure_id_hash_secret(None)
    assert first != plain
    assert second != plain
    assert first != second


def test_default_key_is_random_per_configuration():
    try:
        configure_id_hash_secret(None)
        first = document_id_from_filename("x.pdf")
        configure_id_hash_secret(None)
        assert document_id_from_filename("x.pdf") != first
    finally:
        configure_id_hash_secret(None)


def test_different_names_get_different_hashes():
    assert document_id_from_filename("a.pdf") != document_id_from_filename("b.pdf")


@pytest.mark.parametrize("filename", ["...pdf", "中文.pdf", "CON.pdf", "NUL.pdf", "LPT1.pdf"])
def test_unusable_names_get_stable_hash(filename):
    first = document_id_from_filename(filename)
    assert re.fullmatch(r"doc-[a-f0-9]{10}", first)
    assert document_id_from_filename(filename) == first


def test_identifier_lengths_and_randomness():
    assert len(document_id_from_filename("a" * 300 + ".pdf")) == len("doc-") + 10
    assert re.fullmatch(r"[a-f0-9]{8}", new_run_id())
    assert re.fullmatch(r"req-[a-f0-9]{8}", new_correlation_id())
    assert len({new_run_id() for _ in range(100)}) == 100


def test_explicit_key_does_not_mutate_process_global_secret():
    baseline = document_id_from_filename("PACIENTE.pdf")
    scoped_a = document_id_from_filename("PACIENTE.pdf", key=b"key-alpha")
    scoped_b = document_id_from_filename("PACIENTE.pdf", key=b"key-beta")
    assert scoped_a != scoped_b
    assert scoped_a != baseline
    assert document_id_from_filename("PACIENTE.pdf") == baseline
