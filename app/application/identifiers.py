"""Business identifiers and independent request/run identifiers."""

import hashlib
import hmac
import os
import re
from pathlib import PurePosixPath
from uuid import uuid4

_DISPENSATION_PREFIX = re.compile(r"^([A-Z]{1,2}\d{8,14})(?=$|[^A-Za-z0-9])")
# Keyed so a patient name cannot be confirmed by hashing guesses (a plain hash is a dictionary
# oracle). Random per process unless the composition root sets a stable secret.
_hash_key = os.urandom(32)


def configure_id_hash_secret(secret: str | None) -> None:
    """Sets a stable key (ids survive restarts and are equal across workers); None keeps random."""
    global _hash_key
    _hash_key = secret.encode("utf-8") if secret else os.urandom(32)


def document_id_from_filename(filename: str, *, key: bytes | None = None) -> str:
    name = PurePosixPath(filename.replace("\\", "/")).name
    stem = name[:-4] if name.lower().endswith(".pdf") else PurePosixPath(name).stem
    match = _DISPENSATION_PREFIX.match(stem)
    if match:
        return match[1]
    # D-26: any other name may carry patient data, so it never becomes an identifier.
    secret_key = key if key is not None else _hash_key
    digest = hmac.new(secret_key, stem.encode("utf-8"), hashlib.sha256).hexdigest()
    return "doc-" + digest[:10]


def new_run_id() -> str:
    return uuid4().hex[:8]


def new_correlation_id() -> str:
    return "req-" + uuid4().hex[:8]
