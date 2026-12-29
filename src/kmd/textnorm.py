"""Document normalisation and hashing (protocol D4).

D4 assigns a document to a pool by "the SHA-256 of its normalised text, mod 1000". The
protocol does not define the normalisation. This module fixes one, versioned as
NORMALIZATION_VERSION, and records it in every manifest:

1. Unicode NFC.
2. Line endings: CRLF and lone CR become LF.
3. Leading and trailing whitespace removed (str.strip, Unicode-aware).

The normalised text is both hashed and tokenised, so a manifest hash always describes the
exact text whose tokens are stored. Documents that are empty after normalisation are skipped
and counted. This is an implementation choice, not a protocol decision; changing it changes
the version string and therefore every data-build ID.
"""
from __future__ import annotations

import hashlib
import unicodedata

NORMALIZATION_VERSION = "nfc+lf+strip/v1"


def normalize(text: str) -> str:
    text = unicodedata.normalize("NFC", text)
    text = text.replace("\r\n", "\n").replace("\r", "\n")
    return text.strip()


def doc_hash(normalized: str) -> str:
    """Hex SHA-256 of the UTF-8 encoding. Raises UnicodeEncodeError on lone surrogates."""
    return hashlib.sha256(normalized.encode("utf-8", errors="strict")).hexdigest()


def bucket_of(hex_digest: str, modulus: int = 1000) -> int:
    """D4: the SHA-256 value, read as a big-endian integer, mod 1000."""
    return int(hex_digest, 16) % modulus
