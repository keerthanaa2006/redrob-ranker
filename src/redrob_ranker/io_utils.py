"""
Streaming I/O for the candidate pool.
Supports:
1. JSON Array (.json)
2. JSON Lines (.jsonl)
3. Gzipped JSON Lines (.jsonl.gz)
"""

from __future__ import annotations

import gzip
import json
from typing import Iterator


def open_maybe_gzip(path: str):
    """Open a normal or gzipped file."""
    if path.endswith(".gz"):
        return gzip.open(path, "rt", encoding="utf-8")
    return open(path, "r", encoding="utf-8")


def iter_candidates(path: str) -> Iterator[dict]:
    """
    Yield candidate dictionaries from either:
      - JSON array
      - JSON Lines (JSONL)

    Automatically detects the file format.
    """

    with open_maybe_gzip(path) as f:

        # Skip leading whitespace
        while True:
            ch = f.read(1)
            if not ch:
                return
            if not ch.isspace():
                break

        # Go back to beginning
        f.seek(0)

        # JSON Array
        if ch == "[":
            candidates = json.load(f)

            if not isinstance(candidates, list):
                raise ValueError("Expected a JSON array.")

            for candidate in candidates:
                yield candidate

        # JSONL
        else:
            for line in f:
                line = line.strip()

                if not line:
                    continue

                yield json.loads(line)