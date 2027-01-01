#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""Cross-platform SHA-256 manifest verifier (standard library only)."""
import hashlib
import json
import sys
from pathlib import Path


def main():
    root = Path(__file__).resolve().parent.parent
    data = json.loads((root / "MANIFEST_SHA256.json").read_text(encoding="utf-8"))
    files = data["files"]
    bad = []
    for rel, expected in sorted(files.items()):
        p = root / rel
        if not p.is_file():
            bad.append((rel, "MISSING"))
            continue
        h = hashlib.sha256()
        with open(p, "rb") as f:
            for b in iter(lambda: f.read(4 * 1024 * 1024), b""):
                h.update(b)
        if h.hexdigest() != expected:
            bad.append((rel, "SHA256_MISMATCH"))
    print(f"Checked {len(files)} files; mismatches/missing = {len(bad)}")
    for rel, why in bad[:20]:
        print("  ", why, rel)
    if bad:
        return 1
    print("MANIFEST_OK")
    return 0


if __name__ == "__main__":
    sys.exit(main())
