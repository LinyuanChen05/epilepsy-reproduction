#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""Merge the two GitHub Release split parts into epilepsy_results_and_probs.tar.gz and verify SHA-256.

Usage:
  python tools/merge_and_verify_schemeA_probs.py --parts-dir <下载的两个part所在目录> --out <输出tar.gz路径>
  加 --extract-to <目录> 可在校验通过后安全解压全部内容（约 2.2 GB）。
  加 --self-test 在临时目录测试合并/校验/拒绝坏分卷逻辑（不接触真实大文件）。
"""
import argparse
import hashlib
import sys
import tarfile
import tempfile
from pathlib import Path

EXPECTED_PART_NAMES = ("epilepsy_results1.part-aa", "epilepsy_results2.part-ab")
EXPECTED_TAR_NAME = "epilepsy_results_and_probs.tar.gz"
EXPECTED_TAR_SIZE = 2225858891
EXPECTED_TAR_SHA = "8b6a52ad9e215ea1d40892a133df8718555eca924becd4268f69a5ed1702d575"


def merge_parts(p1, p2, out):
    h = hashlib.sha256()
    n = 0
    tmp = out.with_suffix(out.suffix + ".partial")
    with open(tmp, "wb") as w:
        for src in (p1, p2):
            with open(src, "rb") as r:
                for b in iter(lambda: r.read(8 * 1024 * 1024), b""):
                    w.write(b)
                    h.update(b)
                    n += len(b)
    tmp.replace(out)
    return n, h.hexdigest()


def extract_safe(tar_path, dest_dir):
    dest_dir = dest_dir.resolve()
    dest_dir.mkdir(parents=True, exist_ok=True)
    with tarfile.open(tar_path, mode="r:gz") as tf:
        for m in tf:
            pp = Path(m.name)
            if pp.is_absolute() or ".." in pp.parts or m.issym() or m.islnk():
                raise ValueError(f"unsafe tar member: {m.name}")
        tf.extractall(dest_dir)


def self_test():
    with tempfile.TemporaryDirectory(prefix="merge_selftest_") as td:
        d = Path(td)
        raw = b"hello-schemeA-probs\n" * 5000
        h = hashlib.sha256(raw).hexdigest()
        a = d / EXPECTED_PART_NAMES[0]
        b = d / EXPECTED_PART_NAMES[1]
        a.write_bytes(raw[:10000])
        b.write_bytes(raw[10000:])
        out = d / "merged.bin"
        n, got_h = merge_parts(a, b, out)
        assert n == len(raw) and got_h == h and out.read_bytes() == raw
        # corrupt part must give different hash
        b.write_bytes(b"X" + b.read_bytes()[1:])
        _, bad_h = merge_parts(a, b, out)
        assert bad_h != h
    print("SELFTEST OK")
    return 0


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--parts-dir", type=Path, help="包含两个 part 文件的目录")
    ap.add_argument("--out", type=Path, help="合并输出 tar.gz 路径（默认同 parts-dir）")
    ap.add_argument("--extract-to", type=Path, default=None, help="可选：校验通过后解压到该目录")
    ap.add_argument("--self-test", action="store_true")
    args = ap.parse_args()
    if args.self_test:
        return self_test()
    if not args.parts_dir:
        ap.error("需要 --parts-dir 或 --self-test")
    p1 = args.parts_dir / EXPECTED_PART_NAMES[0]
    p2 = args.parts_dir / EXPECTED_PART_NAMES[1]
    out = args.out or (args.parts_dir / EXPECTED_TAR_NAME)
    if out.exists():
        print(f"ERROR: 输出文件已存在，为避免覆盖请先改名或删除自建副本: {out}", file=sys.stderr)
        return 2
    n, got = merge_parts(p1, p2, out)
    print(f"Merged bytes={n}, sha256={got}")
    if n != EXPECTED_TAR_SIZE or got != EXPECTED_TAR_SHA:
        print("ERROR: SHA-256 或字节数不匹配，下载的分卷不完整，请重新下载附件", file=sys.stderr)
        return 1
    print("SHA256_OK")
    if args.extract_to:
        extract_safe(out, args.extract_to)
        print(f"EXTRACT_OK -> {args.extract_to}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
