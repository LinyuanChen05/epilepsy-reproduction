#!/usr/bin/env python3
# -*- coding: utf-8 -*-
import hashlib
import json
import zipfile
from pathlib import Path

FIX = Path(r"C:\Users\天选5pro\Desktop\人工智能系统实践报告\fixes_20261229")
ZIP_P = FIX / "server_returns" / "p1_v5_download_20270101" / "offline_gap_mmcd_pair_20270101_p1_v5_review.zip"
OUT_EXTRACT = FIX / "server_returns" / "p1_v5_extracted_20270101"
V5_LOCAL = FIX / "offline_gap_mmcd_pair_20270101_v5.py"

assert ZIP_P.is_file(), f"missing {ZIP_P}"
assert not OUT_EXTRACT.exists(), f"extract dir already exists (refusing overwrite): {OUT_EXTRACT}"

zbytes = ZIP_P.read_bytes()
zsha = hashlib.sha256(zbytes).hexdigest()
v5sha = hashlib.sha256(V5_LOCAL.read_bytes()).hexdigest()
print(f"ZIP_BYTES={len(zbytes)}")
print(f"ZIP_SHA256_LOCAL={zsha}")

with zipfile.ZipFile(ZIP_P, "r") as zf:
    bad = zf.testzip()
    print(f"ZIP_CRC_TEST={'OK' if bad is None else 'BAD:' + str(bad)}")
    names = sorted(zf.namelist())
    print(f"ZIP_FILES_COUNT={len(names)}: {names}")
    manifest = json.loads(zf.read("sha256_manifest.json").decode("utf-8"))
    man_ok = 0
    man_bad = []
    for fn, h in manifest.items():
        b = zf.read(fn)
        got = hashlib.sha256(b).hexdigest()
        if got == h:
            man_ok += 1
        else:
            man_bad.append(fn)
    print(f"MANIFEST_OK={man_ok}/{len(manifest)} BAD={man_bad}")
    assert bad is None and man_ok == len(manifest) and not man_bad
    OUT_EXTRACT.mkdir(parents=True, exist_ok=False)
    zf.extractall(OUT_EXTRACT)

summary = json.loads((OUT_EXTRACT / "offline_gap_mmcd_pair_summary.json").read_text(encoding="utf-8"))
print(f"SUMMARY_SCRIPT_SHA={summary['script_sha256']} MATCHES_LOCAL_V5={summary['script_sha256'] == v5sha}")
assert summary["script_sha256"] == v5sha
print(f"PARAMS={json.dumps(summary['params'], ensure_ascii=False)}")
print(f"N_REP={summary['n_rep']} SEED={summary['seed']}")

ca = summary["part1_clock_alignment"]
print("\n=== CLOCK ALIGNMENT SUMMARY ===")
print(f"n_skipped_clock_folds={ca['n_skipped_clock_folds']}, n_patients={len(ca['per_patient'])}")
tot_al = sum(int(r["n_a_folds_aligned"]) for r in ca["per_patient"])
tot_exact = sum(int(r["n_exact_interval_pairs_in_patient"]) for r in ca["per_patient"])
tot_reord = sum(int(r["n_epoch_reordered_windows"]) for r in ca["per_patient"])
print(f"total_aligned={tot_al}, total_exact_pairs={tot_exact}, total_reordered_windows={tot_reord}")
for r in ca["per_patient"]:
    if int(r["n_epoch_reordered_windows"]) > 0 or int(r["n_a_folds_skipped_host_not_in_clean"]) > 0:
        print("  reordered/skip row:", json.dumps(r, ensure_ascii=False))

p1 = summary["part1"]
print("\n=== PART 1 SUMMARY ===")
for k in ("n_matched_pairs", "n_pairs_exact_interval_before_domain_filter", "n_skipped_sparse_common_domain_pairs",
          "n_common_patients", "n_total_A_folds", "n_total_B_folds", "n_unmatched_A_folds", "n_unmatched_B_folds",
          "max_fh_diff_across_cells_per_pair_h"):
    print(f"  {k} = {p1.get(k)}")
print(f"  unmatched_A_keys = {p1['unmatched_A_keys']}")
print(f"  unmatched_B_keys = {p1['unmatched_B_keys']}")

print("\n=== PART 1 2x2 CELLS ===")
for c in p1["cells"]:
    print(json.dumps(c, ensure_ascii=False))

p1b = summary["part1b"]
print("\n=== PART 1B SUMMARY ===")
print(json.dumps(p1b["summary"], ensure_ascii=False))

print("\n=== SUMMARY.md PART 1 SECTIONS ===")
md = (OUT_EXTRACT / "SUMMARY.md").read_text(encoding="utf-8")
idx_p2 = md.find("## Part 2")
print(md[:idx_p2 if idx_p2 > 0 else len(md)])

print("\n=== CSV ROW COUNTS & PREVIEWS ===")
import csv
for cp in sorted(OUT_EXTRACT.glob("*.csv")):
    with cp.open("r", encoding="utf-8-sig", newline="") as f:
        rows = list(csv.DictReader(f))
    print(f"{cp.name}: n_rows={len(rows)}; first2={json.dumps(rows[:2], ensure_ascii=False)}")

# Cross-check per-pair per-cell aggregation matches summary cells
with (OUT_EXTRACT / "part1_common_per_pair_per_cell.csv").open("r", encoding="utf-8-sig", newline="") as f:
    p_rows = list(csv.DictReader(f))
by_cell = {}
for r in p_rows:
    by_cell.setdefault(r["cell"], []).append(r)
for cname, rws in sorted(by_cell.items()):
    hits = sum(int(r["hit"]) for r in rws)
    fa = sum(int(r["fa"]) for r in rws)
    fh = sum(float(r["fh"]) for r in rws)
    print(f"AGG CHECK {cname}: n={len(rws)} hits={hits} fa={fa} fh={fh:.6f} far_pooled={fa/fh if fh else 0:.6f}")

print("VERIFY_AND_EXTRACT_OK")
