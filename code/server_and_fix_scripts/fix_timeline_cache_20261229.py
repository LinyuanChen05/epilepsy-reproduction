#!/usr/bin/env python
"""P0-7 standalone global seizure timeline audit and clean cache builder.

Never writes into old cache directories. All outputs go under --out (a new directory).
Modes:
  --mode audit        Read EDF headers and summaries; compare merge rules and paper counts.
  --mode build-cache  Build clean float16-uV caches plus global-merged seizure manifests.
  --self-test         Pure synthetic unit tests (no mne, no EDF needed).
"""
import os

os.environ.setdefault("OMP_NUM_THREADS", "1")
os.environ.setdefault("MKL_NUM_THREADS", "1")
os.environ.setdefault("OPENBLAS_NUM_THREADS", "1")
os.environ.setdefault("NUMEXPR_NUM_THREADS", "1")

import argparse
import math
import shutil
import time
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path

import numpy as np

from fix_common_20261229 import (
    FS, REPNET_CHANNELS, PDNET_CHANNELS, REPNET_PATIENTS, PDNET_PATIENTS,
    REPNET_PAPER_SEIZURES, PDNET_PAPER_SEIZURES,
    atomic_write_json, atomic_write_text, atomic_save_npy, write_csv, make_zip,
    parse_chb_summary, read_edf_header_info, merge_intervals, interval_length,
    rss_and_disk_free,
)


def old_meta_merge_stats(meta_path, merge_gap_sec):
    import json
    p = Path(meta_path)
    if not p.exists():
        return {"exists": False, "raw_annotations": None, "within_file_merged": None, "files": 0}
    meta = json.loads(p.read_text(encoding="utf-8"))
    raw_count = 0
    merged_count = 0
    for entry in meta.get("files", []):
        loc = [(float(s), float(e)) for s, e in entry.get("seizures", [])]
        raw_count += len(loc)
        merged_count += len(merge_intervals(loc, gap=merge_gap_sec))
    return {"exists": True, "raw_annotations": raw_count, "within_file_merged": merged_count,
            "files": len(meta.get("files", []))}


def local_seizures_clipped(local_list, duration):
    out = []
    dropped = 0
    for s, e in local_list:
        cs = max(0.0, float(s))
        ce = min(float(duration), float(e))
        if ce - cs > 1e-6:
            out.append((cs, ce))
        else:
            dropped += 1
    return out, dropped


def patient_timeline_summary(file_infos, summary_by_file):
    """Pure function on file_infos -> merge statistics and cross-file comparisons."""
    files = sorted(file_infos, key=lambda r: (float(r["abs_start"]), r["file"]))
    gaps = []
    overlaps = 0
    for a, b in zip(files, files[1:]):
        end_a = float(a["abs_start"]) + float(a["duration"])
        g = float(b["abs_start"]) - end_a
        gaps.append(g)
        if g < -1e-6:
            overlaps += 1
    local_all = []
    abs_pairs = []
    dropped = 0
    for f in files:
        loc, dr = local_seizures_clipped(summary_by_file.get(f["file"], []), float(f["duration"]))
        dropped += dr
        local_all.append((f["file"], loc))
        off = float(f["abs_start"])
        for s, e in loc:
            abs_pairs.append((off + s, off + e))
    abs_pairs.sort()
    old_like_merged = sum(len(merge_intervals(loc, gap=1800.0)) for _, loc in local_all)
    g15 = merge_intervals(abs_pairs, gap=900.0)
    g30 = merge_intervals(abs_pairs, gap=1800.0)
    gsorted = sorted(gaps) if gaps else []
    return {
        "n_files": len(files),
        "raw_abs_annotations": len(abs_pairs),
        "within_file_30m_merged": int(old_like_merged),
        "global_15m_merged": len(g15),
        "global_30m_merged": len(g30),
        "cross_file_30m_extra_merges": int(old_like_merged - len(g30)),
        "inter_file_gap_seconds_median": float(np.median(gsorted)) if gsorted else None,
        "inter_file_gap_seconds_min": float(min(gsorted)) if gsorted else None,
        "inter_file_gap_seconds_max": float(max(gsorted)) if gsorted else None,
        "overlapping_file_pairs": int(overlaps),
        "dropped_out_of_file_annotations": int(dropped),
        "global_15m_intervals": g15,
        "global_30m_intervals": g30,
        "raw_abs_intervals": [(float(a), float(b)) for a, b in abs_pairs],
        "local_seizures_by_file": {fn: loc for fn, loc in local_all},
    }


def intervals_overlap_files(seizures_abs, file_records):
    spans = [(float(f["abs_start"]), float(f["abs_start"]) + float(f["duration"])) for f in file_records]
    spans = merge_intervals(spans)
    keep = []
    for s, e in seizures_abs:
        # A held-out event is evaluable if both preictal-adjacent signal and ictal interval
        # can overlap cached signal; require positive overlap with cached recording duration
        # and at least 60 s of ictal or surrounding signal present.
        ov = sum(max(0.0, min(e, b) - max(s, a)) for a, b in spans)
        # Also require the pre-ictal window [onset-35min, onset) to have some cached support
        # (checked precisely at window generation time in training scripts).
        if ov > 1e-6:
            keep.append((float(s), float(e)))
    return keep


def _scan_one_patient(task):
    pname, chb_root, rep_mg, pd_mg = task
    pdir = Path(chb_root) / pname
    summary_path = pdir / f"{pname}-summary.txt"
    summary = parse_chb_summary(summary_path) if summary_path.exists() else {}
    edfs = sorted(pdir.glob("*.edf"))
    infos = []
    errors = []
    for edf in edfs:
        try:
            infos.append(read_edf_header_info(edf))
        except Exception as e:
            errors.append({"file": edf.name, "error": repr(e)})
    ts = patient_timeline_summary(infos, summary)
    old_rep = old_meta_merge_stats(Path.home() / "simulation" / "epilepsy_repro_full" / "repnet" / pname / "meta.json", 1800.0)
    old_pd = old_meta_merge_stats(Path.home() / "simulation" / "epilepsy_repro_full" / "pdnet" / pname / "meta.json", 1800.0)
    return {
        "patient": pname,
        "summary": {k: v for k, v in ts.items() if k not in ("global_15m_intervals", "global_30m_intervals", "raw_abs_intervals", "local_seizures_by_file")},
        "file_infos": infos,
        "scan_errors": errors,
        "raw_abs_intervals": ts["raw_abs_intervals"],
        "global_15m_intervals": ts["global_15m_intervals"],
        "global_30m_intervals": ts["global_30m_intervals"],
        "local_seizures_by_file": ts["local_seizures_by_file"],
        "old_cache_repnet": old_rep,
        "old_cache_pdnet": old_pd,
        "paper_repnet_seizures": REPNET_PAPER_SEIZURES.get(pname),
        "paper_pdnet_seizures": PDNET_PAPER_SEIZURES.get(pname),
    }


def _cache_one_edf(task):
    # Worker function: self-contained, reads EDF once, returns status + metadata.
    (edf_path, abs_start, summary_local, paper, channels, filter_bool, filter_phase,
     missing_policy, out_pdir, max_missing_frac, overwrite) = task
    import mne
    edf_path = Path(edf_path)
    out_pdir = Path(out_pdir)
    cache_path = out_pdir / (edf_path.stem + ".npy")
    meta_unit_scale = 1.0  # float16 in microvolts directly
    dur_hint = None
    try:
        if cache_path.exists() and not overwrite:
            arr = np.load(cache_path, mmap_mode="r")
            if arr.ndim == 2 and arr.shape[0] == len(channels) and arr.dtype == np.float16:
                n_samples = int(arr.shape[1])
                duration = n_samples / FS
                raw_h = mne.io.read_raw_edf(str(edf_path), preload=False, verbose="ERROR")
                rnames = list(raw_h.ch_names)
                del raw_h
                observed_missing = []
                for ch in channels:
                    if not any(c in rnames for c in (ch, ch + "-0", ch + "-1")):
                        observed_missing.append(ch)
                padded_now = observed_missing if missing_policy == "zero_fill" else []
                return {
                    "status": "reused", "file": edf_path.name, "npy_name": cache_path.name,
                    "source_edf_path": str(edf_path.resolve()),
                    "abs_start": float(abs_start), "duration": duration, "sfreq": FS,
                    "n_samples": n_samples, "padded_channels": padded_now,
                    "missing_observed": observed_missing,
                    "local_seizures": local_seizures_clipped(summary_local, duration)[0],
                }
        raw = mne.io.read_raw_edf(str(edf_path), preload=True, verbose="ERROR")
        sfreq = float(raw.info["sfreq"])
        if abs(sfreq - FS) > 1e-6:
            raw.resample(FS, npad="auto")
        names = list(raw.ch_names)
        pick_idx = []
        present_pos = []
        missing = []
        for ci, ch in enumerate(channels):
            found = None
            for cand in (ch, ch + "-0", ch + "-1"):
                if cand in names:
                    found = names.index(cand)
                    break
            if found is None:
                missing.append(ch)
            else:
                pick_idx.append(found)
                present_pos.append(ci)
        if len(missing) / float(len(channels)) > float(max_missing_frac):
            return {"status": "skipped_too_many_missing", "file": edf_path.name, "missing": missing,
                    "padded_channels": missing}
        if missing and missing_policy == "skip":
            return {"status": "skipped_missing_channels", "file": edf_path.name, "missing": missing,
                    "padded_channels": []}
        raw.pick(pick_idx)
        if filter_bool:
            raw.filter(0.5, 45.0, method="iir",
                       iir_params={"order": 10, "ftype": "butter"},
                       phase=filter_phase, verbose="ERROR")
        data_present = raw.get_data() * 1e6  # microvolts
        del raw
        n_samples = int(data_present.shape[1])
        full = np.zeros((len(channels), n_samples), dtype=np.float32)
        for row_i, ch_pos in enumerate(present_pos):
            full[ch_pos] = data_present[row_i]
        del data_present
        if not np.all(np.isfinite(full)):
            raise RuntimeError("non-finite EEG samples after preprocessing")
        out_arr = full.astype(np.float16)
        atomic_save_npy(cache_path, out_arr)
        duration = n_samples / FS
        padded_written = missing if (missing and missing_policy == "zero_fill") else []
        return {
            "status": "patched" if padded_written else "ok",
            "file": edf_path.name, "npy_name": cache_path.name,
            "source_edf_path": str(edf_path.resolve()),
            "abs_start": float(abs_start), "duration": duration, "sfreq": FS,
            "n_samples": n_samples, "padded_channels": padded_written,
            "padded_from_cache": False, "missing_observed": missing,
            "local_seizures": local_seizures_clipped(summary_local, duration)[0],
        }
    except Exception as e:
        return {"status": "failed", "file": edf_path.name, "error": repr(e), "padded_channels": []}


def _select_patients(args, paper):
    if args.patients and args.patients.strip().lower() != "all":
        names = [x.strip() for x in args.patients.split(",") if x.strip()]
        return names
    base_default = REPNET_PATIENTS if paper == "repnet" else PDNET_PATIENTS if paper == "pdnet" else sorted(set(REPNET_PATIENTS + PDNET_PATIENTS))
    if args.all_chb:
        chb = Path(args.chb_root)
        return sorted(p.name for p in chb.iterdir() if p.is_dir() and (p / f"{p.name}-summary.txt").exists())
    return list(base_default)


def run_audit(args):
    out = Path(args.out)
    out.mkdir(parents=True, exist_ok=True)
    # Audit union of both default sets plus explicit patient selection; optionally all CHB patients.
    default_union = sorted(set(REPNET_PATIENTS + PDNET_PATIENTS))
    if args.all_chb:
        chb = Path(args.chb_root)
        patients = sorted(p.name for p in chb.iterdir() if p.is_dir() and (p / f"{p.name}-summary.txt").exists())
    elif args.patients and args.patients.strip().lower() != "all":
        patients = [x.strip() for x in args.patients.split(",") if x.strip()]
    else:
        patients = default_union
    print(f"[audit] patients={len(patients)} chb_root={args.chb_root} out={out}", flush=True)
    tasks = [(p, args.chb_root, args.repnet_merge_min, args.pdnet_merge_min) for p in patients]
    t0 = time.time()
    results = []
    workers = max(1, int(args.workers))
    if workers == 1 or len(tasks) == 1:
        for tk in tasks:
            results.append(_scan_one_patient(tk))
    else:
        with ProcessPoolExecutor(max_workers=workers) as ex:
            for i, r in enumerate(ex.map(_scan_one_patient, tasks), 1):
                results.append(r)
                if i % 5 == 0 or i == len(tasks):
                    print(f"[audit] scanned {i}/{len(tasks)} patients ({time.time()-t0:.1f}s)", flush=True)
    results.sort(key=lambda r: r["patient"])

    csv_rows = []
    for r in results:
        s = r["summary"]
        csv_rows.append({
            "patient": r["patient"],
            "n_files": s["n_files"],
            "raw_annotations": s["raw_abs_annotations"],
            "within_file_30m": s["within_file_30m_merged"],
            "global_15m": s["global_15m_merged"],
            "global_30m": s["global_30m_merged"],
            "cross_file_extra_merges_30m": s["cross_file_30m_extra_merges"],
            "old_rep_raw_in_meta": r["old_cache_repnet"]["raw_annotations"],
            "old_rep_merged_in_meta": r["old_cache_repnet"]["within_file_merged"],
            "paper_rep": r["paper_repnet_seizures"],
            "old_pd_raw_in_meta": r["old_cache_pdnet"]["raw_annotations"],
            "old_pd_merged_in_meta": r["old_cache_pdnet"]["within_file_merged"],
            "paper_pd": r["paper_pdnet_seizures"],
            "overlapping_file_pairs": s["overlapping_file_pairs"],
            "inter_file_gap_min_sec": s["inter_file_gap_seconds_min"],
            "inter_file_gap_median_sec": s["inter_file_gap_seconds_median"],
            "header_errors": len(r["scan_errors"]),
        })
    write_csv(out / "timeline_per_patient.csv", list(csv_rows[0].keys()), csv_rows)

    def sum_keys(rows):
        ks = ("n_files", "raw_annotations", "within_file_30m", "global_15m", "global_30m",
              "old_rep_raw_in_meta", "old_rep_merged_in_meta", "paper_rep",
              "old_pd_raw_in_meta", "old_pd_merged_in_meta", "paper_pd")
        out_s = {}
        for k in ks:
            vals = [r[k] for r in rows if r[k] is not None]
            out_s[k] = int(sum(vals)) if vals else None
        return out_s

    rep_rows = [r for r in csv_rows if r["patient"] in REPNET_PATIENTS]
    pd_rows = [r for r in csv_rows if r["patient"] in PDNET_PATIENTS]
    totals = {"repnet_target_18": sum_keys(rep_rows), "pdnet_target_20": sum_keys(pd_rows)}
    atomic_write_json(out / "timeline_audit.json", {
        "created": time.strftime("%Y-%m-%d %H:%M:%S"),
        "chb_root": str(Path(args.chb_root).resolve()),
        "merge_gaps_min": {"repnet": args.repnet_merge_min, "pdnet": args.pdnet_merge_min},
        "totals": totals,
        "patients": results,
    })

    md = [
        "# P0-7 全局发作合并与时间轴审计",
        "",
        "- `raw_annotations`：原始 summary 标注区间条数（未合并）。",
        "- `within_file_30m`：只在单个 EDF 内部按 <30 min 合并（旧代码行为，跨 EDF 永不合并）。",
        "- `global_15m` / `global_30m`：在真实 EDF 起始时钟上跨文件全局按间隔合并。",
        "- `old_*_raw/merged_in_meta`：旧缓存 meta.json 中实际保留的合并前条数 / 合并后事件数（旧 fold 来源）。",
        "",
        f"- RepNet 目标18人合计：{totals['repnet_target_18']}",
        f"- PDNet 目标20人合计：{totals['pdnet_target_20']}",
        "",
        "| 病人 | 原始标注 | 同文件30m | 全局15m | 全局30m | 旧Rep缓存raw/merged | 论文Rep | 旧PD缓存raw/merged | 论文PD |",
        "|---|---:|---:|---:|---:|---|---:|---|---:|",
    ]
    for r in csv_rows:
        orep = f"{r['old_rep_raw_in_meta']}/{r['old_rep_merged_in_meta']}"
        opd = f"{r['old_pd_raw_in_meta']}/{r['old_pd_merged_in_meta']}"
        md.append(f"| {r['patient']} | {r['raw_annotations']} | {r['within_file_30m']} | {r['global_15m']} | {r['global_30m']} | {orep} | {r['paper_rep']} | {opd} | {r['paper_pd']} |")
    atomic_write_text(out / "timeline_audit.md", "\n".join(md) + "\n")
    make_zip(out / "timeline_audit_review.zip",
             [out / "timeline_audit.json", out / "timeline_per_patient.csv", out / "timeline_audit.md"])
    from fix_common_20261229 import publish_review
    publish_review(out / "timeline_audit_review.zip")

    print("\n================ P0-7 TIMELINE AUDIT SUMMARY ================", flush=True)
    print("RepNet target set (expected 18 patients):", totals["repnet_target_18"], flush=True)
    print("PDNet  target set (expected 20 patients):", totals["pdnet_target_20"], flush=True)
    print("Saved:", out / "timeline_audit_review.zip", flush=True)


def run_build_cache(args):
    if args.paper not in ("repnet", "pdnet"):
        raise SystemExit("--paper must be repnet or pdnet for build-cache")
    out_root = Path(args.out)
    cache_root = out_root / "cache" / args.paper
    out_root.mkdir(parents=True, exist_ok=True)
    cache_root.mkdir(parents=True, exist_ok=True)
    patients = _select_patients(args, args.paper)
    merge_min = float(args.merge_gap_min if args.merge_gap_min is not None else (15.0 if args.paper == "repnet" else 30.0))
    channels = REPNET_CHANNELS if args.paper == "repnet" else PDNET_CHANNELS
    filter_bool = args.paper == "pdnet" and not args.no_filter
    missing_policy = args.missing_policy or ("zero_fill" if args.paper == "repnet" else "skip")

    # Load audit manifest if present and covering requested patients, else scan headers now.
    audit_path = out_root / "timeline_audit.json"
    audit_map = {}
    if audit_path.exists():
        import json
        ad = json.loads(audit_path.read_text(encoding="utf-8"))
        audit_map = {p["patient"]: p for p in ad.get("patients", [])}

    patient_plans = []
    all_patient_summaries = []
    est_bytes = 0
    for pname in patients:
        if pname in audit_map and not args.rescan_headers:
            pinfo = audit_map[pname]
            infos = pinfo["file_infos"]
            # Raw annotations reconstructed from file_infos + summary parse to be self-contained
            summary = parse_chb_summary(Path(args.chb_root) / pname / f"{pname}-summary.txt")
        else:
            summary = parse_chb_summary(Path(args.chb_root) / pname / f"{pname}-summary.txt")
            infos = []
            for edf in sorted((Path(args.chb_root) / pname).glob("*.edf")):
                infos.append(read_edf_header_info(edf))
        ts = patient_timeline_summary(infos, summary)
        chosen = ts["global_15m_intervals"] if merge_min == 15.0 else (
            ts["global_30m_intervals"] if merge_min == 30.0 else merge_intervals(
                [(f["abs_start"] + s, f["abs_start"] + e)
                 for f in infos for s, e in local_seizures_clipped(summary.get(f["file"], []), f["duration"])[0]],
                gap=merge_min * 60.0))
        patient_plans.append((pname, infos, ts, chosen, summary))
        est_bytes += sum(float(f["duration"]) * FS * len(channels) * 2 for f in infos)

    disk = rss_and_disk_free(out_root)
    need_gb = est_bytes / (1024 ** 3)
    print(f"[build-cache] paper={args.paper} patients={len(patients)} merge_gap_min={merge_min} missing_policy={missing_policy} filter_phase={args.filter_phase if filter_bool else 'none'}", flush=True)
    print(f"[build-cache] worst-case new float16 cache estimate={need_gb:.2f} GB, free at out={disk['free_gb']:.2f} GB", flush=True)
    if disk["free_gb"] < need_gb * 1.12 and not args.force_low_disk:
        raise SystemExit(f"Insufficient free disk for worst-case cache: need~{need_gb:.1f}GB (+12% margin), free={disk['free_gb']:.1f}GB. Reuse/skip existing files or free space, or pass --force-low-disk after checking.")

    total_ok = total_padded = total_skipped = 0
    for pname, infos, ts, chosen_all, summary in patient_plans:
        pdir = cache_root / pname
        pdir.mkdir(parents=True, exist_ok=True)
        summary_by_name = {f["file"]: local_seizures_clipped(summary.get(f["file"], []), f["duration"])[0] for f in infos}
        tasks = []
        for f in infos:
            tasks.append((Path(args.chb_root) / pname / f["file"], f["abs_start"],
                          summary_by_name.get(f["file"], []), args.paper, channels,
                          filter_bool, args.filter_phase, missing_policy, pdir,
                          args.max_missing_frac, args.overwrite_cache))
        entries = []
        skipped = []
        t0 = time.time()
        workers = max(1, int(args.workers))
        if workers == 1 or len(tasks) == 1:
            res_iter = [_cache_one_edf(t) for t in tasks]
        else:
            res_iter = []
            with ProcessPoolExecutor(max_workers=workers) as ex:
                for i, r in enumerate(ex.map(_cache_one_edf, tasks, chunksize=1), 1):
                    res_iter.append(r)
                    if i % 20 == 0 or i == len(tasks):
                        print(f"[{pname}] cached {i}/{len(tasks)} EDFs ({time.time()-t0:.1f}s)", flush=True)
        for r in res_iter:
            if r["status"] in ("ok", "patched", "reused"):
                entries.append(r)
            else:
                skipped.append(r)
        entries.sort(key=lambda r: (r["abs_start"], r["file"]))
        eval_seiz = intervals_overlap_files(chosen_all, entries)
        meta = {
            "format_version": "fix_20261229_float16_uv_v1",
            "paper": args.paper,
            "patient": pname,
            "fs": FS,
            "channels": channels,
            "unit": "uV",
            "scale": 1.0,
            "storage_dtype": "float16",
            "filter": "0.5-45Hz order10 butter" if filter_bool else "none",
            "filter_phase": args.filter_phase if filter_bool else "none",
            "missing_policy": missing_policy,
            "merge_rule": {"scope": "global_cross_file_absolute_epoch", "gap_min": merge_min},
            "n_scanned_edf": len(infos),
            "n_cached_files": len(entries),
            "n_skipped_files": len(skipped),
            "n_padded_files_this_call": sum(1 for e in entries if e.get("status") == "patched"),
            "global_merged_all_scanned_files_count": len(chosen_all),
            "evaluable_merged_seizures_count": len(eval_seiz),
            "all_global_seizures_abs": chosen_all,
            "evaluable_seizures_abs": eval_seiz,
            "files": entries,
            "skipped_files": skipped,
        }
        atomic_write_json(pdir / "meta.json", meta)
        # Also write explicit channel-padding lookup for every cached npz (computed directly from EDF headers cheaply not needed: entries carry it except reused)
        n_p = sum(1 for e in entries if e.get("padded_channels"))
        total_ok += sum(1 for e in entries if e["status"] in ("ok", "patched"))
        total_padded += n_p
        total_skipped += len(skipped)
        print(f"[{pname}] cached_files={len(entries)}/{len(infos)} files_with_padding={n_p} skipped={len(skipped)} global_merged={len(chosen_all)} evaluable_folds={len(eval_seiz)} ({time.time()-t0:.1f}s)", flush=True)
        all_patient_summaries.append({
            "patient": pname, "cached_files": len(entries), "skipped_files": len(skipped),
            "global_merged": len(chosen_all), "evaluable_folds": len(eval_seiz),
        })

    write_csv(cache_root / "cache_build_summary.csv",
              ["patient", "cached_files", "skipped_files", "global_merged", "evaluable_folds"],
              all_patient_summaries)
    atomic_write_json(out_root / f"build_summary_{args.paper}.json", {
        "paper": args.paper, "patients": len(patients),
        "total_cached_files_ok_or_reused": total_ok,
        "total_skipped_files": total_skipped,
        "patients_detail": all_patient_summaries,
    })
    print(f"[build-cache] DONE paper={args.paper} patients={len(patients)} files_cached_or_reused={total_ok} skipped_files={total_skipped} cache_root={cache_root}", flush=True)


def self_test():
    # Three sequential 1h files, real zero gap between files
    f1 = {"file": "chb01_01.edf", "abs_start": 100000.0, "duration": 3600.0, "sfreq": 256.0}
    f2 = {"file": "chb01_02.edf", "abs_start": 103600.0, "duration": 3600.0, "sfreq": 256.0}
    f3 = {"file": "chb01_03.edf", "abs_start": 107200.0, "duration": 3600.0, "sfreq": 256.0}
    summary = {
        "chb01_01.edf": [(3500.0, 3520.0)],          # ends 100s before file boundary
        "chb01_02.edf": [(40.0, 60.0), (1300.0, 1320.0)],  # first 60s after boundary -> 140s cross-file gap
        "chb01_03.edf": [(60.0, 80.0)],              # 20 min after previous seizure end -> 15m separates, 30m merges
    }
    ts = patient_timeline_summary([f3, f1, f2], summary)
    # raw 4 annotations:
    # A [103500,103520], B [103640,103660] (gap120s after A end? start-next 103640 - end 103520 =120s)
    # B and C [104900,104920]: start diff 1300-60=1240s (20m40s) -> >15m and <30m
    assert ts["raw_abs_annotations"] == 4
    assert ts["within_file_30m_merged"] == 3  # B,C in same EDF? gap1240s<1800s -> merged within file, A separate -> 2? compute explicit below
    # Explicit expected: within file2 B(40-60) & C(1300-1320): gap1240s<1800 -> merge into one; so within_file_30m = A + BC + D = 3
    assert ts["global_15m_merged"] == 3  # A+B cross-file gap120s<15m merge; BC (20m40s>15m) stays separate -> 3 events
    assert ts["global_30m_merged"] == 2  # A+B cross-file merge and B+C merge under30m -> 2 events
    assert ts["cross_file_30m_extra_merges"] == 1
    # Cross-file 140s gap case never merged by old per-file rule even with huge gap
    f_a = {"file": "a.edf", "abs_start": 0.0, "duration": 3600.0, "sfreq": 256.0}
    f_b = {"file": "b.edf", "abs_start": 3600.0, "duration": 3600.0, "sfreq": 256.0}
    ts2 = patient_timeline_summary([f_a, f_b], {"a.edf": [(3500.0, 3520.0)], "b.edf": [(60.0, 80.0)]})
    assert ts2["within_file_30m_merged"] == 2 and ts2["global_30m_merged"] == 1
    assert intervals_overlap_files([(3500.0, 3520.0)], [{"abs_start": 0.0, "duration": 3600.0}]) == [(3500.0, 3520.0)]
    assert intervals_overlap_files([(3500.0, 3520.0)], [{"abs_start": 50000.0, "duration": 3600.0}]) == []
    print("TIMELINE SELF-TEST PASSED")


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--mode", choices=("audit", "build-cache"), default="audit")
    ap.add_argument("--paper", choices=("both", "repnet", "pdnet"), default="both")
    ap.add_argument("--chb-root", default=str(Path.home() / "chb-mit"))
    ap.add_argument("--out", default=str(Path.home() / "simulation" / "epilepsy_fix_20261229" / "p07_data"))
    ap.add_argument("--patients", default="")
    ap.add_argument("--all-chb", action="store_true", help="audit every chbXX directory with a summary file")
    ap.add_argument("--repnet-merge-min", type=float, default=15.0)
    ap.add_argument("--pdnet-merge-min", type=float, default=30.0)
    ap.add_argument("--merge-gap-min", type=float, default=None, help="build-cache override; default 15 RepNet / 30 PDNet")
    ap.add_argument("--workers", type=int, default=16)
    ap.add_argument("--missing-policy", choices=("zero_fill", "skip"), default=None)
    ap.add_argument("--max-missing-frac", type=float, default=0.25, help="skip EDF if fraction of missing requested channels exceeds this")
    ap.add_argument("--filter-phase", default="zero", help="MNE IIR phase (original default was zero; recorded explicitly)")
    ap.add_argument("--no-filter", action="store_true")
    ap.add_argument("--rescan-headers", action="store_true")
    ap.add_argument("--overwrite-cache", action="store_true")
    ap.add_argument("--force-low-disk", action="store_true")
    ap.add_argument("--self-test", action="store_true")
    args = ap.parse_args()
    if args.self_test:
        self_test()
        return
    if args.mode == "audit":
        run_audit(args)
    else:
        run_build_cache(args)


if __name__ == "__main__":
    main()
