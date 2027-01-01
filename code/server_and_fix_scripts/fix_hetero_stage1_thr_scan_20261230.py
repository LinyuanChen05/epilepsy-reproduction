#!/usr/bin/env python
"""异构“预测+检测”第一级门控阈值扫描（默认 0.1–0.5，严格因果第一级概率，纯 CPU 离线重评分）。

NEW standalone script; never modifies locked scripts, formal outputs, caches, or previous result dirs.
Reuses hash-pinned locked functions from:
  fix_common_20261229.py                  (3598b99e...)
  fix_repnet_v4_rescore_conventions...py  (36aaf0db...)
  fix_hetero_repnet_pdnet_clean...py      (5dbad2c5...)  -- point gating, scoring, verify, random
  fix_hetero_c2_convention_20261230.py    (80d8d4ea...)  -- C2 S_iv entries, circle build, scoring, verify

C2 Monte Carlo uses an exact vectorized CDF/component-count equivalent of locked _score_triple_circle
to remove per-piece Python loops. Before ANY Monte Carlo draw, for EVERY C2 job and EVERY pair:
  - score_fast vs locked _score_triple_circle asserted equal at d=0 and 16 random shifts
    (exact fa_ep integer equality, identical pre/sys hit booleans, overlap seconds <1e-5 s diff);
  - d=0 score_fast asserted equal to observed pair C2 metrics;
  - locked brute-original verify_triple_circle also run on 6 spanning pairs per job.
At th=0.5 anchor jobs, observed AND random results are hard-tied to previous verified HP/HC JSONs.
"""
import os
os.environ["CUDA_VISIBLE_DEVICES"] = "-1"

import argparse
import csv
import hashlib
import json
import math
import sys
import time
import unicodedata
from pathlib import Path

import numpy as np

HERE = Path(__file__).resolve().parent
if str(HERE) not in sys.path:
    sys.path.insert(0, str(HERE))

PINNED = {
    "fix_common_20261229.py": "3598b99eeb740f69590a0a1f6a48e240a3ce8d8af56379dd3c7f606e004aeb2c",
    "fix_repnet_v4_rescore_conventions_20261230.py": "36aaf0db9a2ee4034da7421245211506fa4a4d1c79f7b89be465812d11aea6bf",
    "fix_hetero_repnet_pdnet_clean_20261230.py": "5dbad2c5567b9b1067efe7967fd6880a0d53bb50f7f717d806d964607cb103b1",
    "fix_hetero_c2_convention_20261230.py": "80d8d4eac0532128bd77e212bffe6b59e901e271ac592266c42dfb5cd999eb76",
}


def verify_pinned_files():
    for fn, h in PINNED.items():
        p = HERE / fn
        if not p.is_file():
            raise RuntimeError(f"missing pinned module {p}")
        got = hashlib.sha256(p.read_bytes()).hexdigest()
        if got != h:
            raise RuntimeError(f"SHA256 mismatch on {fn}: {got} != {h}")


verify_pinned_files()

import torch
assert not torch.cuda.is_available() and not torch.cuda.is_initialized(), "Strictly CPU-only script."

from fix_common_20261229 import (
    apply_mmcd, load_clean_cache_meta, atomic_write_json, atomic_write_text, write_csv,
    make_zip, publish_review, isolated_review_env,
)
import fix_hetero_repnet_pdnet_clean_20261230 as hp_mod
import fix_hetero_c2_convention_20261230 as hc_mod

for mod, fn in ((hp_mod, "fix_hetero_repnet_pdnet_clean_20261230.py"), (hc_mod, "fix_hetero_c2_convention_20261230.py")):
    assert Path(mod.__file__).resolve() == (HERE / fn).resolve(), f"{fn} imported from wrong path"

STRICT_CAUSAL_MODES = ("mmcd_causal_mc", "base_eval")
G_SECS = (900.0, 1800.0, 3600.0)
HC_CFG_ORDER = [
    "causal_MMCD_G900s", "causal_MMCD_G1800s_MAIN", "causal_MMCD_G3600s",
    "base_eval_G900s", "base_eval_G1800s", "base_eval_G3600s",
]
HP_CFG_MAP = {
    ("mmcd_causal_mc", 900.0): "causal_MMCD_G900s",
    ("mmcd_causal_mc", 1800.0): "causal_MMCD_G1800s_MAIN",
    ("mmcd_causal_mc", 3600.0): "causal_MMCD_G3600s",
    ("base_eval", 1800.0): "base_eval_G1800s",
}
HC_CFG_MAP = {
    ("mmcd_causal_mc", 900.0): "causal_MMCD_G900s",
    ("mmcd_causal_mc", 1800.0): "causal_MMCD_G1800s_MAIN",
    ("mmcd_causal_mc", 3600.0): "causal_MMCD_G3600s",
    ("base_eval", 900.0): "base_eval_G900s",
    ("base_eval", 1800.0): "base_eval_G1800s",
    ("base_eval", 3600.0): "base_eval_G3600s",
}
POINT_SWEEP_METHODS = ("Strategy_B", "Strategy_A")
C2_SWEEP_METHODS = ("Strategy_B_C2", "Strategy_A_C2")


# ---------------- Fast exact triple-circle scorer (equivalent to locked _score_triple_circle) ----------------

def prep_triple_fast(fc):
    ps, pw = fc["ps"], fc["pw"]
    pe = ps + pw
    P = len(ps)
    m_pre, m_sys, m_fa = fc["m_pre"], fc["m_sys"], fc["m_fa"]
    g = {
        "ps": ps, "P": P, "L": fc["L"], "A_lo": fc["A_lo"], "A_len": fc["A_len"],
        "m_pre": m_pre, "m_sys": m_sys, "m_fa": m_fa,
        "cm_pre": np.concatenate([[0.0], np.cumsum(m_pre * pw)]),
        "cm_sys": np.concatenate([[0.0], np.cumsum(m_sys * pw)]),
        "cm_fa": np.concatenate([[0.0], np.cumsum(m_fa * pw)]),
    }
    Fa, Fb = [], []
    i = 0
    while i < P:
        if m_fa[i]:
            a = float(ps[i])
            b = float(pe[i])
            j = i
            while j + 1 < P and m_fa[j + 1] and fc["seam_join"][j]:
                j += 1
                b = float(pe[j])
            Fa.append(a)
            Fb.append(b)
            i = j + 1
        else:
            i += 1
    g["Fa"] = np.array(Fa, dtype=np.float64)
    g["Fb"] = np.array(Fb, dtype=np.float64)
    return g


def score_triple_fast(g, d_vals):
    d = np.asarray(d_vals, dtype=np.float64)
    B = len(d)
    L = g["L"]
    A_lo, A_len = g["A_lo"], g["A_len"]
    if len(A_lo) == 0 or L <= 0 or B == 0:
        zf = np.zeros(B, dtype=np.float64)
        return zf, zf.copy(), np.zeros(B, dtype=np.int64), zf.copy()
    s1 = np.mod(A_lo[None, :] + d[:, None], L)
    e1u = s1 + A_len[None, :]
    lo_u = np.concatenate([s1, np.zeros_like(s1)], axis=1)
    hi_u = np.concatenate([np.minimum(e1u, L), np.maximum(e1u - L, 0.0)], axis=1)
    ps, P = g["ps"], g["P"]
    lo_c = np.clip(lo_u, 0.0, L)
    hi_c = np.clip(hi_u, 0.0, L)
    idx_lo = np.clip(np.searchsorted(ps, lo_c, side="right") - 1, 0, P - 1)
    idx_hi = np.clip(np.searchsorted(ps, hi_c, side="right") - 1, 0, P - 1)
    ps_lo, ps_hi = ps[idx_lo], ps[idx_hi]
    m_pre, m_sys, m_fa = g["m_pre"], g["m_sys"], g["m_fa"]
    pre_sec = np.maximum(0.0, (g["cm_pre"][idx_hi] + (hi_c - ps_hi) * m_pre[idx_hi])
                         - (g["cm_pre"][idx_lo] + (lo_c - ps_lo) * m_pre[idx_lo])).sum(axis=1)
    sys_sec = np.maximum(0.0, (g["cm_sys"][idx_hi] + (hi_c - ps_hi) * m_sys[idx_hi])
                         - (g["cm_sys"][idx_lo] + (lo_c - ps_lo) * m_sys[idx_lo])).sum(axis=1)
    fa_sec = np.maximum(0.0, (g["cm_fa"][idx_hi] + (hi_c - ps_hi) * m_fa[idx_hi])
                        - (g["cm_fa"][idx_lo] + (lo_c - ps_lo) * m_fa[idx_lo])).sum(axis=1)

    # Non-decreasing interval starts on [0, L]: all rotated wrap tails have lo=0 first, then sorted s1.
    order = np.argsort(s1, axis=1, kind="mergesort")
    s1_s = np.take_along_axis(s1, order, axis=1)
    e1u_s = np.take_along_axis(e1u, order, axis=1)
    lo_all = np.concatenate([np.zeros_like(s1), s1_s], axis=1)
    hi_all = np.concatenate([np.maximum(e1u - L, 0.0), np.minimum(e1u_s, L)], axis=1)
    fa_ep = np.zeros(B, dtype=np.int64)
    for k in range(len(g["Fa"])):
        c_lo = np.maximum(lo_all, float(g["Fa"][k]))
        c_hi = np.minimum(hi_all, float(g["Fb"][k]))
        valid = c_hi > c_lo + 1e-12
        lo_s = np.where(valid, c_lo, np.inf)
        hi_s = np.where(valid, c_hi, -np.inf)
        prev_max = np.concatenate([np.full((B, 1), -np.inf), np.maximum.accumulate(hi_s, axis=1)[:, :-1]], axis=1)
        fa_ep += (valid & (lo_s > prev_max + 1e-9)).sum(axis=1)
    return pre_sec, sys_sec, fa_ep, fa_sec


def run_c2_dual_random_fast(models, n_rep, seed):
    """Verbatim copy of locked run_c2_dual_random except calling score_triple_fast on prepped geometry.
    Same RNG consumption and chunk=200 order so integer hit matrices and p-values are identical."""
    B = int(n_rep)
    n = len(models)
    assert n > 0
    obs_hp = int(sum(m["obs"]["hit_pre"] for m in models))
    obs_hs = int(sum(m["obs"]["hit_sys"] for m in models))
    obs_fa = int(sum(m["obs"]["fa_count"] for m in models))
    obs_fh = float(sum(m["obs"]["fa_hours"] for m in models))
    obs_fsec = float(sum(m["obs"]["fa_state_sec"] for m in models))
    denom_sec = obs_fh * 3600.0
    pats = sorted({m["p"] for m in models})
    pat_cols = [np.array([mi for mi, m in enumerate(models) if m["p"] == p], dtype=np.int64) for p in pats]

    def macro_mean(H):
        return float(np.stack([H[:, c].mean(axis=1) for c in pat_cols], axis=1).mean())

    rng = np.random.default_rng(seed)
    scopes = {}
    for scope in ("pair", "patient"):
        U = np.empty((B, n), dtype=np.float64)
        if scope == "pair":
            U[:] = rng.random(size=(B, n))
        else:
            pu = rng.random(size=(B, len(pats)))
            pmap = {p: i for i, p in enumerate(pats)}
            for mi, m in enumerate(models):
                U[:, mi] = pu[:, pmap[m["p"]]]
        HP = np.empty((B, n), dtype=np.int8)
        HS = np.empty((B, n), dtype=np.int8)
        FA = np.empty((B, n), dtype=np.int32)
        FSEC = np.empty((B, n), dtype=np.float64)
        chunk = 200
        for b0 in range(0, B, chunk):
            b1 = min(B, b0 + chunk)
            hpc = np.zeros((b1 - b0, n), dtype=np.int8)
            hsc = np.zeros((b1 - b0, n), dtype=np.int8)
            fac = np.zeros((b1 - b0, n), dtype=np.int32)
            fsc = np.zeros((b1 - b0, n), dtype=np.float64)
            for mi, m in enumerate(models):
                ds = U[b0:b1, mi] * m["fc"]["L"]
                pre_sec, sys_sec, fa_p, fsec_p = score_triple_fast(m["fc_fast"], ds)
                hpc[:, mi] = (pre_sec > 1e-6).astype(np.int8)
                hsc[:, mi] = (sys_sec > 1e-6).astype(np.int8)
                fac[:, mi] = fa_p
                fsc[:, mi] = fsec_p
            HP[b0:b1] = hpc
            HS[b0:b1] = hsc
            FA[b0:b1] = fac
            FSEC[b0:b1] = fsc
        nhp, nhs, nfa = HP.sum(axis=1).astype(np.int64), HS.sum(axis=1).astype(np.int64), FA.sum(axis=1).astype(np.int64)
        ge_p, ge_s = int(np.sum(nhp >= obs_hp)), int(np.sum(nhs >= obs_hs))
        p_pre = (1.0 + ge_p) / float(B + 1)
        p_sys = (1.0 + ge_s) / float(B + 1)
        fsec_tot = FSEC.sum(axis=1)
        scopes[scope] = {
            "obs_hits_pre": obs_hp, "obs_hits_sys": obs_hs, "n_targets": int(n),
            "null_expected_hits_pre": float(nhp.mean()), "null_expected_sn_pre_micro": float(nhp.mean()) / n,
            "null_expected_hits_sys": float(nhs.mean()), "null_expected_sn_sys_micro": float(nhs.mean()) / n,
            "null_expected_sn_pre_macro": macro_mean(HP), "null_expected_sn_sys_macro": macro_mean(HS),
            "p_pre_upper": p_pre, "p_pre_formatted": (f"<={1.0/(B+1):.4g}" if ge_p == 0 else f"{p_pre:.4g}"),
            "p_sys_upper": p_sys, "p_sys_formatted": (f"<={1.0/(B+1):.4g}" if ge_s == 0 else f"{p_sys:.4g}"),
            "obs_fa": obs_fa, "fa_hours": obs_fh, "obs_far_per_h": obs_fa / obs_fh,
            "null_mean_fa": float(nfa.mean()), "null_mean_far_per_h": float(nfa.mean()) / obs_fh,
            "obs_fa_time_pct": 100.0 * obs_fsec / denom_sec,
            "null_mean_fa_time_pct": float((100.0 * fsec_tot / denom_sec).mean()),
        }
    return scopes


def hc_anchor_seed(hc_base_seed, rmode, gate_sec, method):
    cfg_name = HC_CFG_MAP[(rmode, gate_sec)]
    ci = HC_CFG_ORDER.index(cfg_name)
    mi = hc_mod.C2_METHODS.index(method)
    ji = ci * len(hc_mod.C2_METHODS) + mi + 1
    return int(hc_base_seed) + ji * 41


# ---------------- Pre-verification of ALL jobs BEFORE first Monte Carlo ----------------

def preverify_all(point_jobs, c2_jobs, n_pairs_expected):
    t0 = time.time()
    print(f"[pre-verify] Point circles: {len(point_jobs)} jobs x {n_pairs_expected} pairs ...", flush=True)
    all_point_models = []
    for pj in point_jobs:
        all_point_models.extend(pj["models"])
    # Locked point verifier checks d=0 and 8 shifts on every model in one pass per list
    chunk_lists = [pj["models"] for pj in point_jobs]
    for i, ml in enumerate(chunk_lists, 1):
        assert len(ml) == n_pairs_expected
        hp_mod.verify_dual_models(ml)
    print(f"[pre-verify OK] point {len(point_jobs)} jobs ({len(all_point_models)} circle models) verified ({time.time() - t0:.1f}s)", flush=True)

    t1 = time.time()
    rng_ver = np.random.default_rng(2026123099)
    n_c2_models = 0
    brute_pair_idx = [0, 12, 25, 38, 55, max(0, n_pairs_expected - 1)]
    brute_pair_idx = sorted({i for i in brute_pair_idx if i < n_pairs_expected})
    for ji, cj in enumerate(c2_jobs, 1):
        mods = cj["models"]
        assert len(mods) == n_pairs_expected
        for mi, m in enumerate(mods):
            fc = m["fc"]
            L = fc["L"]
            ds = np.array([0.0] + list(rng_ver.uniform(0.0, L, size=16)), dtype=np.float64)
            rl = hc_mod._score_triple_circle(fc, ds)
            rf = score_triple_fast(m["fc_fast"], ds)
            assert np.array_equal(rl[2], rf[2]), ("fast fa_ep != locked fa_ep", ji, mi, int(np.sum(rl[2] != rf[2])))
            assert np.array_equal(rl[0] > 1e-6, rf[0] > 1e-6), "pre hit bool mismatch fast vs locked"
            assert np.array_equal(rl[1] > 1e-6, rf[1] > 1e-6), "sys hit bool mismatch fast vs locked"
            for k in (0, 1, 3):
                assert np.max(np.abs(rl[k] - rf[k])) < 1e-5, ("sec diff fast vs locked", k, float(np.max(np.abs(rl[k] - rf[k]))))
            # d=0 must equal observed pair metrics
            obs = m["obs"]
            assert int(rf[2][0]) == int(obs["fa_count"])
            assert int(rf[0][0] > 1e-6) == int(obs["hit_pre"])
            assert int(rf[1][0] > 1e-6) == int(obs["hit_sys"])
            assert abs(float(rf[3][0]) - float(obs["fa_state_sec"])) < 1e-4
            n_c2_models += 1
        # Locked full brute-original unglue interval algebra check on spanning pairs per job
        for bi in brute_pair_idx:
            hc_mod.verify_triple_circle(mods[bi], n_random_shifts=3)
        if ji % 10 == 0 or ji == len(c2_jobs):
            print(f"  ... C2 pre-verified {ji}/{len(c2_jobs)} jobs ({time.time() - t1:.1f}s)", flush=True)
    print(f"[pre-MC verify ALL OK] fast==locked on {n_c2_models} C2 circle models x 17 shifts; locked brute-original also passed per job BEFORE first MC", flush=True)


# ---------------- Tie-out functions (point & C2 at th=0.5 anchors) ----------------

def tieout_point_anchor(obs_full, obs_sub, obs_ex, rand_full, rand_sub, hp_job):
    checks = [
        ("sn_pre_micro", obs_full["sn_pre_micro"], hp_job["obs_full75"]["sn_pre_micro"]),
        ("sn_sys_micro", obs_full["sn_sys_micro"], hp_job["obs_full75"]["sn_sys_micro"]),
        ("far_pooled", obs_full["far_pooled_per_h"], hp_job["obs_full75"]["far_pooled_per_h"]),
        ("duty", obs_full["gate_duty_pct_mean"], hp_job["obs_full75"]["gate_duty_pct_mean"]),
        ("sub_sn_pre", obs_sub["sn_pre_micro"], hp_job["obs_observable_subset"]["sn_pre_micro"]),
        ("ex_sn_pre", obs_ex["sn_pre_micro"], hp_job["obs_excl_chb08"]["sn_pre_micro"]),
        ("rf_null_pre", rand_full["pair"]["null_expected_hits_pre"], hp_job["random_full75"]["pair"]["null_expected_hits_pre"]),
        ("rf_p_pre", rand_full["pair"]["p_pre_upper"], hp_job["random_full75"]["pair"]["p_pre_upper"]),
        ("rp_p_pre", rand_full["patient"]["p_pre_upper"], hp_job["random_full75"]["patient"]["p_pre_upper"]),
        ("rs_p_pre", rand_sub["pair"]["p_pre_upper"], hp_job["random_observable_subset"]["pair"]["p_pre_upper"]),
    ]
    for name, a, b in checks:
        assert abs(float(a) - float(b)) < 1e-12, ("point anchor tie-out failed", name, a, b)
    assert obs_full["hit_pre"] == hp_job["obs_full75"]["hit_pre"] and obs_full["fa"] == hp_job["obs_full75"]["fa"]
    assert obs_full["hit_sys"] == hp_job["obs_full75"]["hit_sys"]


def tieout_c2_anchor(obs_full, obs_sub, rand_full, hc_job):
    for name in ("hit_pre", "hit_sys", "fa_count"):
        assert obs_full[name] == hc_job["obs_full"][name], ("c2 obs int mismatch", name, obs_full[name], hc_job["obs_full"][name])
    for name in ("sn_pre_micro", "sn_sys_micro", "far_per_h", "fa_time_pct", "pre_cov_pct_pooled", "gate_duty_pct"):
        assert abs(float(obs_full[name]) - float(hc_job["obs_full"][name])) < 1e-12, ("c2 obs float mismatch", name)
    for name in ("hit_pre", "hit_sys"):
        assert obs_sub[name] == hc_job["obs_subset"][name]
    assert abs(float(obs_sub["sn_pre_micro"]) - float(hc_job["obs_subset"]["sn_pre_micro"])) < 1e-12
    for sc in ("pair", "patient"):
        for name in ("p_pre_upper", "p_sys_upper", "null_expected_hits_pre", "null_expected_hits_sys"):
            assert abs(float(rand_full[sc][name]) - float(hc_job["random_full"][sc][name])) < 1e-12, (
                "c2 random exact mismatch (fast MC must equal locked MC on same seed)", sc, name,
                rand_full[sc][name], hc_job["random_full"][sc][name])
        assert abs(float(rand_full[sc]["null_mean_fa_time_pct"]) - float(hc_job["random_full"][sc]["null_mean_fa_time_pct"])) < 1e-6


# ---------------- Core sweep orchestration (testable on synthetic pairs) ----------------

def core_sweep(settings, thrs, pbs, probs_cache, k_p, n_p, refr_r, sph_c, n_rep, seed, prev_hp, prev_hc, do_mc=True):
    t0 = time.time()
    point_jobs = []
    c2_jobs = []
    mcfg_jobs = []  # metadata list aligned

    for (rmode, th_r, gsec) in settings:
        p_rows_m = {m: [] for m in POINT_SWEEP_METHODS}
        p_mods_m = {m: [] for m in POINT_SWEEP_METHODS}
        c_rows_m = {m: [] for m in C2_SWEEP_METHODS}
        c_mods_m = {m: [] for m in C2_SWEEP_METHODS}
        for pb in pbs:
            probs = probs_cache[pb["idx"]][rmode]
            mets, mods = hp_mod.run_gating_for_pair(pb, probs, k_p, n_p, float(th_r), refr_r, float(gsec), sph_c)
            for m in POINT_SWEEP_METHODS:
                r = dict(mets[m])
                r["p"] = pb["p"]
                r["pair_key"] = pb["pair_key"]
                p_rows_m[m].append(r)
                p_mods_m[m].append(mods[m])

            cmets, cmods = hc_mod.build_pair_c2_entries(pb, probs, k_p, n_p, float(th_r), refr_r, float(gsec))
            for m in C2_SWEEP_METHODS:
                r = dict(cmets[m])
                r["p"] = pb["p"]
                c_rows_m[m].append(r)
                cm = dict(cmods[m])
                cm["fc_fast"] = prep_triple_fast(cm["fc"])
                c_mods_m[m].append(cm)

        for m in POINT_SWEEP_METHODS:
            point_jobs.append({"rmode": rmode, "thr": float(th_r), "gate_sec": float(gsec), "method": m,
                               "rows": p_rows_m[m], "models": p_mods_m[m]})
        for m in C2_SWEEP_METHODS:
            c2_jobs.append({"rmode": rmode, "thr": float(th_r), "gate_sec": float(gsec), "method": m,
                            "rows": c_rows_m[m], "models": c_mods_m[m]})

    # ALL pre-verification before ANY Monte Carlo draw
    preverify_all(point_jobs, c2_jobs, len(pbs))

    # Deterministic observed summaries for every job
    for pj in point_jobs:
        pj["obs_full"] = hp_mod.summarize_users(pj["rows"])
        sub_ok = [bool(m["observable"]) for m in pj["models"]]
        pj["sub_mask"] = sub_ok
        pj["obs_sub"] = hp_mod.summarize_users([r for r, ok in zip(pj["rows"], sub_ok) if ok])
        pj["obs_ex"] = hp_mod.summarize_users([r for r in pj["rows"] if r["p"] != "chb08"])
    for cj in c2_jobs:
        cj["obs_full"] = hc_mod.summarize_c2(cj["rows"])
        sub_ok = [bool(m["observable"]) for m in cj["models"]]
        cj["obs_sub"] = hc_mod.summarize_c2([r for r, ok in zip(cj["rows"], sub_ok) if ok])

    # Anchor tie-out (must pass BEFORE any new MC if strict anchors; run immediately to fail fast)
    hp_lookup = {(j["config"], j["method"]): j for j in (prev_hp["jobs"] if prev_hp else [])}
    hc_lookup = {(j["config"], j["method"]): j for j in (prev_hc["jobs"] if prev_hc else [])}
    hp_n_rep = int(prev_hp["n_rep"]) if prev_hp else n_rep
    hc_n_rep = int(prev_hc["n_rep"]) if prev_hc else n_rep
    hc_base_seed = int(prev_hc["seed"]) if prev_hc else 20261231

    n_point_tieout = 0
    n_c2_tieout = 0
    for pj in point_jobs:
        cfg_name = HP_CFG_MAP.get((pj["rmode"], pj["gate_sec"]))
        key = (cfg_name, pj["method"]) if cfg_name else None
        if pj["thr"] == 0.5 and prev_hp is not None and key in hp_lookup:
            hp_job = hp_lookup[key]
            assert int(hp_job["obs_full75"]["pairs"]) == len(pbs)
            # Run anchor random with HP's exact seed and n_rep to compare random null/p bit-exact
            rf_a = hp_mod.run_dual_random(pj["models"], hp_n_rep, int(hp_job["seed"]))
            sub_models = [m for m, ok in zip(pj["models"], pj["sub_mask"]) if ok]
            rs_a = hp_mod.run_dual_random(sub_models, hp_n_rep, int(hp_job["seed"]) + 1000003)
            tieout_point_anchor(pj["obs_full"], pj["obs_sub"], pj["obs_ex"], rf_a, rs_a, hp_job)
            pj["anchor_rand_full"] = rf_a
            pj["anchor_rand_sub"] = rs_a
            pj["is_tieout_anchor"] = True
            n_point_tieout += 1
        else:
            pj["is_tieout_anchor"] = False

    for cj in c2_jobs:
        cfg_name = HC_CFG_MAP.get((cj["rmode"], cj["gate_sec"]))
        key = (cfg_name, cj["method"]) if cfg_name else None
        if cj["thr"] == 0.5 and prev_hc is not None and key in hc_lookup:
            hc_job = hc_lookup[key]
            assert int(hc_job["obs_full"]["pairs"]) == len(pbs)
            seed_hc = hc_anchor_seed(hc_base_seed, cj["rmode"], cj["gate_sec"], cj["method"])
            rc_a = run_c2_dual_random_fast(cj["models"], hc_n_rep, seed_hc)
            tieout_c2_anchor(cj["obs_full"], cj["obs_sub"], rc_a, hc_job)
            cj["anchor_rand_full"] = rc_a
            cj["is_tieout_anchor"] = True
            n_c2_tieout += 1
        else:
            cj["is_tieout_anchor"] = False

    print(f"[anchor tie-out OK] point anchor jobs={n_point_tieout} (obs & random p/null tied bit-exact to HP); C2 anchor jobs={n_c2_tieout} (obs tied & fast MC random p/hits tied exact to HC)", flush=True)

    # Main MC for non-anchor jobs (and attach anchor random where applicable)
    point_out_rows = []
    if do_mc:
        t_mc = time.time()
        for ji, pj in enumerate(point_jobs, 1):
            if pj["is_tieout_anchor"] and n_rep == hp_n_rep:
                scopes = pj["anchor_rand_full"]
                sub_scopes = pj["anchor_rand_sub"]
            else:
                seed_j = int(seed) + ji * 137
                scopes = hp_mod.run_dual_random(pj["models"], n_rep, seed_j)
                sub_models = [m for m, ok in zip(pj["models"], pj["sub_mask"]) if ok]
                sub_scopes = hp_mod.run_dual_random(sub_models, n_rep, seed_j + 1000003) if pj["method"] == "Strategy_B" else None
            point_out_rows.append(build_point_row(pj, scopes, sub_scopes, len(pbs)))
            if ji % 20 == 0 or ji == len(point_jobs):
                print(f"  ... point MC {ji}/{len(point_jobs)} ({time.time() - t_mc:.1f}s)", flush=True)
    else:
        for pj in point_jobs:
            point_out_rows.append(build_point_row(pj, None, None, len(pbs)))

    c2_out_rows = []
    if do_mc:
        t_mc = time.time()
        for ji, cj in enumerate(c2_jobs, 1):
            if cj["is_tieout_anchor"] and n_rep == hc_n_rep:
                scopes = cj["anchor_rand_full"]
            else:
                seed_j = int(seed) + 500000 + ji * 139
                scopes = run_c2_dual_random_fast(cj["models"], n_rep, seed_j)
            c2_out_rows.append(build_c2_row(cj, scopes))
            if ji % 10 == 0 or ji == len(c2_jobs):
                print(f"  ... C2 MC {ji}/{len(c2_jobs)} ({time.time() - t_mc:.1f}s)", flush=True)
    else:
        for cj in c2_jobs:
            c2_out_rows.append(build_c2_row(cj, None))

    return {
        "point_rows": point_out_rows, "c2_rows": c2_out_rows,
        "n_point_tieout": n_point_tieout, "n_c2_tieout": n_c2_tieout,
        "elapsed_sec": time.time() - t0,
    }


def build_point_row(pj, scopes, sub_scopes, n_pairs):
    o = pj["obs_full"]
    osb = pj["obs_sub"]
    rf = scopes["pair"] if scopes else None
    rp = scopes["patient"] if scopes else None
    sf = sub_scopes["pair"] if sub_scopes else None
    sp = sub_scopes["patient"] if sub_scopes else None
    p_sig = bool(rf and float(rf["p_pre_upper"]) < 0.05 and float(rp["p_pre_upper"]) < 0.05)
    return {
        "method": pj["method"], "rmode": pj["rmode"], "thr_r": pj["thr"], "gate_sec": pj["gate_sec"],
        "gate_min": pj["gate_sec"] / 60.0, "is_th05_anchor": int(pj["is_tieout_anchor"]),
        "pairs": n_pairs, "hit_pre": o["hit_pre"], "sn_pre_micro": o["sn_pre_micro"], "sn_pre_macro": o["sn_pre_patient_macro"],
        "hit_sys": o["hit_sys"], "sn_sys_micro": o["sn_sys_micro"], "sn_sys_macro": o["sn_sys_patient_macro"],
        "fa": o["fa"], "far_per_h": o["far_pooled_per_h"], "far_macro": o["far_patient_macro_per_h"],
        "gate_duty_pct": o["gate_duty_pct_mean"], "lead_pre_min": o["lead_pre_min_mean"], "ictal_lat_s": o["ictal_lat_sec_mean"],
        "sub_n": osb["pairs"], "sub_sn_pre": osb["sn_pre_micro"], "sub_sn_sys": osb["sn_sys_micro"],
        "null_pre_h": rf["null_expected_hits_pre"] if rf else None,
        "null_pre_sn": rf["null_expected_sn_pre_micro"] if rf else None,
        "p_pre_pair": rf["p_pre_upper"] if rf else None, "p_pre_pair_fmt": rf["p_pre_formatted"] if rf else None,
        "p_pre_pat": rp["p_pre_upper"] if rp else None, "p_pre_pat_fmt": rp["p_pre_formatted"] if rp else None,
        "p_sys_pair_fmt": rf["p_sys_formatted"] if rf else None, "p_sys_pat_fmt": rp["p_sys_formatted"] if rp else None,
        "null_far_per_h": rf["null_mean_far_per_h"] if rf else None,
        "pre_double_sig": int(p_sig),
        "sub_p_pre_pair_fmt": sf["p_pre_formatted"] if sf else None,
        "sub_p_pre_pat_fmt": sp["p_pre_formatted"] if sp else None,
    }


def build_c2_row(cj, scopes):
    o = cj["obs_full"]
    osb = cj["obs_sub"]
    rf = scopes["pair"] if scopes else None
    rp = scopes["patient"] if scopes else None
    p_sig = bool(rf and float(rf["p_pre_upper"]) < 0.05 and float(rp["p_pre_upper"]) < 0.05)
    return {
        "method": cj["method"], "rmode": cj["rmode"], "thr_r": cj["thr"], "gate_sec": cj["gate_sec"],
        "gate_min": cj["gate_sec"] / 60.0, "is_th05_anchor": int(cj["is_tieout_anchor"]),
        "pairs": o["pairs"], "hit_pre": o["hit_pre"], "c2_pre_micro": o["sn_pre_micro"], "c2_pre_macro": o["sn_pre_macro"],
        "hit_sys": o["hit_sys"], "c2_sys_micro": o["sn_sys_micro"], "c2_sys_macro": o["sn_sys_macro"],
        "fa_count": o["fa_count"], "far_per_h": o["far_per_h"], "far_macro": o["far_macro"],
        "fa_time_pct": o["fa_time_pct"], "pre_cov_pct": o["pre_cov_pct_pooled"], "sys_cov_pct": o["sys_cov_pct_pooled"],
        "gate_duty_pct": o["gate_duty_pct"],
        "sub_n": osb["pairs"], "sub_c2_pre": osb["sn_pre_micro"],
        "null_pre_h": rf["null_expected_hits_pre"] if rf else None,
        "null_pre_sn": rf["null_expected_sn_pre_micro"] if rf else None,
        "null_fa_time_pct": rf["null_mean_fa_time_pct"] if rf else None,
        "p_pre_pair": rf["p_pre_upper"] if rf else None, "p_pre_pair_fmt": rf["p_pre_formatted"] if rf else None,
        "p_pre_pat": rp["p_pre_upper"] if rp else None, "p_pre_pat_fmt": rp["p_pre_formatted"] if rp else None,
        "p_sys_pair_fmt": rf["p_sys_formatted"] if rf else None, "p_sys_pat_fmt": rp["p_sys_formatted"] if rp else None,
        "pre_double_sig": int(p_sig),
    }


# ---------------- Pretty stdout tables ----------------

def _ew(s):
    return sum(2 if unicodedata.east_asian_width(ch) in ("W", "F") else 1 for ch in str(s))


def _pad(s, w):
    s = str(s)
    return s + " " * max(0, w - _ew(s))


def print_table(title, headers, rows):
    print(f"\n=== {title} ===", flush=True)
    sr = [[str(x) for x in r] for r in rows]
    widths = [max([_ew(h)] + [_ew(r[j]) for r in sr]) for j, h in enumerate(headers)]
    print(" | ".join(_pad(h, widths[j]) for j, h in enumerate(headers)), flush=True)
    print("-+-".join("-" * w for w in widths), flush=True)
    for r in sr:
        print(" | ".join(_pad(r[j], widths[j]) for j in range(len(headers))), flush=True)


def print_sweep_summary(out, modes, thrs, prev_hp, prev_hc):
    prow = {(r["method"], r["rmode"], round(r["thr_r"], 4), float(r["gate_sec"])): r for r in out["point_rows"]}
    crow = {(r["method"], r["rmode"], round(r["thr_r"], 4), float(r["gate_sec"])): r for r in out["c2_rows"]}

    print(f"\n[anchors] 点口径 th=0.5 对账通过 {out['n_point_tieout']} 个 job（观测+随机 p/期望逐位等于上一轮 HP）；"
          f"C2 th=0.5 对账通过 {out['n_c2_tieout']} 个 job（观测一致，快速 MC 随机 p/命中期望与锁定 HC 完全一致）。", flush=True)

    for method, label in (("Strategy_B", "策略 B（PD 确认后报警）"), ("Strategy_A", "策略 A（门控起点即时报警）")):
        for rmode in modes:
            print_table(f"点口径 {label} · 第一级 {rmode} · Sn_pre（微，* = pair 与 patient 随机 p 均 <0.05）",
                        ["第一级阈值 thr_r"] + [f"G={int(g/60)}min" for g in G_SECS],
                        [[f"{th:.2f}"] + [
                            (f"{100*prow[(method, rmode, round(th,4), g)]['sn_pre_micro']:.2f}%"
                             + ("*" if prow[(method, rmode, round(th,4), g)]["pre_double_sig"] else "")
                             + (f" (p {prow[(method, rmode, round(th,4), g)]['p_pre_pair_fmt']}/{prow[(method, rmode, round(th,4), g)]['p_pre_pat_fmt']})" if abs(th - 0.5) < 1e-9 else ""))
                            for g in G_SECS] for th in thrs])

    # Strategy B point detailed table with FAR, duty, p (compact)
    for rmode in modes:
        rows = []
        for th in thrs:
            for g in G_SECS:
                r = prow[("Strategy_B", rmode, round(th, 4), g)]
                rows.append([f"{th:.2f}", f"G{int(g/60)}", f"{100*r['sn_pre_micro']:.2f}% ({r['hit_pre']})",
                             f"{r['p_pre_pair_fmt']}/{r['p_pre_pat_fmt']}", f"{100*r['sn_sys_micro']:.2f}%",
                             f"{r['far_per_h']:.2f}", f"{r['gate_duty_pct']:.1f}%"])
        print_table(f"策略 B 点口径完整权衡（{rmode}，全 75 对）",
                    ["thr", "G", "Sn_pre(命中)", "p_pre(pair/pat)", "Sn_sys", "FA/h", "门控占空"], rows)

    for rmode in modes:
        rows = []
        for th in thrs:
            for g in G_SECS:
                r = crow[("Strategy_B_C2", rmode, round(th, 4), g)]
                rows.append([f"{th:.2f}", f"G{int(g/60)}", f"{100*r['c2_pre_micro']:.2f}% ({r['hit_pre']})",
                             f"{r['p_pre_pair_fmt']}/{r['p_pre_pat_fmt']}", f"{100*r['c2_sys_micro']:.2f}%",
                             f"{r['far_per_h']:.2f}", f"{r['fa_time_pct']:.2f}% (随{r['null_fa_time_pct']:.1f}%)", f"{r['gate_duty_pct']:.1f}%"])
        print_table(f"策略 B C2 口径完整权衡（{rmode}，全 75 对；亮灯括号内为该阈下随机亮灯均值）",
                    ["thr", "G", "C2_pre(命中)", "p_pre(pair/pat)", "C2_sys", "FA段/h", "误报亮灯%(随机)", "门控占空"], rows)

    # Strategy A compact C2_pre / point Sn_pre summary
    arows = []
    for rmode in modes:
        for th in thrs:
            vals = []
            for g in G_SECS:
                r = prow[("Strategy_A", rmode, round(th, 4), g)]
                vals.append(f"{100*r['sn_pre_micro']:.1f}%{'*' if r['pre_double_sig'] else ''}")
            arows.append([rmode, f"{th:.2f}"] + vals)
    print_table("策略 A 点口径 Sn_pre 对照（* = 双尺度随机 p<0.05）",
                ["第一级模式", "thr_r"] + [f"G{int(g/60)}" for g in G_SECS], arows)

    # Post-hoc best summary for Strategy B (explicitly labeled post-hoc)
    brows = []
    for rmode in modes:
        for g in G_SECS:
            cand = [prow[("Strategy_B", rmode, round(th, 4), g)] for th in thrs]
            bp = max(cand, key=lambda r: (r["sn_pre_micro"], -r["far_per_h"]))
            sig_cand = [r for r in cand if r["pre_double_sig"]]
            bsig = max(sig_cand, key=lambda r: (r["sn_pre_micro"], -r["far_per_h"])) if sig_cand else None
            anchor = [r for r in cand if abs(r["thr_r"] - 0.5) < 1e-9][0]
            brows.append([rmode, f"G{int(g/60)}",
                          f"{100*anchor['sn_pre_micro']:.2f}% (p {anchor['p_pre_pair_fmt']}/{anchor['p_pre_pat_fmt']}, FA {anchor['far_per_h']:.2f})",
                          f"{100*bp['sn_pre_micro']:.2f}% @thr{bp['thr_r']:.2f} (p {bp['p_pre_pair_fmt']}/{bp['p_pre_pat_fmt']}, FA {bp['far_per_h']:.2f}, 占空 {bp['gate_duty_pct']:.1f}%)",
                          (f"{100*bsig['sn_pre_micro']:.2f}% @thr{bsig['thr_r']:.2f} (FA {bsig['far_per_h']:.2f})" if bsig else "无")])
    print_table("策略 B 点口径：th=0.5 锚点 vs 0.1–0.5 网格事后最高点（事后扫描对照，非预注册）",
                ["模式", "G", "th=0.50 锚点 Sn_pre", "网格内最高 Sn_pre（事后）", "双显著最高 Sn_pre（事后）"], brows)

    # References from previous verified summaries (fixed 0.5, not swept)
    if prev_hp:
        ref = next(j for j in prev_hp["jobs"] if j["config"] == "causal_MMCD_G1800s_MAIN" and j["method"] == "PD_det_alone")
        o, rf, rp = ref["obs_full75"], ref["random_full75"]["pair"], ref["random_full75"]["patient"]
        print(f"\n固定参照（不随第一级门控阈值改变）PDNet 检测单独常开：点口径 Sn_pre {100*o['sn_pre_micro']:.2f}%"
              f"（随机期望 {100*rf['null_expected_sn_pre_micro']:.2f}%，p_pre {rf['p_pre_formatted']}/{rp['p_pre_formatted']}），"
              f"Sn_sys {100*o['sn_sys_micro']:.2f}%，FAR {o['far_pooled_per_h']:.2f}/h，占空 100%。", flush=True)


# ---------------- IO helpers ----------------

def write_csv_strict(path, rows):
    fields = list(rows[0].keys())
    fset = set(fields)
    for i, r in enumerate(rows):
        assert set(r.keys()) == fset, ("inconsistent CSV keys", path.name, i)
    write_csv(path, fields, rows)
    return path


def write_outputs(out_dir, res, modes, thrs, do_mc, run_meta):
    out_dir = Path(out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    files = [
        write_csv_strict(out_dir / "point_strategy_sweep.csv", res["point_rows"]),
        write_csv_strict(out_dir / "c2_strategy_sweep.csv", res["c2_rows"]),
    ]
    summary_obj = {
        "created_by": Path(__file__).name, "run_meta": run_meta, "modes": modes, "thrs": thrs,
        "do_mc": do_mc, "n_point_tieout": res["n_point_tieout"], "n_c2_tieout": res["n_c2_tieout"],
        "point_rows": res["point_rows"], "c2_rows": res["c2_rows"],
        "caveat": "Thresholds below 0.5 are post-hoc grid scan points; pre-registered main threshold is fixed 0.5. MC for anchor jobs at n_rep equal to previous runs uses previous exact seeds.",
    }
    pj = out_dir / "hetero_stage1_thr_scan_summary.json"
    atomic_write_json(pj, summary_obj); files.append(pj)
    readme = (
        "异构“预测+检测”第一级门控阈值扫描说明（纯 CPU、只读已保存概率、不重训、严格零泄漏 75 对）。\n"
        "- 第一级门控触发阈值 thr_r 作用于 RepNet k-of-n（k=8, n=10）概率阈值；门控仍由原始 k-of-n 段首时刻在公共域 M 内开启 [t, t+G]。\n"
        "- 第二级 PD 检测参数完全不变：argmax_ictal（prob_threshold 参数在该模式下不参与）、event_gap=2s、refractory=30s。\n"
        "- 默认扫描两种严格因果第一级概率模式 mmcd_causal_mc（因果 MMCD）与 base_eval（未聚合单次前向）；mmcd_paper_mc（非因果块 MMCD）仅在显式 --include-paper-mc 时加入且标注非因果。\n"
        "- th=0.5 锚点与上一轮 hetero_clean_summary.json 及 hetero_c2_summary.json 做硬对账：点口径观测与随机期望/p 完全一致；C2 观测一致且快速向量化 MC 的随机命中期望与 p 和锁定版本完全一致。\n"
        "- 统计纪律：0.1–0.5 中低于 0.5 的阈值点属于阈值扫描探索点，不能替代预注册固定 0.5 主结果；引用任何最高 Sn_pre 时必须同时看随机 p、FAR/误报亮灯占比与门控占空比。\n"
    )
    pr = out_dir / "README_THR_SCAN.txt"
    atomic_write_text(pr, readme); files.append(pr)
    zp = out_dir / "hetero_stage1_thr_scan_review.zip"
    make_zip(zp, files)
    dst = publish_review(zp)
    print(f"[zip OK] {zp}", flush=True)
    print(f"[review published] {dst}", flush=True)
    return dst


def load_prev_jsons(args):
    prev_hp_p = Path(args.prev_point_json).expanduser()
    prev_hc_p = Path(args.prev_c2_json).expanduser()
    prev_hp = json.loads(prev_hp_p.read_text(encoding="utf-8")) if prev_hp_p.is_file() else None
    prev_hc = json.loads(prev_hc_p.read_text(encoding="utf-8")) if prev_hc_p.is_file() else None
    if not args.allow_missing_prev and (prev_hp is None or prev_hc is None):
        raise SystemExit(f"上一轮汇总 JSON 未找到（正式锚点硬对账必需）：{prev_hp_p} / {prev_hc_p}。确认路径或显式 --allow-missing-prev 跳过对账。")
    return prev_hp, prev_hc


def run_formal(args):
    out_dir = Path(args.out).expanduser().resolve()
    if out_dir.exists() and any(out_dir.iterdir()):
        raise SystemExit(f"输出目录已存在且非空，拒绝覆盖：{out_dir}。请换全新 --out 路径。")
    thrs = sorted({round(float(x), 4) for x in args.thrs.split(",") if x.strip()})
    assert thrs and all(0.0 < t <= 1.0 for t in thrs), thrs
    if not args.allow_missing_prev:
        assert 0.5 in thrs, "正式锚点硬对账要求扫描阈值中包含 0.5（例如 --thrs 0.1,0.2,0.3,0.4,0.5）。"
    modes = list(STRICT_CAUSAL_MODES)
    if args.include_paper_mc:
        modes.append("mmcd_paper_mc")

    prev_hp, prev_hc = load_prev_jsons(args)

    rep_run, pd_run = Path(args.rep_run_dir).expanduser(), Path(args.pd_run_dir).expanduser()
    rs = json.loads((rep_run / "summary.json").read_text(encoding="utf-8"))
    ps = json.loads((pd_run / "summary.json").read_text(encoding="utf-8"))
    assert int(rs["total_folds"]) == 100 and not rs["allow_partial"]
    assert int(ps["total_folds"]) == 98 and not ps["allow_partial_pilot_flag"]
    rep_pats = list(rs["patients_requested"])
    pd_pats = sorted({str(json.loads(f.read_text(encoding="utf-8"))["patient"]) for f in (pd_run / "folds").glob("*.json")})
    common_pats = sorted(set(rep_pats) & set(pd_pats))
    assert len(common_pats) == 17, common_pats

    lc = rs["label_config"]
    sph_c, sop_c = float(lc["sph_sec"]), float(lc["sop_sec"])
    k_p, n_p = int(rs["k_of_n"][0]), int(rs["k_of_n"][1])
    refr_r, mmcd_d = float(rs["refractory_sec"]), int(rs["mmcd_D"])

    print(f"[phase 1] pairing strict zero-leakage folds and loading streams (modes={modes}, thrs={thrs})...", flush=True)
    rep_idx = hp_mod.load_fold_index(rep_run, "rep", rep_pats, int(rs["total_folds"]))
    pd_idx = hp_mod.load_fold_index(pd_run, "pd", pd_pats, int(ps["total_folds"]))
    rep_metas = {p: load_clean_cache_meta(Path(args.rep_cache).expanduser() / p) for p in rep_pats}
    pd_metas = {p: load_clean_cache_meta(Path(args.pd_cache).expanduser() / p) for p in pd_pats}
    pairs_info = hp_mod.find_strict_pairs(rep_idx, pd_idx, rep_metas, pd_metas, common_pats)
    assert len(pairs_info) == 75, len(pairs_info)
    got_pp = {}
    for m in pairs_info:
        got_pp[m["p"]] = got_pp.get(m["p"], 0) + 1
    assert got_pp == hp_mod.AUDIT_EXPECT_PAIRS_PER_PATIENT

    pbs, probs_cache = [], {}
    for i, pi in enumerate(pairs_info):
        rst = hp_mod._load_rep_stream(pi["rep_npz"])
        pst = hp_mod._load_pd_stream(pi["pd_npz"])
        assert rst["win"] == rst["step"] and abs(pst["step_sec"] - 2.0) < 1e-6
        pb = hp_mod.build_pair_base(pi, rst, pst, rep_metas[pi["p"]], pd_metas[pi["p"]], sph_c, sop_c)
        pb["idx"] = i
        pbs.append(pb)
        pc = {
            "mmcd_causal_mc": apply_mmcd(rst["pred_mc1"], rst["seg"], D=mmcd_d, causal=True),
            "base_eval": rst["pred_eval"],
        }
        if args.include_paper_mc:
            pc["mmcd_paper_mc"] = apply_mmcd(rst["pred_mc1"], rst["seg"], D=mmcd_d, causal=False)
        probs_cache[i] = pc

    settings = [(rmode, th, gsec) for rmode in modes for th in thrs for gsec in G_SECS]
    print(f"[phase 2] {len(settings)} settings x {len(pbs)} pairs; full75 B={args.n_rep} random MC ...", flush=True)
    res = core_sweep(settings, thrs, pbs, probs_cache, k_p, n_p, refr_r, sph_c,
                     n_rep=args.n_rep, seed=args.seed, prev_hp=prev_hp, prev_hc=prev_hc, do_mc=not args.skip_random)
    print_sweep_summary(res, modes, thrs, prev_hp, prev_hc)
    write_outputs(out_dir, res, modes, thrs, not args.skip_random, {
        "rep_run_dir": str(rep_run), "pd_run_dir": str(pd_run),
        "n_strict_pairs": len(pbs), "n_common_patients": len(common_pats),
        "pd_detection_params": "argmax_ictal, event_gap=2.0, refractory=30.0 (prob_threshold param ignored in argmax_ictal mode)",
        "stage1_k_of_n": [k_p, n_p], "modes": modes, "n_rep": args.n_rep,
        "pinned_module_sha256": PINNED, "elapsed_sec_total": res["elapsed_sec"],
    })
    print(f"HETERO STAGE1 THR SCAN DONE ({res['elapsed_sec']:.1f}s)", flush=True)


# ---------------- Self-test (synthetic data, fast, isolated) ----------------

def _self_test():
    # 1) Fast C2 scorer vs locked _score_triple_circle across diverse geometries and 2,000+ shifts
    rng = np.random.default_rng(4242)
    from fix_common_20261229 import intersect_intervals
    total_shifts = 0
    for trial in range(12):
        dom = [(0.0, 7000.0), (7200.0, 14000.0), (14300.0, 21600.0)]
        t_pre = [(300.0, 1200.0), (8000.0, 9200.0), (15000.0, 15800.0)]
        t_sys = [(300.0, 1800.0), (8000.0, 9800.0), (15000.0, 16400.0)]
        fd = [(2500.0, 6000.0), (10500.0, 13500.0), (17000.0, 20500.0), (7300.0, 7900.0)]
        S_iv = []
        for _ in range(int(rng.integers(0, 35))):
            a = float(rng.uniform(-100, 21500))
            b = a + float(rng.choice([0.5, 2.0, 60.0, 500.0, 2500.0]))
            S_iv.append((a, b))
        S_iv = intersect_intervals(S_iv, dom)
        fc = hc_mod._build_triple_circle(dom, t_pre, t_sys, fd, S_iv)
        g = prep_triple_fast(fc)
        ds = np.concatenate([[0.0, 1e-7, fc["L"] - 1e-7], rng.uniform(0.0, fc["L"], size=300)])
        r0 = hc_mod._score_triple_circle(fc, ds)
        r1 = score_triple_fast(g, ds)
        assert np.array_equal(r0[2], r1[2]), (trial, np.sum(r0[2] != r1[2]))
        assert np.array_equal(r0[0] > 1e-6, r1[0] > 1e-6)
        assert np.array_equal(r0[1] > 1e-6, r1[1] > 1e-6)
        for k in (0, 1, 3):
            assert np.max(np.abs(r0[k] - r1[k])) < 1e-5
        total_shifts += len(ds)
    print(f"[self-test 1 OK] fast C2 scorer exact match vs locked over {total_shifts} shifts across 12 geometries", flush=True)

    # 2) run_c2_dual_random_fast vs locked run_c2_dual_random exact p/hit match on same seed
    models_syn = []
    for pi, p in enumerate(("chbA", "chbB", "chbC")):
        for k in range(2):
            dom = [(0.0, 4000.0)]
            t_pre = [(200.0, 900.0)]
            t_sys = [(200.0, 1100.0)]
            fd = [(1200.0, 3600.0)]
            S_iv = intersect_intervals([(float(x), float(x) + 50.0) for x in rng.uniform(0, 3900, size=12)], dom)
            fc = hc_mod._build_triple_circle(dom, t_pre, t_sys, fd, S_iv)
            m = hc_mod.score_c2_pair(S_iv, dom, t_pre, t_sys, fd, 40.0)
            m["p"] = p
            m["pair_key"] = f"{p}_{k}"
            mm = {"p": p, "pair_key": f"{p}_{k}", "fc": fc, "obs": m, "S_iv": S_iv, "observable": True}
            mm["fc_fast"] = prep_triple_fast(fc)
            models_syn.append(mm)
    for m in models_syn:
        hc_mod.verify_triple_circle(m, n_random_shifts=4)
    sc_lock = hc_mod.run_c2_dual_random(models_syn, 200, 98765)
    sc_fast = run_c2_dual_random_fast(models_syn, 200, 98765)
    for sc in ("pair", "patient"):
        for key in ("p_pre_upper", "p_sys_upper", "null_expected_hits_pre", "null_expected_hits_sys", "null_mean_fa"):
            assert abs(sc_lock[sc][key] - sc_fast[sc][key]) < 1e-12, (sc, key, sc_lock[sc][key], sc_fast[sc][key])
    print("[self-test 2 OK] fast C2 MC identical p-values, expected hits, and FA means to locked run_c2_dual_random", flush=True)

    # 3) Small synthetic sweep core end-to-end (uses locked point & C2 pair functions on synthetic pair contexts)
    pbs_syn, pc_syn = [], {}
    for i in range(6):
        p = "chbA" if i < 3 else "chbB"
        n = 4000
        times_R = (np.arange(n) + 1) * 15.0
        times_P = (np.arange(30000) + 1) * 2.0
        seg_R = np.zeros(n, dtype=np.int64)
        seg_P = np.zeros(len(times_P), dtype=np.int64)
        st_R = {"times": times_R, "seg": seg_R, "step": 15.0, "win": 15.0}
        st_P = {"times": times_P, "seg": seg_P, "step_sec": 2.0}
        s = 2000.0 + i * 1.0  # all pairs independent streams so same relative onset fine
        e = s + 120.0
        M = [(100.0, 5000.0)]
        fd = [(0.0, 0.0)]
        # false domain = M minus [s-2100, e] of this seizure (single isolated event stream)
        from fix_common_20261229 import subtract_intervals, interval_hours, merge_intervals
        fd = subtract_intervals(M, [(s - 2100.0, e)])
        pb = {
            "p": p, "pair_key": f"{p}_r{i:03d}_p{i:03d}", "idx": i,
            "onset": s, "end": e, "M": M, "t_pre": [(s - 2100.0, s - 300.0)], "t_sys": [(s - 2100.0, e)],
            "false_domain": fd, "rep_st": st_R, "pd_st": st_P, "step_P": 2.0, "eff_event_gap": 2.0,
            "M_hours": interval_hours(M), "fa_hours": interval_hours(fd),
            "pre_mon_h": 0.5, "sys_mon_h": 0.6,
        }
        pbs_syn.append(pb)
        pr = np.full(n, 0.05, dtype=np.float64)
        pr[(times_R > s - 1800) & (times_R < s - 400)] = 0.7
        det = np.tile(np.array([0.9, 0.01, 0.01, 0.01, 0.01, 0.01, 0.01, 0.01, 0.01, 0.01, 0.05]), (len(times_P), 1))
        det[(times_P > s - 100) & (times_P < s + 80), :] = 0.02
        det[(times_P > s - 100) & (times_P < s + 80), 5] = 0.9
        st_P["det"] = det
        pc_syn[i] = {"mmcd_causal_mc": pr, "base_eval": pr}

    settings_syn = [("mmcd_causal_mc", 0.5, 1800.0), ("base_eval", 0.2, 1800.0), ("base_eval", 0.5, 900.0)]
    out_syn = core_sweep(settings_syn, [0.2, 0.5], pbs_syn, pc_syn, 8, 10, 1800.0, 300.0,
                         n_rep=50, seed=123, prev_hp=None, prev_hc=None, do_mc=True)
    assert len(out_syn["point_rows"]) == 3 * 2 and len(out_syn["c2_rows"]) == 3 * 2
    with isolated_review_env():
        import tempfile
        with tempfile.TemporaryDirectory() as td:
            dst = write_outputs(Path(td) / "out", out_syn, ["mmcd_causal_mc", "base_eval"], [0.2, 0.5], True, {"self_test": True})
            import zipfile
            with zipfile.ZipFile(dst) as zf:
                assert zf.testzip() is None and len(zf.namelist()) == 4
    # 4) Anchor tie-out functions positive & negative tests
    of = {"sn_pre_micro": 0.5, "sn_sys_micro": 0.6, "far_pooled_per_h": 4.0, "gate_duty_pct_mean": 40.0,
          "hit_pre": 30, "hit_sys": 36, "fa": 800}
    osb = {"sn_pre_micro": 0.52}
    oex = {"sn_pre_micro": 0.48}
    rf = {"pair": {"null_expected_hits_pre": 25.0, "p_pre_upper": 0.01}, "patient": {"p_pre_upper": 0.02}}
    rs = {"pair": {"p_pre_upper": 0.03}}
    hpj = {"obs_full75": dict(of), "obs_observable_subset": dict(osb), "obs_excl_chb08": dict(oex),
           "random_full75": {"pair": {"null_expected_hits_pre": 25.0, "p_pre_upper": 0.01}, "patient": {"p_pre_upper": 0.02}},
           "random_observable_subset": {"pair": {"p_pre_upper": 0.03}}}
    tieout_point_anchor(of, osb, oex, rf, rs, hpj)
    hpj_bad = json.loads(json.dumps(hpj))
    hpj_bad["random_full75"]["patient"]["p_pre_upper"] = 0.05
    raised = False
    try:
        tieout_point_anchor(of, osb, oex, rf, rs, hpj_bad)
    except AssertionError:
        raised = True
    assert raised, "point tie-out failed to catch altered random p"

    c_of = {"hit_pre": 40, "hit_sys": 50, "fa_count": 900, "sn_pre_micro": 40/75, "sn_sys_micro": 50/75,
            "far_per_h": 4.1, "fa_time_pct": 8.3, "pre_cov_pct_pooled": 18.5, "gate_duty_pct": 40.1}
    c_os = {"hit_pre": 40, "hit_sys": 49, "sn_pre_micro": 40/73}
    c_rf = {"pair": {"p_pre_upper": 0.01, "p_sys_upper": 0.001, "null_expected_hits_pre": 30.0, "null_expected_hits_sys": 35.0, "null_mean_fa_time_pct": 10.0},
            "patient": {"p_pre_upper": 0.02, "p_sys_upper": 0.002, "null_expected_hits_pre": 30.1, "null_expected_hits_sys": 35.1, "null_mean_fa_time_pct": 10.1}}
    hcj = {"obs_full": dict(c_of), "obs_subset": dict(c_os), "random_full": json.loads(json.dumps(c_rf))}
    tieout_c2_anchor(c_of, c_os, c_rf, hcj)
    hcj_bad = json.loads(json.dumps(hcj))
    hcj_bad["random_full"]["pair"]["null_expected_hits_pre"] += 1.0
    raised = False
    try:
        tieout_c2_anchor(c_of, c_os, c_rf, hcj_bad)
    except AssertionError:
        raised = True
    assert raised, "c2 tie-out failed to catch altered null hit count"
    print("[self-test 4 OK] anchor tie-out positive & negative tests passed", flush=True)
    print("SELF-TEST HETERO STAGE1 THR SCAN ALL PASSED", flush=True)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--rep-run-dir", default=str(Path.home() / "simulation" / "epilepsy_fix_20261229" / "repnet_r1_loso" / "main_v4"))
    ap.add_argument("--pd-run-dir", default=str(Path.home() / "simulation" / "epilepsy_fix_20261229" / "p05_pdnet" / "main_classbal_eq9"))
    ap.add_argument("--rep-cache", default=str(Path.home() / "simulation" / "epilepsy_fix_20261229" / "p07_data" / "cache" / "repnet"))
    ap.add_argument("--pd-cache", default=str(Path.home() / "simulation" / "epilepsy_fix_20261229" / "p07_data" / "cache" / "pdnet"))
    ap.add_argument("--prev-point-json", default=str(Path.home() / "simulation" / "epilepsy_fix_20261229" / "hetero_clean_eval_20261230" / "hetero_clean_summary.json"))
    ap.add_argument("--prev-c2-json", default=str(Path.home() / "simulation" / "epilepsy_fix_20261229" / "hetero_c2_eval_20261230" / "hetero_c2_summary.json"))
    ap.add_argument("--out", default=str(Path.home() / "simulation" / "epilepsy_fix_20261229" / "hetero_stage1_thr_scan_20261230"))
    ap.add_argument("--thrs", default="0.1,0.2,0.3,0.4,0.5")
    ap.add_argument("--n-rep", type=int, default=5000)
    ap.add_argument("--seed", type=int, default=20261231)
    ap.add_argument("--include-paper-mc", action="store_true")
    ap.add_argument("--skip-random", action="store_true")
    ap.add_argument("--allow-missing-prev", action="store_true")
    ap.add_argument("--self-test", action="store_true")
    args = ap.parse_args()
    if args.self_test:
        _self_test()
        return
    run_formal(args)


if __name__ == "__main__":
    main()
