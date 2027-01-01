"""Verified cross-generation event set overlap statistics from timeline_audit.json (read-only zip)."""
import json
import zipfile
from pathlib import Path

ZP = Path(__file__).resolve().parent / "server_returns/timeline_audit_review.zip"
REP_PATS = {"chb01", "chb02", "chb03", "chb05", "chb08", "chb09", "chb10", "chb11", "chb13", "chb14",
            "chb16", "chb17", "chb18", "chb19", "chb20", "chb21", "chb22", "chb23"}
PD_PATS = {f"chb{i:02d}" for i in range(1, 24)} - {"chb12", "chb13", "chb15"}
COMMON_PATS = sorted(REP_PATS & PD_PATS)
assert len(REP_PATS) == 18 and len(PD_PATS) == 20 and len(COMMON_PATS) == 17


def _merge_within_file(p_entry, gap_sec):
    fmap = {f["file"]: f["abs_start"] for f in p_entry["file_infos"]}
    out = []
    for fname, locs in p_entry["local_seizures_by_file"].items():
        if fname not in fmap:
            continue
        base = fmap[fname]
        abs_ivs = sorted((round(base + a, 3), round(base + b, 3)) for a, b in locs)
        cur = None
        for s, e in abs_ivs:
            if cur is None:
                cur = [s, e]
            elif s - cur[1] < gap_sec - 1e-6:
                cur[1] = max(cur[1], e)
            else:
                out.append(tuple(cur)); cur = [s, e]
        if cur is not None:
            out.append(tuple(cur))
    return sorted(set(out))


def compute_overlap_stats():
    with zipfile.ZipFile(ZP) as zf:
        d = json.loads(zf.read("timeline_audit.json").decode("utf-8-sig"))
    pmap = {p["patient"]: p for p in d["patients"]}

    old_rep = sorted({iv for p in REP_PATS for iv in _merge_within_file(pmap[p], 1800.0)})
    old_pd = sorted({iv for p in PD_PATS for iv in _merge_within_file(pmap[p], 1800.0)})
    new_rep = sorted({(round(a, 3), round(b, 3)) for p in REP_PATS for a, b in pmap[p]["global_15m_intervals"]})
    new_pd = sorted({(round(a, 3), round(b, 3)) for p in PD_PATS for a, b in pmap[p]["global_30m_intervals"]})

    assert (len(old_rep), len(new_rep), len(old_pd), len(new_pd)) == (93, 100, 101, 98)

    def overlap_cnt(A, B):
        sA, sB = set(A), set(B)
        oA = {round(a, 1) for a, _ in A}
        oB = {round(a, 1) for a, _ in B}
        return len(sA & sB), len(oA & oB)

    rep_exact, rep_onset = overlap_cnt(old_rep, new_rep)
    pd_exact, pd_onset = overlap_cnt(old_pd, new_pd)
    assert (rep_exact, rep_onset) == (82, 91), (rep_exact, rep_onset)
    assert (pd_exact, pd_onset) == (95, 98), (pd_exact, pd_onset)

    old_rep_c = [iv for iv in old_rep if round(iv[0], 1) in {round(s, 1) for p in COMMON_PATS for s, _ in _merge_within_file(pmap[p], 1800.0)}]
    old_pd_c = [iv for iv in old_pd if round(iv[0], 1) in {round(s, 1) for p in COMMON_PATS for s, _ in _merge_within_file(pmap[p], 1800.0)}]
    old_pair_exact = sorted(set(old_rep_c) & set(old_pd_c))

    new_rep_c = [iv for iv in new_rep if round(iv[0], 1) in {round(s, 1) for p in COMMON_PATS for s, _ in pmap[p]["global_15m_intervals"]}]
    new_pd_c = [iv for iv in new_pd if round(iv[0], 1) in {round(s, 1) for p in COMMON_PATS for s, _ in pmap[p]["global_30m_intervals"]}]
    new_pair_exact = sorted(set(new_rep_c) & set(new_pd_c))

    assert (len(old_rep_c), len(old_pd_c), len(old_pair_exact)) == (84, 84, 84), (len(old_rep_c), len(old_pd_c), len(old_pair_exact))
    assert (len(new_rep_c), len(new_pd_c), len(new_pair_exact)) == (91, 81, 75), (len(new_rep_c), len(new_pd_c), len(new_pair_exact))

    old_onsets = {round(s, 1) for s, _ in old_pair_exact}
    new_onsets = {round(s, 1) for s, _ in new_pair_exact}
    e84_n75_exact, e84_n75_onset = overlap_cnt(old_pair_exact, new_pair_exact)
    assert (e84_n75_exact, e84_n75_onset) == (74, 75), (e84_n75_exact, e84_n75_onset)
    assert len(new_onsets - old_onsets) == 0  # all 75 new onsets are inside old 84 onsets
    assert len(old_onsets - new_onsets) == 9  # 9 old-only onsets

    return {
        "common_patients": len(COMMON_PATS), "common_pat_list": COMMON_PATS,
        "old_rep_n": len(old_rep), "new_rep_n": len(new_rep), "old_pd_n": len(old_pd), "new_pd_n": len(new_pd),
        "rep_exact_overlap": rep_exact, "rep_onset_overlap": rep_onset,
        "pd_exact_overlap": pd_exact, "pd_onset_overlap": pd_onset,
        "old_common_pairs": len(old_pair_exact), "new_rep_on_common": len(new_rep_c), "new_pd_on_common": len(new_pd_c),
        "new_common_pairs": len(new_pair_exact),
        "e84_n75_exact": e84_n75_exact, "e84_n75_onset": e84_n75_onset,
        "new_only_onsets": len(new_onsets - old_onsets), "old_only_onsets": len(old_onsets - new_onsets),
    }


MS = compute_overlap_stats()

if __name__ == "__main__":
    print("MS verified:", MS)
