"""experiments.py: historical tests that mimic the three evaluation tests on 2025 data.

Each test fits everything (factorisation, text centring, neighbour weights) using only holdings
whose filing_date is on or before the simulated decision date.

  A  decision 2025-08-15 (Q1 and Q2 2025 reports public). Listings of 1 Jul - 30 Sep 2025, holders
     at 30 Sep 2025. No recent listing has a holdings history yet: tests content placement alone.
  B  decision 2025-11-15 (Q1-Q3 public; Q3 includes the summer listings). Listings of
     1 Oct - 31 Dec 2025, holders at 31 Dec 2025. Closest to the real task.
  N  Test-3 analogue: decision 2025-08-15, stocks trading at 30 Jun 2025, new holders at
     31 Dec 2025 (two quarters ahead, like Dec 2025 -> Jun 2026).
Usage: python experiments.py
"""
import itertools
import sys

import numpy as np
import pandas as pd

import make_vectors as mv


def auc(scores, labels):
    scores, labels = np.asarray(scores, float), np.asarray(labels, bool)
    pos, neg = scores[labels], scores[~labels]
    if len(pos) == 0 or len(neg) == 0:
        return np.nan
    d = pos[:, None] - neg[None, :]
    return ((d > 0) + 0.5 * (d == 0)).mean()


def cos_matrix(U, V):
    Un = U / np.linalg.norm(U, axis=1, keepdims=True)
    Vn = V / np.linalg.norm(V, axis=1, keepdims=True)
    return Un @ Vn.T


def test12(C, comp, hold, fil, managers, stocks, lo, hi, quarter):
    """Test 1 and Test 2 analogues for listings with lo <= listing_date <= hi, owners at `quarter`."""
    mi = {m: i for i, m in enumerate(managers)}
    si = {s: j for j, s in enumerate(stocks)}
    filers = fil[fil.quarter_end == quarter].manager_id.map(mi).dropna().astype(int).to_numpy()
    lst = comp[(comp.listing_date >= lo) & (comp.listing_date <= hi)].stock_id
    hq = hold[hold.quarter_end == quarter]
    held = {}
    for s in lst:
        h = set(hq[hq.stock_id == s].manager_id.map(mi))
        if len(h) >= 3:
            held[s] = h
    aucs = []
    for s, h in held.items():
        lab = np.array([i in h for i in filers])
        aucs.append(auc(C[filers, si[s]], lab))
    pair_scores = []
    for a, b in itertools.combinations(held, 2):
        ia = [i for i in held[a] - held[b] if i in set(filers)]
        jb = [j for j in held[b] - held[a] if j in set(filers)]
        if not ia or not jb:
            continue
        A, B = si[a], si[b]
        res = []
        for i in ia:
            for j in jb:
                d = C[i, A] + C[j, B] - C[i, B] - C[j, A]
                res.append(1.0 if d > 1e-12 else (0.5 if abs(d) <= 1e-12 else 0.0))
        pair_scores.append(np.mean(res))
    return np.mean(aucs), np.mean(pair_scores), len(held)


def test3(C, comp, hold, fil, managers, stocks, base_q, out_q, base_date):
    mi = {m: i for i, m in enumerate(managers)}
    si = {s: j for j, s in enumerate(stocks)}
    trading = comp[comp.listing_date.fillna("1900-01-01") <= base_date].stock_id.tolist()
    hb = hold[hold.quarter_end == base_q]
    ho = hold[hold.quarter_end == out_q]
    base_set = set(zip(hb.manager_id, hb.stock_id))
    out_set = set(zip(ho.manager_id, ho.stock_id))
    filers = fil[fil.quarter_end == out_q].manager_id.tolist()
    new_holders = {s: sum((m, s) in out_set and (m, s) not in base_set for m in filers) for s in trading}
    cand = [s for s in trading if new_holders[s] >= 3]
    pop = hb[hb.stock_id.isin(cand)].groupby("stock_id").size().reindex(cand).fillna(0)
    groups = pd.qcut(pop.rank(method="first"), 4, labels=False)
    res = []
    for m in filers:
        g_aucs = []
        for g in range(4):
            ss = [s for s in cand if groups[s] == g and (m, s) not in base_set]
            if len(ss) < 3:
                continue
            lab = np.array([(m, s) in out_set for s in ss])
            if lab.all() or (~lab).all():
                continue
            g_aucs.append(auc(C[mi[m], [si[s] for s in ss]], lab))
        if g_aucs:
            res.append(np.mean(g_aucs))
    return np.mean(res)


def run(params=None, verbose=True, seed=0, with_c=True):
    comp, hold, fil, man, ext = mv.load()
    out = {}
    s, V, m, U = mv.build(comp, hold, fil, man, ext, cutoff="2025-08-15", params=params, seed=seed)
    C = cos_matrix(U, V)
    out["A_t1"], out["A_t2"], nA = test12(C, comp, hold, fil, m, s, "2025-07-01", "2025-09-30", "2025-09-30")
    out["N_t3"] = test3(C, comp, hold, fil, m, s, "2025-06-30", "2025-12-31", "2025-06-30")
    s, V, m, U = mv.build(comp, hold, fil, man, ext, cutoff="2025-11-15", params=params, seed=seed)
    C = cos_matrix(U, V)
    out["B_t1"], out["B_t2"], nB = test12(C, comp, hold, fil, m, s, "2025-10-01", "2025-12-31", "2025-12-31")
    out["B_t3"] = test3(C, comp, hold, fil, m, s, "2025-09-30", "2025-12-31", "2025-09-30")
    if with_c:
        out["C_t1"], out["C_t2"] = test_c(comp, hold, fil, man, ext, params, seed)
    if verbose:
        print({k: round(v, 4) for k, v in out.items()}, f"(listings scored: A {nA}, B {nB})")
    return out


def test_c(comp, hold, fil, man, ext, params, seed=0, folds=4):
    """Supplementary cross-validation at the real cutoff: 2025 H2 listings with >= 3 December holders are
    split into folds; each fold is hidden from the factorisation and placed from its filings alone."""
    q = "2025-12-31"
    hq = hold[hold.quarter_end == q]
    ips = comp[comp.status == "ipo_2025H2"].stock_id
    cnt = hq[hq.stock_id.isin(ips)].groupby("stock_id").size()
    tgt = sorted(cnt[cnt >= 3].index)
    t1, t2 = [], []
    for k in range(folds):
        fold = tgt[k::folds]
        s, V, m, U = mv.build(comp, hold, fil, man, ext, cutoff=mv.CUTOFF, params=params, seed=seed, force_cold=fold)
        C = cos_matrix(U, V)
        sub = comp[comp.stock_id.isin(fold)].copy()
        a, b, n = test12(C, sub, hold, fil, m, s, "2025-07-01", "2025-12-31", q)
        t1 += [a] * n
        t2.append(b)
    return np.mean(t1), np.mean(t2)


if __name__ == "__main__":
    run()
