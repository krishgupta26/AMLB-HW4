"""make_vectors.py: reproduces stocks.csv and managers.csv offline from data/ and external.parquet.

    python make_vectors.py            -> writes stocks.csv and managers.csv next to this file

Method (see design.md):
  1. Holdings public by the cutoff (filing_date <= 2026-03-02): an investor x stock 0/1 matrix of positions
     in any public 2025 report, over the investors' latest reports and the stocks that already trade.
  2. Double-centred SVD: Y = mu + a_i + b_s + x_i . y_s (rank 12), i.e. investor bias, stock bias and
     12 latent factors. Investor row [x_i, a_i, 1, p_i, 0] and stock row [y_s, 1, b_s, 0, q_s] are scaled
     to norm <= 1 and padded (p_i, q_s) to norm exactly 1, so cosine(u_i, v_s) equals the fitted score
     x_i . y_s + a_i + b_s up to one global constant.
  3. Stocks with no holdings history (all 2026 listings, unheld 2025 listings) get their factors and bias
     from their filings: a softmax over business-text similarity (bge-base embeddings of the pre-listing
     prospectus or 10-K), plus a bonus for the same 2-digit SIC and for recent listings, picks neighbours
     among stocks with a history; the result is mixed 5/95 with the mean of the 2025 H2 listings.
Everything is deterministic (fixed seeds, single thread, float64).
"""
import os

import numpy as np
import pandas as pd
import torch

HERE = os.path.dirname(os.path.abspath(__file__))
DATA = os.path.join(HERE, "data")
K = 16
CUTOFF = "2026-03-02"

# hyper-parameters chosen with the historical tests in experiments.py
PARAMS = dict(
    method="svd",        # "svd" (double-centred SVD), "dot" (logistic MF) or "cos" (cosine-logit MF)
    svd_power=0.5,       # singular values split as s^p (investors) and s^(1-p) (stocks); cosine is unaffected
    rank=12,             # latent dimensions: 16 = 12 factors + 2 bias + 2 padding coordinates
    lam=1e-2, lam_bias=1e-3,   # only for method="dot" (alternative tried in experiments.py)
    pos_weight=4.0,      # weight of a reported position relative to an absent one
    past_weight=1.0,     # positions held in an earlier 2025 report but not the latest still count as holdings
    epochs=600, lr=0.03, tau=8.0, l2=1e-3,   # only for methods "dot" and "cos"
    knn_temp=0.03,       # softmax temperature over text similarity for new listings
    sic_bonus=0.1,       # added to the text similarity when the 2-digit SIC code matches
    ipo_boost=0.2,       # added to the text similarity for neighbours that are themselves recent listings
    ipo_mix=0.95,        # share of the new-listing vector taken from the mean recent-listing direction
)


def load():
    comp = pd.read_csv(os.path.join(DATA, "companies.csv"), dtype={"listing_date": str})
    hold = pd.read_csv(os.path.join(DATA, "holdings.csv"))
    fil = pd.read_csv(os.path.join(DATA, "filings.csv"))
    man = pd.read_csv(os.path.join(DATA, "manager_info.csv"))
    ext_path = os.path.join(HERE, "external.parquet")
    ext = pd.read_parquet(ext_path) if os.path.exists(ext_path) else None
    return comp, hold, fil, man, ext


def target_matrix(hold, fil, managers, stocks, cutoff, params):
    """Weights and labels from holdings public by `cutoff` (filing_date <= cutoff).
    Label 1: held in the investor's latest public report. Earlier-only holdings get label 1 with
    weight past_weight. Pairs for stocks absent from every public report are not used."""
    h = hold[hold.filing_date <= cutoff]
    f = fil[fil.filing_date <= cutoff]
    mi = {m: i for i, m in enumerate(managers)}
    si = {s: j for j, s in enumerate(stocks)}
    Y = np.zeros((len(managers), len(stocks)))
    W = np.zeros_like(Y)
    latest = f.groupby("manager_id").quarter_end.max()
    for m, q in latest.items():
        if m in mi:
            W[mi[m], :] = 1.0
    traded = set(h.stock_id)
    for r in h.itertuples(index=False):
        i, j = mi.get(r.manager_id), si.get(r.stock_id)
        if i is None or j is None:
            continue
        if r.quarter_end == latest.get(r.manager_id):
            Y[i, j], W[i, j] = 1.0, params["pos_weight"]
        elif Y[i, j] == 0:
            Y[i, j], W[i, j] = 1.0, max(W[i, j], params["past_weight"] * params["pos_weight"])
    # a stock that traded but was not in the investor's latest report: label 0 unless held earlier
    cols = np.array([s in traded for s in stocks])
    W[:, ~cols] = 0.0
    rows = np.array([m in latest.index for m in managers])
    W[~rows, :] = 0.0
    return Y, W, cols


def fit_cosine_mf(Y, W, params, seed=0):
    """Weighted logistic factorisation on cosine. Returns unit-norm U (managers) and V (stocks)."""
    torch.manual_seed(seed)
    np.random.seed(seed)
    torch.set_num_threads(1)
    # start: SVD of the centred weighted matrix (deterministic)
    Z = (Y - (Y * W).sum() / max(W.sum(), 1e-9)) * (W > 0)
    u, s, vt = np.linalg.svd(Z, full_matrices=False)
    k = min(K, len(s))
    U0 = u[:, :k] * np.sqrt(s[:k])
    V0 = vt[:k].T * np.sqrt(s[:k])
    if k < K:
        U0 = np.hstack([U0, np.zeros((U0.shape[0], K - k))])
        V0 = np.hstack([V0, np.zeros((V0.shape[0], K - k))])
    rng = np.random.default_rng(seed)
    U0 = U0 + 1e-3 * rng.standard_normal(U0.shape)
    V0 = V0 + 1e-3 * rng.standard_normal(V0.shape)
    U = torch.tensor(U0, dtype=torch.float64, requires_grad=True)
    V = torch.tensor(V0, dtype=torch.float64, requires_grad=True)
    log_tau = torch.tensor(np.log(params["tau"]), dtype=torch.float64, requires_grad=True)
    b = torch.tensor(-2.0, dtype=torch.float64, requires_grad=True)
    Yt, Wt = torch.tensor(Y), torch.tensor(W)
    U0t, V0t = torch.tensor(U0), torch.tensor(V0)
    opt = torch.optim.Adam([U, V, log_tau, b], lr=params["lr"])
    for _ in range(params["epochs"]):
        opt.zero_grad()
        Un = U / U.norm(dim=1, keepdim=True).clamp_min(1e-9)
        Vn = V / V.norm(dim=1, keepdim=True).clamp_min(1e-9)
        logit = log_tau.exp() * Un @ Vn.T + b
        loss = (Wt * torch.nn.functional.binary_cross_entropy_with_logits(logit, Yt, reduction="none")).sum() / Wt.sum()
        loss = loss + params["l2"] * (((U - U0t) ** 2).mean() + ((V - V0t) ** 2).mean())
        loss.backward()
        opt.step()
    Un = (U / U.norm(dim=1, keepdim=True)).detach().numpy()
    Vn = (V / V.norm(dim=1, keepdim=True).clamp_min(1e-9)).detach().numpy()
    return Un, Vn


def fit_dot_mf(Y, W, params, seed=0):
    """Weighted logistic factorisation with biases: logit = a_i + b_s + x_i . y_s  (rank r = K-4).
    Returns X (managers x r), Yv (stocks x r), a, b."""
    torch.manual_seed(seed)
    torch.set_num_threads(1)
    r = K - 4
    rng = np.random.default_rng(seed)
    n, m = Y.shape
    X = torch.tensor(0.1 * rng.standard_normal((n, r)), requires_grad=True)
    V = torch.tensor(0.1 * rng.standard_normal((m, r)), requires_grad=True)
    a = torch.zeros(n, dtype=torch.float64, requires_grad=True)
    b = torch.zeros(m, dtype=torch.float64, requires_grad=True)
    c = torch.tensor(-2.0, dtype=torch.float64, requires_grad=True)
    Yt, Wt = torch.tensor(Y), torch.tensor(W)
    opt = torch.optim.Adam([X, V, a, b, c], lr=params["lr"])
    lam = params["lam"]
    for _ in range(params["epochs"]):
        opt.zero_grad()
        logit = a[:, None] + b[None, :] + c + X @ V.T
        loss = (Wt * torch.nn.functional.binary_cross_entropy_with_logits(logit, Yt, reduction="none")).sum() / Wt.sum()
        loss = loss + lam * ((X ** 2).sum() / n + (V ** 2).sum() / m) + params["lam_bias"] * ((a ** 2).mean() + (b ** 2).mean())
        loss.backward()
        opt.step()
    return X.detach().numpy(), V.detach().numpy(), (a + c).detach().numpy(), b.detach().numpy()


def fit_svd(Y, W, params, seed=0):
    """Rank K-4 SVD of the double-centred holdings matrix; biases are row and column means."""
    r = params["rank"]
    M = W > 0
    Y = np.where((Y == 1) & (W < params["pos_weight"]), params["past_weight"], Y)  # sold-later positions count partly
    mu = (Y * M).sum() / M.sum()
    a = ((Y - mu) * M).sum(1) / np.maximum(M.sum(1), 1)
    b = ((Y - mu - a[:, None]) * M).sum(0) / np.maximum(M.sum(0), 1)
    Z = (Y - mu - a[:, None] - b[None, :]) * M
    u, s, vt = np.linalg.svd(Z, full_matrices=False)
    sh = s[:r] ** params["svd_power"]
    X, Vs = u[:, :r] * sh, vt[:r].T * (s[:r] / sh)
    pad = K - 4 - r
    if pad > 0:
        X, Vs = np.hstack([X, np.zeros((len(X), pad))]), np.hstack([Vs, np.zeros((len(Vs), pad))])
    return X, Vs, a + mu, b


def pack(X, Vs, a, b):
    """Investor rows [x, a, 1, pad, 0] and stock rows [y, 1, b, 0, pad]: after scaling to norm <= 1,
    padding makes every row unit length, so cosine = x.y + a + b up to one global scale."""
    Ui = np.hstack([X, a[:, None], np.ones((len(a), 1))])
    Vi = np.hstack([Vs, np.ones((len(b), 1)), b[:, None]])
    Ui = Ui / np.linalg.norm(Ui, axis=1).max()
    Vi = Vi / np.linalg.norm(Vi, axis=1).max()
    pu = np.sqrt(np.clip(1 - (Ui ** 2).sum(1), 0, None))
    pv = np.sqrt(np.clip(1 - (Vi ** 2).sum(1), 0, None))
    U = np.hstack([Ui, pu[:, None], np.zeros((len(a), 1))])
    V = np.hstack([Vi, np.zeros((len(b), 1)), pv[:, None]])
    return U, V


def text_similarity(ext, stocks):
    e = ext.set_index("stock_id").loc[stocks]
    E = e[[c for c in e.columns if c.startswith("emb_")]].to_numpy(dtype=np.float64)
    E = E - E.mean(0)                         # remove the common "this is an SEC filing" direction
    E = E / np.linalg.norm(E, axis=1, keepdims=True)
    S = E @ E.T
    sic = e.sic.fillna("").astype(str).str[:2].to_numpy()
    same = (sic[:, None] == sic[None, :]) & (sic[:, None] != "")
    return S, same


def place_cold(V, warm, cold, recent, S, same, params):
    """Vectors for cold stocks from text/SIC neighbours among warm stocks."""
    V = V.copy()
    widx = np.where(warm)[0]
    ridx = np.where(warm & recent)[0]
    ipo_dir = V[ridx].mean(0) if len(ridx) else np.zeros(V.shape[1])
    if np.linalg.norm(ipo_dir) > 0:
        ipo_dir = ipo_dir / np.linalg.norm(ipo_dir)
    for c in np.where(cold)[0]:
        sim = S[c, widx] + params["sic_bonus"] * same[c, widx] + params["ipo_boost"] * recent[widx]
        w = np.exp((sim - sim.max()) / params["knn_temp"])
        w = w / w.sum()
        v = w @ V[widx]
        v = v / max(np.linalg.norm(v), 1e-9)
        mix = params["ipo_mix"] if len(ridx) else 0.0
        v = (1 - mix) * v + mix * ipo_dir
        V[c] = v / max(np.linalg.norm(v), 1e-9)
    return V


def neighbour_weights(c, widx, recent, S, same, params):
    sim = S[c, widx] + params["sic_bonus"] * same[c, widx] + params["ipo_boost"] * recent[widx]
    w = np.exp((sim - sim.max()) / params["knn_temp"])
    return w / w.sum()


def place_cold_raw(F, warm, cold, recent, S, same, params):
    """Rows of F (latent factors and bias) for cold stocks: neighbour average mixed with the mean of
    recent listings that have a holdings history."""
    F = F.copy()
    widx = np.where(warm)[0]
    ridx = np.where(warm & recent)[0]
    mix = params["ipo_mix"] if len(ridx) else 0.0
    ipo_mean = F[ridx].mean(0) if len(ridx) else 0.0
    for c in np.where(cold)[0]:
        F[c] = (1 - mix) * neighbour_weights(c, widx, recent, S, same, params) @ F[widx] + mix * ipo_mean
    return F


def build(comp, hold, fil, man, ext, cutoff=CUTOFF, params=None, recent_from="2025-07-01", seed=0, force_cold=()):
    """Return (stock ids, V, manager ids, U) using only information public by `cutoff`."""
    params = {**PARAMS, **(params or {})}
    stocks = comp.stock_id.tolist()
    managers = man.manager_id.tolist()
    listed = comp.listing_date.fillna("1900-01-01")
    known = (listed < cutoff).to_numpy()          # stocks that exist at the decision date
    Y, W, traded = target_matrix(hold, fil, managers, stocks, cutoff, params)
    warm = traded & known & ~comp.stock_id.isin(list(force_cold)).to_numpy()
    recent = ((listed >= recent_from) & (listed < cutoff)).to_numpy()
    cold = ~warm
    if ext is not None:
        S, same = text_similarity(ext, stocks)
    else:
        S, same = np.zeros((len(stocks), len(stocks))), np.zeros((len(stocks), len(stocks)), bool)
    if params["method"] == "cos":
        U, Vw = fit_cosine_mf(Y[:, warm], W[:, warm], params, seed)
        V = np.zeros((len(stocks), K))
        V[warm] = Vw
        V = place_cold(V, warm, cold, recent, S, same, params)
        return stocks, V, managers, U
    fit = fit_svd if params["method"] == "svd" else fit_dot_mf
    X, Yw, a, b = fit(Y[:, warm], W[:, warm], params, seed)
    F = np.zeros((len(stocks), Yw.shape[1] + 1))
    F[warm] = np.hstack([Yw, b[:, None]])
    F = place_cold_raw(F, warm, cold, recent, S, same, params)
    U, V = pack(X, F[:, :-1], a, F[:, -1])
    return stocks, V, managers, U


def main():
    comp, hold, fil, man, ext = load()
    stocks, V, managers, U = build(comp, hold, fil, man, ext)
    cols = [f"d{j}" for j in range(1, K + 1)]
    sdf = pd.DataFrame(np.round(V, 8), columns=cols)
    sdf.insert(0, "stock_id", stocks)
    mdf = pd.DataFrame(np.round(U, 8), columns=cols)
    mdf.insert(0, "manager_id", managers)
    sdf.to_csv(os.path.join(HERE, "stocks.csv"), index=False)
    mdf.to_csv(os.path.join(HERE, "managers.csv"), index=False)
    print("wrote stocks.csv", sdf.shape, "and managers.csv", mdf.shape)


if __name__ == "__main__":
    main()
