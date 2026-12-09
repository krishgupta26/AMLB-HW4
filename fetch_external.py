"""fetch_external.py: builds external.parquet (run once, online). make_vectors.py then runs offline.

For each of the 197 companies it takes from SEC EDGAR:
  * the SIC industry code (assigned when the company registers with the SEC, before listing);
  * business text from one dated filing that was public before the relevant cutoff:
      - established stocks: latest 10-K / 20-F / 40-F filed before 2026-03-02;
      - 2025 and 2026 listings: latest registration statement (S-1, F-1, S-11, Form 10 and
        amendments) filed strictly before the listing date.
The text (start of the Business / Prospectus Summary section) is embedded locally with
BAAI/bge-base-en-v1.5 at the pinned revision. No model is ever asked about a named company:
the model only encodes the filing's own text.

Usage:  python fetch_external.py        (set USER_AGENT to your own name and e-mail first)
"""
import json
import os
import re
import sys
import time

import numpy as np
import pandas as pd
import requests
import warnings
from bs4 import BeautifulSoup, XMLParsedAsHTMLWarning

warnings.filterwarnings("ignore", category=XMLParsedAsHTMLWarning)

USER_AGENT = "Your Name your.email@example.com"   # SEC requires your own name and e-mail (or pass it as argv[1])
HERE = os.path.dirname(os.path.abspath(__file__))
RAW = os.environ.get("EDGAR_CACHE", os.path.join(HERE, "edgar_cache"))
CUTOFF = "2026-03-02"
MODEL, REV = "BAAI/bge-base-en-v1.5", "70e8c52057794ed37381f7da00a03097927500a7"
REG_FORMS = {"S-1", "S-1/A", "F-1", "F-1/A", "S-11", "S-11/A", "10-12B", "10-12B/A", "10-12G", "10-12G/A"}
ANNUAL_FORMS = {"10-K", "20-F", "40-F", "10-K405"}
TEXT_CHARS = 6000

session = requests.Session()
session.headers.update({"User-Agent": USER_AGENT, "Accept-Encoding": "gzip, deflate"})
_last = [0.0]


def get(url):
    """GET with a cache on disk and at most ~6 requests per second."""
    os.makedirs(RAW, exist_ok=True)
    path = os.path.join(RAW, re.sub(r"[^A-Za-z0-9._-]", "_", url.split("://", 1)[1]))
    if os.path.exists(path):
        with open(path, "rb") as f:
            return f.read()
    for attempt in range(4):
        wait = 0.17 - (time.time() - _last[0])
        if wait > 0:
            time.sleep(wait)
        _last[0] = time.time()
        r = session.get(url, timeout=60)
        if r.status_code == 200:
            with open(path, "wb") as f:
                f.write(r.content)
            return r.content
        time.sleep(2 * (attempt + 1))
    raise RuntimeError(f"{r.status_code} for {url}")


def filings_table(cik):
    sub = json.loads(get(f"https://data.sec.gov/submissions/CIK{int(cik):010d}.json"))
    frames = [pd.DataFrame(sub["filings"]["recent"])]
    for extra in sub["filings"].get("files", []):
        frames.append(pd.DataFrame(json.loads(get("https://data.sec.gov/submissions/" + extra["name"]))))
    f = pd.concat(frames, ignore_index=True)
    return sub, f[["form", "filingDate", "accessionNumber", "primaryDocument"]]


def candidate_filings(f, status, listing_date):
    """Candidate filings, newest first, all public before the relevant cutoff."""
    if status == "established":
        c = f[f.form.isin(ANNUAL_FORMS) & (f.filingDate < CUTOFF)]
    else:
        c = f[f.form.isin(REG_FORMS) & (f.filingDate < listing_date)]
        if c.empty:  # fall back to any prospectus-type document before listing
            c = f[f.form.str.match(r"^(S-|F-|424B)") & (f.filingDate < listing_date)]
    c = c[c.primaryDocument.fillna("").str.len() > 0]
    return c.sort_values("filingDate", ascending=False)


def html_to_text(raw):
    soup = BeautifulSoup(raw, "lxml")
    for t in soup(["script", "style"]):
        t.decompose()
    for t in soup.find_all(style=re.compile(r"display:\s*none", re.I)):
        t.decompose()
    text = soup.get_text(" ")
    return re.sub(r"\s+", " ", text)


HEADINGS = {
    "established": [r"item\s*1\s*[.:]?\s*[-–—]?\s*b\s*u\s*s\s*i\s*n\s*e\s*s\s*s",
                    r"item\s*4\s*[.:]?\s*information on the company", r"business overview", r"\boverview\b"],
    "listing": [r"prospectus summary", r"information statement summary", r"\bsummary\b", r"our company", r"\boverview\b"],
}


def prose(text, pos):
    """Long lower-case words in the next 1500 characters minus short numbers: low for a table of contents."""
    chunk = text[pos:pos + 1500]
    return len(re.findall(r"[a-z]{4,}", chunk)) - 5 * len(re.findall(r"\b\d{1,3}\b", chunk))


def business_section(text, status):
    """Start of the business section: the first heading occurrence followed by prose
    (earlier occurrences are usually the table of contents). Within it, skip to "Overview"
    if that appears soon, to drop the "this summary highlights..." boilerplate."""
    pats = HEADINGS["established" if status == "established" else "listing"]
    for p in pats:
        hits = [m.end() for m in re.finditer(p, text, flags=re.I)]
        good = [h for h in hits if prose(text, h) > 60]
        if good:
            start = good[0]
            m = re.search(r"\b(overview|our business|our company)\b", text[start:start + 4000], flags=re.I)
            if m and prose(text, start + m.end()) > 60:
                start += m.end()
            return text[start:start + TEXT_CHARS].strip()
    for pos in range(3000, min(len(text), 60000), 500):   # fallback: first stretch of continuous prose
        if prose(text, pos) > 110:
            return text[pos:pos + TEXT_CHARS].strip()
    return ""


def main():
    comp = pd.read_csv(os.path.join(HERE, "data", "companies.csv"), dtype={"listing_date": str})
    rows = []
    for _, c in comp.iterrows():
        try:
            sub, f = filings_table(c.sec_cik)
            text, form, fdate, url = "", "", "", ""
            for _, pick in candidate_filings(f, c.status, c.listing_date).head(6).iterrows():
                acc = pick.accessionNumber.replace("-", "")
                u = f"https://www.sec.gov/Archives/edgar/data/{int(c.sec_cik)}/{acc}/{pick.primaryDocument}"
                full = html_to_text(get(u))
                if len(full) < 50000:      # primary document is an exhibit (e.g. filing-fee table): use the
                    idx = json.loads(get(f"https://www.sec.gov/Archives/edgar/data/{int(c.sec_cik)}/{acc}/index.json"))
                    docs = [d for d in idx["directory"]["item"] if re.search(r"\.html?$", d["name"], re.I)
                            and str(d.get("size", "")).isdigit()]
                    if not docs:
                        continue
                    big = max(docs, key=lambda d: int(d["size"]))   # largest HTML file = the prospectus
                    u = f"https://www.sec.gov/Archives/edgar/data/{int(c.sec_cik)}/{acc}/{big['name']}"
                    full = html_to_text(get(u))
                    if len(full) < 50000:
                        continue
                t = business_section(full, c.status)
                if t:
                    text, form, fdate, url = t, pick.form, pick.filingDate, u
                    break
            rows.append(dict(stock_id=c.stock_id, sic=str(sub.get("sic") or ""), sic_description=sub.get("sicDescription") or "",
                             state_of_incorporation=sub.get("stateOfIncorporation") or "", source_form=form,
                             source_filing_date=fdate, source_url=url, text=text))
            print(c.stock_id, c.ticker, rows[-1]["sic"], form, fdate, len(text), flush=True)
        except Exception as e:  # keep going; the company gets SIC/text blanks
            print("FAILED", c.stock_id, c.ticker, e, flush=True)
            rows.append(dict(stock_id=c.stock_id, sic="", sic_description="", state_of_incorporation="", source_form="",
                             source_filing_date="", source_url="", text=""))
    ext = pd.DataFrame(rows)
    ext.drop(columns=["text"]).to_csv(os.path.join(RAW, "sources.csv"), index=False)

    from sentence_transformers import SentenceTransformer
    model = SentenceTransformer(MODEL, revision=REV, device="cpu")
    # embed the text in chunks of ~1500 characters and average, so the 512-token limit sees more of it
    embs = []
    for t in ext.text.fillna(""):
        t = t or "company"
        chunks = [t[i:i + 1500] for i in range(0, min(len(t), TEXT_CHARS), 1500)] or [t]
        e = model.encode(chunks, normalize_embeddings=True)
        m = e.mean(0)
        embs.append(m / np.linalg.norm(m))
    embs = np.vstack(embs).astype("float32")
    ext = pd.concat([ext, pd.DataFrame(embs, columns=[f"emb_{j:03d}" for j in range(embs.shape[1])])], axis=1)
    ext.to_parquet(os.path.join(HERE, "external.parquet"), index=False)
    print("wrote external.parquet", ext.shape)


if __name__ == "__main__":
    if len(sys.argv) > 1:
        USER_AGENT = sys.argv[1]
    main()
