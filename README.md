# AMLB Monsoon 2026, HW4: Who Should Be in the Room

16-dimensional embeddings for 197 stocks and 200 investors (see `design.md`).

- `make_vectors.py`: reproduces `stocks.csv` and `managers.csv` offline. Put the course's `data/` folder (companies.csv, holdings.csv, filings.csv, manager_info.csv) next to it, then run `python make_vectors.py`. Needs numpy, pandas, pyarrow, torch.
- `external.parquet`: the only external data: SEC SIC codes, pre-cutoff filing text, and its `BAAI/bge-base-en-v1.5` embeddings.
- `fetch_external.py`: rebuilds `external.parquet` from SEC EDGAR (online; set your SEC User-Agent).
- `experiments.py`: the historical tests used to choose the settings.
