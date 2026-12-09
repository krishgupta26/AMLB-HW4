# Design: one 16-dimensional space for investors and stocks

## Data and cutoffs

**Holdings.** Only rows with `filing_date` ≤ 2026-03-02 are used; the historical tests rerun this filter with earlier dates. The target is a 0/1 investor × stock matrix: 1 if the stock appears in any public 2025 report of that investor. A position sold later still shows interest. Down-weighting such positions to 0.3 or 0 scored worse on the Test 3 analogue.

**External data** (`external.parquet`, built by `fetch_external.py`). From EDGAR, for every company:

- the SIC code;
- business text from one filing: for established stocks, the latest 10-K/20-F filed before 2026-03-02; for listings, the latest S-1/F-1 amendment filed **strictly before the listing date**.

It keeps 6,000 characters starting at "Item 1. Business" or "Prospectus Summary", skipping the table of contents and boilerplate. `BAAI/bge-base-en-v1.5` (pinned revision, run locally) embeds 1,500-character chunks, which are averaged. The model only encodes filing text; it is never asked about a company. The SIC code comes from the current EDGAR record; it is set at registration and rarely changes.

## Traded stocks and investors: an SVD in which cosine equals the score

Test 1 ranks investors for one stock, so investor appetite matters. Test 3 ranks stocks for one investor, so stock popularity within a group matters. Cosine discards vector lengths, which is where a dot-product model keeps these biases. My fix has two steps.

1. **Fit.** Double-centre the matrix (grand mean μ, investor bias aᵢ, stock bias b_s) and take a rank-12 SVD of the residual: Ŷᵢₛ = μ + aᵢ + b_s + xᵢ·y_s.
2. **Pack.** Investor row: [xᵢ, aᵢ, 1, pᵢ, 0]. Stock row: [y_s, 1, b_s, 0, q_s]. Each table is divided by its largest row norm, and the padding coordinates pᵢ, q_s bring every row to norm 1. Each padding coordinate is zero on the other side, so **cos(uᵢ, v_s) = (xᵢ·y_s + aᵢ + b_s)/c** for one constant c. Every ranking the bank makes is the ranking of the fitted score, biases included.

So 16 = 12 factors + 2 bias coordinates + 2 padding coordinates.

## New listings

A stock with no holdings history (every 2026 listing, and 2025 listings nobody reported) gets (y, b) as a weighted average over stocks that have a history:

- weights are a softmax (temperature 0.03) of text-embedding similarity, after mean-centring the embeddings;
- similarity gets +0.1 for a matching 2-digit SIC code and +0.2 if the neighbour is a 2025 H2 listing.

The neighbour average is then mixed 5/95 with the mean (y, b) of the 2025 H2 listings that have holders.

The mean listing vector carries **listing appetite**: investors who bought Figma, Klarna or Medline score high on it. That drives Test 1. The neighbour part carries **what kind of company** it is, which is what Test 2 measures. Since cosine is a linear score here, Test 2 depends only on differences between listing vectors. A shared mean cancels in those differences, so raising the mix helped Test 1 without changing Test 2.

## Testing (`experiments.py`)

Each test refits everything from filings public at its decision date.

| Test | Decision date | Mimics | Result |
|---|---|---|---|
| A | 2025-08-15 | Tests 1–2: Jul–Sep listings (16), holders 30 Sep; no listing history yet | T1 0.50, T2 0.63 |
| B | 2025-11-15 | Tests 1–2: Oct–Dec listings (6), holders 31 Dec; summer listings have a history | T1 0.87, T2 0.60 |
| N | 2025-08-15 | Test 3: new holders at 31 Dec, stocks trading 30 Jun | 0.645 |
| B | 2025-11-15 | Test 3, one quarter ahead | 0.671 |
| C | real cutoff | Cross-validation (not historical): 2025 H2 listings hidden in 4 folds | T1 0.82, T2 0.63 |

**What the evidence decided.**

- **Text.** Without text every new listing is identical. Test 1 hardly moves (B 0.88), but Test 2 drops to exactly 0.5; text lifts it to about 0.6.
- **Listing mix.** B-T1 rose from 0.73 (no mix) to 0.87. A-T1 of 0.50 shows why it is needed: similarity to established stocks alone does not find listing buyers.
- **SVD versus trained factorisation.** A trained cosine-logistic model scored about the same on Test 3 (0.641/0.676) but swung with the number of epochs (B-T1 from 0.74 to 0.85). SVD has nothing to tune.
- **Rank.** Rank 6 scored below rank 12 on Test 3 (0.639/0.647). Twelve is the most the packing leaves.

The listing tests are small, so I chose settings that helped across A, B and C. `make_vectors.py` runs offline and involves no randomness: two runs give byte-identical tables.
