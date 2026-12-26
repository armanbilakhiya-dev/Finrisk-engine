# Analytics workers

## Data
Prices come from the Kaggle dataset `camnugent/sandp500` (daily bars, 2013 to 2018).
Download `all_stocks_5yr.csv` into `~/Downloads/archive/`, then run
`python analytics/scripts/prepare_data.py` to rebuild `analytics/data/ticks_sample.csv`.

## Docker
From the repo root: `docker compose up -d --build analytics-worker`.
Do not run a local worker at the same time.
Local development: `pip install -r analytics/requirements-dev.txt`.
The image includes the Rust Monte Carlo kernel. The live worker does not call Monte Carlo, so it does not speed up the pipeline.
