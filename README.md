# cmpt353 Mini project

Are canadian grocery sales real discounts?

## Setup

```bash
python3 -m venv .venv
source .venv/bin/activate
pip install polars pandas matplotlib scipy statsmodels pyarrow
```

## How to run

```bash
python cleaner.py data/hammer-5-csv clean
python analysis.py clean figures
```

Clean data goes to `clean/` and graphs go to `figures/` (PNG) Sample Data included only 1000 rows of each input
