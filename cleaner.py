import os
import sys
from calendar import monthrange
from datetime import date

import polars as pl


# The eight retailers on the database
RETAILERS = ['Loblaws', 'Voila', 'NoFrills', 'Metro',
           'SaveOnFoods', 'Walmart', 'Galleria', 'TandT']

# Dataset starts on 2024-02-28
START_DATE = '2024-02-28'
END_DATE = '2026-08-09'


def extract(inDirectory):
    # scan csv using polars lazyframe
    raw = pl.scan_csv(
        f'{inDirectory}/hammer-4-raw.csv',
        schema_overrides={'current_price': pl.Utf8, 'old_price': pl.Utf8},
        infer_schema_length=10000,
    )
    product = pl.scan_csv(
        f'{inDirectory}/hammer-4-product.csv',
        infer_schema_length=10000,
    )
    return raw, product


def parse_price(colName):
    return (
        pl.col(colName)
        .str.replace_all(r'[\$,\s]', '')  # remove $ commas and spaces
        .cast(pl.Float64, strict=False)  # cast to float
    )


def transform(raw, product, start, end):
    # Filter to the selected month
    rawMonth = raw.filter(
        pl.col('nowtime').str.slice(0, 7) == f'{start:%Y-%m}'
    )

    joined = rawMonth.join(  # join price row
        product.select(['id', 'vendor']),
        left_on='product_id',
        right_on='id',
        how='left',
    )
    # keep rows whose vendor is one of the 8 in the dataset
    kept = joined.filter(pl.col('vendor').is_in(RETAILERS))
    priced = kept.with_columns(
        current_price=parse_price('current_price'),  # parse prices to float
        old_price=parse_price('old_price'),
        date=pl.col('nowtime').str.to_datetime(strict=False).dt.date(),  # calendar day
    )
    priced = priced.filter(pl.col('current_price') > 0)  # drop bad prices

    # if old_price is above current set on_sale
    flagged = priced.with_columns(
        on_sale=(
            pl.col('old_price').is_not_null()
            & (pl.col('old_price') > pl.col('current_price'))
        )
    )

    # Keep only columns used on analysis
    selected = flagged.select([
        'date', 'vendor', 'product_id',
        'current_price', 'old_price', 'on_sale',
    ])
    # Remove duplicate products
    return selected.unique(
        subset=['product_id', 'vendor', 'date'], keep='first'
    )


def is_sane(month):
    # Assertions to ensure data is correct
    assert month['vendor'].null_count() == 0  # every row has a vendor
    assert set(month['vendor'].unique().to_list()).issubset(set(RETAILERS))  # only known vendors
    assert month['current_price'].null_count() == 0  # every row has a price
    assert (month['current_price'] > 0).all()  # prices are positive
    assert month.filter(pl.col('old_price').is_not_null())['old_price'].gt(0).all()  # old prices positive
    assert month['date'].min() >= date.fromisoformat(START_DATE)  # no dates before scrape start
    assert month['date'].max() <= date.fromisoformat(END_DATE)  # no dates after scrape end
    assert month.filter(pl.col('on_sale'))['old_price'].null_count() == 0  # sale rows need old_price


def month_starts(start, end):
    # return first and last day for each month
    months = []
    year, month = start.year, start.month
    while date(year, month, 1) <= end:
        first = max(date(year, month, 1), start)
        last = min(date(year, month, monthrange(year, month)[1]), end)
        months.append((first, last))
        if month == 12:  # after December go to January of next year
            year, month = year + 1, 1
        else:
            month += 1
    return months


def main(inDirectory, outDirectory):
    raw, product = extract(inDirectory)
    os.makedirs(outDirectory, exist_ok=True)

    for start, end in month_starts(
        date.fromisoformat(START_DATE),
        date.fromisoformat(END_DATE),
    ):
        month = transform(raw, product, start, end).collect(engine='streaming')
        if month.height == 0:
            continue
        is_sane(month)
        month.write_parquet(f'{outDirectory}/{start:%Y-%m}.parquet')
        print(f'{start:%Y-%m}: {month.height:,} rows')


if __name__ == '__main__':
    inDirectory = sys.argv[1]
    outDirectory = sys.argv[2]
    main(inDirectory, outDirectory)
