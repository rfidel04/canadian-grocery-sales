import os
import sys

import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
import pandas as pd
import polars as pl
from scipy import stats
from statsmodels.stats.multicomp import pairwise_tukeyhsd

ANALYSIS_START = '2024-07-11'  # full catalogue recording start

# Windows in days before the sale.
normalStart, normalEnd = 30, 8
presaleStart, presaleEnd = 7, 1

# Min observations to keep a product.
MIN_OBSERVATIONS = 60

# Threshold for determining if its a fake sale
FAKE_THRESHOLD = 0.99


def fmt_p(p):
    # if p underflows to 0.0, report a bound instead
    return f'{p:.3g}' if p > 0 else '< 1e-300'


def load_prices(cleanDirectory):
    # Scan monthly Parquet files. Sort by vendor, product_id and date, drop products with few observations.
    prices = (
        pl.scan_parquet(f'{cleanDirectory}/*.parquet')
        .filter(pl.col('date') >= pl.lit(ANALYSIS_START).str.to_date())
    )
    # Count rows per product and keep those with enough observations
    counts = (
        prices
        .group_by(['vendor', 'product_id'])
        .agg(pl.len().alias('n_obs'))
        .filter(pl.col('n_obs') >= MIN_OBSERVATIONS)
    )
    return ( #return filtered products
        prices
        .join(counts.select(['vendor', 'product_id']), on=['vendor', 'product_id'], how='inner')
        .sort(['vendor', 'product_id', 'date'])
    )


def find_sales(prices):
    # Keep only the first day of each sale.
    df = prices.select(
        ['vendor', 'product_id', 'date', 'current_price', 'old_price', 'on_sale']
    ).to_pandas()

    # check on_sale flag from day before
    df['prev_on_sale'] = df.groupby(['vendor', 'product_id'])['on_sale'].shift(1)

    # Sale starts when today is on sale and yesterday wasnt
    events = df.loc[
        df['on_sale'] & (df['prev_on_sale'] == False)
    ].drop(columns=['prev_on_sale'])

    return pl.from_pandas(events)


def window_median(events, prices, startDays, endDays, outName):
    # Get the median price of the past window for a product in sale
    hist = prices.select(
        'vendor',
        'product_id',
        pl.col('date').alias('hist_date'),
        pl.col('current_price').alias('hist_price'),
    )

    return (
        events.select(['vendor', 'product_id', 'date'])
        # join sale to that products price history
        .join(hist, on=['vendor', 'product_id'], how='inner')
        # keep only dates between startDays and endDays before the sale
        .filter(
            pl.col('hist_date').is_between(
                pl.col('date') - pl.duration(days=startDays),
                pl.col('date') - pl.duration(days=endDays),
            )
        )
        # median of past prices
        .group_by(['vendor', 'product_id', 'date'])
        .agg(pl.col('hist_price').median().alias(outName))
    )


def add_price_windows(events, prices):
    normal = window_median(
        events, prices, normalStart, normalEnd, 'normal_price'
        # median of prices on [-30, -8] days before sale
    )
    presale = window_median(
        events, prices, presaleStart, presaleEnd, 'presale_price'
        # median of prices on [-7, -1] days before sale
    )
    return (
        events
        .join(normal, on=['vendor', 'product_id', 'date'], how='left')
        .join(presale, on=['vendor', 'product_id', 'date'], how='left')
        .filter(
            pl.col('normal_price').is_not_null()
            & pl.col('presale_price').is_not_null()
        )
    )


def label_events(events):
    # Add fake_sale and discount_depth used by several tests/figures.
    return events.with_columns(
        fake_sale=pl.col('current_price') >= pl.col('normal_price') * FAKE_THRESHOLD,
        discount_depth=(
            (pl.col('normal_price') - pl.col('current_price'))
            / pl.col('normal_price')
        ),
    )


def test_price_inflation(events):
    # Check whether price was increased before the sale
    print('\n===Price raised before the sale?===')
    inflationEvents = events.to_pandas()
    inflationEvents['presale_change'] = 'unchanged'
    raised = inflationEvents['presale_price'] > inflationEvents['normal_price']
    lowered = inflationEvents['presale_price'] < inflationEvents['normal_price']
    inflationEvents.loc[raised, 'presale_change'] = 'raised'
    inflationEvents.loc[lowered, 'presale_change'] = 'lowered'

    nTotal = len(inflationEvents)
    counts = inflationEvents['presale_change'].value_counts()
    for label in ('raised', 'lowered', 'unchanged'):
        n = int(counts.get(label, 0))
        print(f'  {label:9s} {n:,} / {nTotal:,} = {n / nTotal:.3f}')
    print(f'  median(presale - normal) = '
          f'{(inflationEvents["presale_price"] - inflationEvents["normal_price"]).median():.4f}')

    chi2, p, dof, _ = stats.chi2_contingency(
        pd.crosstab(inflationEvents['vendor'], inflationEvents['presale_change'])
    )
    print(f'  retailer x presale_change: chi2={chi2:.4g}, dof={dof}, p={fmt_p(p)}')
    return inflationEvents


def test_real_discount(events):
    # Check if sale price is lower than the normal price
    print('\n===Is the sale price below normal? ===')
    discountEvents = label_events(events).to_pandas()

    nFake = int(discountEvents['fake_sale'].sum())
    nTotal = len(discountEvents)
    print(f'  fake sales : {nFake:,} / {nTotal:,} events = {nFake / nTotal:.3f}')
    print(f'  median(normal - sale) = 'f'{(discountEvents["normal_price"] - discountEvents["current_price"]).median():.4f}')

    chi2, p, dof, _ = stats.chi2_contingency(
        pd.crosstab(discountEvents['vendor'], discountEvents['fake_sale'])
    )
    print(f'  retailer x fake: chi2={chi2:.4g}, dof={dof}, p={fmt_p(p)}')
    return discountEvents


def test_retailer_differences(events):
    # Check if retailers differ on fake sales
    print('\n===Do retailers differ? ===')
    retailerEvents = label_events(events).to_pandas()

    contingency = pd.crosstab(retailerEvents['vendor'], retailerEvents['fake_sale'])
    contingency.index.name = 'retailer'
    chi2, pChi, dof, _ = stats.chi2_contingency(contingency)
    print('Chi-squared: retailer × fake-sale')
    print(contingency.rename(columns={False: 'real', True: 'fake'}))
    print(f'  chi2={chi2:.4g}, dof={dof}, p={fmt_p(pChi)}')

    groups = [
        g['discount_depth'].dropna().values
        for _, g in retailerEvents.groupby('vendor')
    ]
    levStat, levP = stats.levene(*groups)
    print(f'\nLevene equal-variance: stat={levStat:.4g}, p={fmt_p(levP)}')

    sample = retailerEvents['discount_depth'].dropna().sample(
        n=min(5000, len(retailerEvents)), random_state=0
    )
    ntStat, ntP = stats.normaltest(sample)
    print(f'normaltest (n={len(sample)} sample): '
          f'stat={ntStat:.4g}, p={fmt_p(ntP)}')

    fStat, anovaP = stats.f_oneway(*groups)
    print(f'\nANOVA: F={fStat:.4g}, p={fmt_p(anovaP)}')
    print(f'n={len(retailerEvents)}')


    print('\nTukey HSD on discount depth:')
    tukey = pairwise_tukeyhsd(
        retailerEvents['discount_depth'], retailerEvents['vendor'], alpha=0.05
    )
    print(tukey.summary())


def make_figures(events, outDirectory):
    """Save the three headline figures."""
    figureEvents = label_events(events).with_columns(
        inflation=pl.col('presale_price') - pl.col('normal_price'),
    ).to_pandas()

    # Distribution of (presale - normal)
    fig, ax = plt.subplots()
    # Remove outliers
    ax.hist(figureEvents['inflation'], bins=80, range=(-5, 5))
    # Using log scale so the tails are visible, since a big part fall near $0
    ax.set_yscale('log')
    ax.axvline(0, color='black', linestyle='--', label='no change')
    ax.set_xlabel('presale - normal ($)')
    ax.set_ylabel('sale events')
    ax.set_title('Was the price raised before the sale?')
    ax.legend()
    fig.tight_layout()
    fig.savefig(f'{outDirectory}/presale_vs_normal.png')
    plt.close(fig)

    # Fake-sale rate by retailer
    fakeRates = (
        figureEvents.groupby('vendor')['fake_sale']
        .mean()
        .sort_values(ascending=False)
    )
    fig, ax = plt.subplots()
    ax.bar(fakeRates.index, fakeRates.values)
    ax.set_ylabel('fake-sale rate')
    ax.set_title(f'Fake sales by retailer (sale >= {FAKE_THRESHOLD:.0%} of normal)')
    ax.tick_params(axis='x', rotation=30)
    fig.tight_layout()
    fig.savefig(f'{outDirectory}/fake_sale_rate_by_retailer.png')
    plt.close(fig)

    # Boxplot of discount depth by retailer
    vendorOrder = (
        figureEvents.groupby('vendor')['discount_depth']
        .median()
        .sort_values()
        .index.tolist()
    )

    depthByVendor = [
        figureEvents.loc[figureEvents['vendor'] == v, 'discount_depth']
        for v in vendorOrder
    ]
    fig, ax = plt.subplots()
    ax.boxplot(depthByVendor, tick_labels=vendorOrder, showfliers=False)
    ax.axhline(0, color='black', linestyle='--')
    ax.set_ylabel('discount depth (normal - sale) / normal')
    ax.set_title('Discount depth by retailer')
    ax.tick_params(axis='x', rotation=30)
    fig.tight_layout()
    fig.savefig(f'{outDirectory}/discount_depth_by_retailer.png')
    plt.close(fig)



def main(cleanDirectory, outDirectory):
    os.makedirs(outDirectory, exist_ok=True)

    prices = load_prices(cleanDirectory).collect()
    events = find_sales(prices)
    events = add_price_windows(events, prices)

    print(f'sale events: {events.height:,}')

    test_price_inflation(events)
    test_real_discount(events)
    test_retailer_differences(events)
    make_figures(events, outDirectory)


if __name__ == '__main__':
    cleanDirectory = sys.argv[1]
    outDirectory = sys.argv[2]
    main(cleanDirectory, outDirectory)
