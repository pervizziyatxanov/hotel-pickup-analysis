"""Summarize the observed Portugal data. Use --model for the adjusted comparison."""
import argparse
from pathlib import Path

import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parent
DATA = ROOT / "data"
BANDS = ["0-7", "8-30", "31-90", "91+"]
KEYS = ["hotel", "arrival_date_year", "arrival_date_month", "market_segment"]


def aggregate(path):
    raw = pd.read_csv(path, usecols=KEYS + ["lead_time", "is_canceled"])
    if raw.isna().any().any() or not raw.is_canceled.isin([0, 1]).all() or (raw.lead_time < 0).any():
        raise ValueError("Check source dimensions, lead times and binary cancellation flags")
    raw["lead_band"] = pd.cut(raw.lead_time, [-1, 7, 30, 90, np.inf], labels=BANDS)
    return raw.groupby(KEYS + ["lead_band"], observed=True).is_canceled.agg(
        bookings="size", cancelled="sum").reset_index()


def summary(df):
    if df.duplicated(KEYS + ["lead_band"]).any() or df.isna().any().any():
        raise ValueError("Missing value or duplicate cohort")
    if (not df.cancelled.between(0, df.bookings).all() or (df.bookings <= 0).any()
            or set(df.lead_band) != set(BANDS)):
        raise ValueError("Invalid cohort counts or lead bands")
    result = df.groupby("lead_band", observed=True)[["bookings", "cancelled"]].sum().reindex(BANDS)
    result["cancel_rate"] = result.cancelled / result.bookings
    return result


def adjusted_odds(df):
    import statsmodels.api as sm
    import statsmodels.formula.api as smf

    df = df.assign(rate=df.cancelled / df.bookings,
                   lead_band=pd.Categorical(df.lead_band, categories=BANDS))
    # Each row stands for a different number of bookings. Weight it accordingly.
    model = smf.glm("rate ~ C(lead_band) + C(hotel) + C(arrival_date_year) + "
                    "C(arrival_date_month) + C(market_segment)", data=df,
                    family=sm.families.Binomial(), freq_weights=df.bookings).fit()
    if not model.converged:
        raise ValueError("Logistic model did not converge")
    terms = [f"C(lead_band)[T.{band}]" for band in BANDS[1:]]
    odds = np.exp(pd.concat([model.params, model.conf_int()], axis=1).loc[terms])
    odds.columns = ["odds_ratio", "lower95", "upper95"]
    odds.index = pd.Index(BANDS[1:], name="lead_band")
    return odds


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("raw", type=Path, nargs="?", help="Optional original hotels.csv")
    parser.add_argument("--model", action="store_true", help="Fit the optional binomial model")
    args = parser.parse_args()
    path = DATA / "portugal.csv"
    df = aggregate(args.raw) if args.raw else pd.read_csv(path)
    rates = summary(df)
    if (rates.bookings.sum(), rates.cancelled.sum()) != (119390, 44224):
        raise ValueError("Source totals differ from the reviewed Portugal release")
    if args.raw:
        df.to_csv(path, index=False)
    rates.to_csv(DATA / "portugal_rates.csv", float_format="%.6f")
    print(rates)
    if args.model:
        odds = adjusted_odds(df)
        odds.to_csv(DATA / "adjusted_odds.csv", float_format="%.5f")
        print(odds)


if __name__ == "__main__":
    main()
