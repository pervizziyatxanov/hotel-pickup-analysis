"""Booking pace and cancellation analysis. Run: python pickup.py"""
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import seaborn as sns

LEAD_BINS = [-1, 3, 14, 30, 60, 90, np.inf]
LEAD_LABELS = ["0-3", "4-14", "15-30", "31-60", "61-90", "91+"]


def read_bookings(path="data/bookings.csv"):
    df = pd.read_csv(path)
    for field in ("booked_on", "arrival", "cancelled_on"):
        df[field] = pd.to_datetime(df[field], format="%Y-%m-%d", errors="raise")
    if df.drop(columns="cancelled_on").isna().any().any():
        raise ValueError("Missing required booking value")
    if df.arrival.dt.year.nunique() != 1:
        raise ValueError("The booking pace report covers one arrival year at a time")
    if df.booking_id.duplicated().any():
        raise ValueError("Duplicate booking ID")
    bad = (df.booked_on > df.arrival) | (df.nights < 1) | (df.adr_azn <= 0)
    bad |= df.cancelled_on.notna() & ((df.cancelled_on < df.booked_on) | (df.cancelled_on > df.arrival))
    bad |= (df.rooms < 1) | ~np.isfinite(df.adr_azn)
    bad |= (df.rooms % 1 != 0) | (df.nights % 1 != 0)
    if bad.any():
        raise ValueError(f"{bad.sum()} inconsistent rows")
    df["lead_days"] = (df.arrival - df.booked_on).dt.days
    df["lead_bucket"] = pd.cut(df.lead_days, LEAD_BINS, labels=LEAD_LABELS)
    df["cancelled"] = df.cancelled_on.notna()
    df["room_nights"] = df.rooms * df.nights
    df["month"] = df.arrival.dt.month
    return df


def pickup_curve(df, days_out=(90, 60, 45, 30, 21, 14, 7, 3, 0)):
    """Share of each month's final room nights already on the books N days before arrival."""
    final = df[~df.cancelled].groupby("month").room_nights.sum()
    # Ratios are undefined when an entire arrival month has cancelled.
    if len(final) != df.month.nunique():
        raise ValueError("No final room nights for at least one arrival month")
    rows = {}
    for d in days_out:
        cutoff = df.arrival - pd.Timedelta(days=d)
        on_books = (df.booked_on <= cutoff) & ~(df.cancelled_on <= cutoff)
        rows[d] = df[on_books].groupby("month").room_nights.sum() / final
    return pd.DataFrame(rows).fillna(0).rename_axis(columns="days_before")


def monthly_kpis(df):
    stayed = df[~df.cancelled].assign(revenue=lambda x: x.room_nights * x.adr_azn)
    g = stayed.groupby(["hotel", "month"])[["room_nights", "revenue"]].sum()
    g["adr_azn"] = g.revenue / g.room_nights
    return g.round(2).reset_index()


def cancel_gap(df, a, b, n=5000, seed=0):
    """Permutation test for the difference in cancellation rate between two channels."""
    sub = df[df.channel.isin([a, b])]
    flag = sub.cancelled.to_numpy()
    size_a = (sub.channel == a).sum()
    if a == b or size_a == 0 or size_a == len(flag):
        raise ValueError("Choose two distinct channels with bookings")
    observed = flag[sub.channel == a].mean() - flag[sub.channel == b].mean()
    rng = np.random.default_rng(seed)
    hits = 0
    for _ in range(n):
        shuffled = rng.permutation(flag)
        hits += abs(shuffled[:size_a].mean() - shuffled[size_a:].mean()) >= abs(observed)
    return observed, (hits + 1) / (n + 1)


def draw(df, out):
    fig, ax = plt.subplots(figsize=(8, 4.5))
    curve = pickup_curve(df).loc[[2, 5, 8, 11]].T
    curve.columns = ["Feb", "May", "Aug", "Nov"]
    curve.plot(ax=ax, marker="o")
    ax.invert_xaxis()
    ax.set(xlabel="days before arrival", ylabel="share of final room nights", title="Booking pace · simulated 2025 arrivals")
    fig.tight_layout()
    fig.savefig(out / "pickup_curve.png", dpi=130)
    plt.close(fig)

    grid = df.pivot_table(index="channel", columns="lead_bucket", values="cancelled",
                          aggfunc="mean", observed=False)
    fig, ax = plt.subplots(figsize=(8, 3.8))
    sns.heatmap(grid, annot=True, fmt=".0%", cmap="rocket_r", ax=ax, cbar=False)
    ax.set(title="Cancellation rate by channel and lead time (days) · simulated", xlabel="", ylabel="")
    fig.tight_layout()
    fig.savefig(out / "cancellations.png", dpi=130)
    plt.close(fig)


def main():
    out = Path("figures")
    out.mkdir(exist_ok=True)
    df = read_bookings()
    draw(df, out)
    monthly_kpis(df).to_csv("data/monthly_kpis.csv", index=False)
    print(df.groupby("channel")[["cancelled", "lead_days"]].mean().round(3))
    print(df.groupby("lead_bucket", observed=False).cancelled.mean().round(3))
    print(pickup_curve(df).loc[[2, 8]].round(2))
    for pair in [("online_agency", "direct"), ("direct", "corporate")]:
        gap, p = cancel_gap(df, *pair)
        print(f"{pair[0]} vs {pair[1]}: {gap:+.3f}, p={p:.4f}")


if __name__ == "__main__":
    main()
