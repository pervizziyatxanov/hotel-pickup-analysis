import pandas as pd

from pickup import pickup_curve, read_bookings


def test_cancelled_booking_leaves_the_books():
    df = pd.DataFrame({
        "month": [3, 3], "room_nights": [2, 4], "cancelled": [False, True],
        "arrival": pd.to_datetime(["2025-03-20", "2025-03-20"]),
        "booked_on": pd.to_datetime(["2025-03-01", "2025-02-01"]),
        "cancelled_on": pd.to_datetime([None, "2025-03-10"]),
    })
    curve = pickup_curve(df, days_out=(30, 0))
    assert curve.loc[3, 30] == 2.0
    assert curve.loc[3, 0] == 1.0


def test_curve_ends_at_one():
    assert (pickup_curve(read_bookings())[0].round(6) == 1).all()


def test_bad_room_counts_and_long_leads(tmp_path):
    import pytest
    path = tmp_path / "bookings.csv"
    row = pd.read_csv("data/bookings.csv").iloc[[0]].copy()
    row["booked_on"] = "2023-01-01"
    row["rooms"] = 0
    row.to_csv(path, index=False)
    with pytest.raises(ValueError, match="inconsistent"):
        read_bookings(path)
    row["rooms"] = 1
    row.to_csv(path, index=False)
    assert read_bookings(path).lead_bucket.iloc[0] == "91+"


def test_portugal_rates_use_bookings_as_weights():
    from portugal import summary
    raw = pd.read_csv("data/portugal.csv")
    rates = summary(raw)
    assert rates.bookings.sum() == 119390
    assert rates.cancelled.sum() == 44224
    assert rates.loc["91+", "cancel_rate"] == 25898 / 51131


def test_invalid_group_fails_before_modelling():
    import pytest
    from portugal import summary
    raw = pd.read_csv("data/portugal.csv")
    raw.loc[0, "cancelled"] = raw.loc[0, "bookings"] + 1
    with pytest.raises(ValueError, match="Invalid cohort"):
        summary(raw)
