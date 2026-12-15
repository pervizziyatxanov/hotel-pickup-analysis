"""Synthetic reservations for two small hotels, arrivals in 2025."""
import numpy as np
import pandas as pd

rng = np.random.default_rng(2025)
N = 7800

months = np.arange(1, 13)
demand = np.array([.55, .6, .85, .9, 1.1, 1.25, 1.45, 1.5, 1.2, 1.0, .7, .9])
arrival = pd.to_datetime({"year": 2025, "month": rng.choice(months, N, p=demand / demand.sum()),
                          "day": 1})
arrival += pd.to_timedelta((rng.random(N) * arrival.dt.days_in_month).astype(int), unit="D")

hotel = rng.choice(["Old City", "Seaside"], N, p=[.55, .45])
channel = rng.choice(["direct", "online_agency", "corporate", "tour_operator"], N, p=[.24, .46, .18, .12])
typical_lead = pd.Series(channel).map({"direct": 24, "online_agency": 33, "corporate": 9, "tour_operator": 75})
lead = np.minimum(rng.gamma(1.6, typical_lead / 1.6).astype(int), 240)

p_cancel = pd.Series(channel).map({"direct": .07, "online_agency": .21, "corporate": .05, "tour_operator": .11})
p_cancel += np.clip(lead - 14, 0, 120) * .0016
cancelled = rng.random(N) < p_cancel

nights = 1 + rng.poisson(np.where(hotel == "Seaside", 2.4, 1.2))
base = np.where(hotel == "Seaside", 96, 118)
season = np.where(hotel == "Seaside", demand[arrival.dt.month - 1] ** .9, demand[arrival.dt.month - 1] ** .35)
adr = (base * season * rng.lognormal(0, .12, N)).round(2)

booked = arrival - pd.to_timedelta(lead, unit="D")
cancel_after = (rng.random(N) * (lead + 1)).astype(int)

df = pd.DataFrame({
    "hotel": hotel, "channel": channel, "booked_on": booked, "arrival": arrival,
    "nights": nights, "rooms": 1 + (rng.random(N) < .08), "adr_azn": adr,
    "cancelled_on": (booked + pd.to_timedelta(cancel_after, unit="D")).where(cancelled),
}).sort_values(["booked_on", "arrival"], ignore_index=True)
df.insert(0, "booking_id", np.arange(100001, 100001 + N))
df.to_csv("data/bookings.csv", index=False)
print(df.shape, cancelled.mean().round(3))
