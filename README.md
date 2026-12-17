# Hotel cancellations and booking pace

https://github.com/user-attachments/assets/ef3cb26b-8445-4305-b859-d6a8fc88de2c

**Two separate datasets.** The [Python analysis](portugal.py) uses statsmodels to estimate how cancellation odds for observed bookings in Portugal vary with booking lead time. A [separate analysis of simulated bookings](pickup.py) tracks the change in rooms booked as arrival approaches. The datasets are never pooled.

## 1. Observed reservations in Portugal, 2015–2017

How much of the forward calendar is likely to fall through? Among 119,390 reservations at two hotels, **50.65% of bookings made 91 or more days ahead were cancelled**, compared with **9.63%** for those made up to a week ahead.

| Days from booking to arrival | Bookings | Cancelled | Cancellation rate |
|---|---:|---:|---:|
| 0–7 | 19,746 | 1,902 | 9.63% |
| 8–30 | 18,960 | 5,283 | 27.86% |
| 31–90 | 29,553 | 11,141 | 37.70% |
| 91+ | 51,131 | 25,898 | 50.65% |

Review the mix of lead times when comparing two arrival periods. A month dominated by early reservations may lose more of its booked volume before check-in.

Run `python portugal.py` to recreate [the rates](data/portugal_rates.csv) from the [grouped data](data/portugal.csv). Each rate divides total cancellations by total reservations, giving each booking equal weight.

### Optional adjustment for differences in the booking mix

Run `python portugal.py --model` to fit a logistic regression with statsmodels. It compares groups at the same hotel, arrival month, year and market segment. Each grouped row carries its original booking count as a weight.

The [estimated cancellation odds](data/adjusted_odds.csv) for 91+ days were **7.46 times** those for 0–7 days (95% interval 7.06–7.88). Odds equal cancellations divided by bookings kept, whereas a cancellation rate divides by all bookings. The model assumes independent reservations for its intervals. Group bookings and differences in deposit policy warrant caution when interpreting the association.

**Source** — António, de Almeida & Nunes (2019), [Hotel booking demand datasets](https://doi.org/10.1016/j.dib.2018.11.126), via TidyTuesday, [CC BY 4.0](https://creativecommons.org/licenses/by/4.0/). To rebuild the extract from [hotels.csv](https://raw.githubusercontent.com/rfordatascience/tidytuesday/master/data/2020/2020-02-11/hotels.csv), use `python portugal.py hotels.csv --model`. This groups the records and bins lead times.

## 2. Synthetic booking pace, 2025

The [simulation](simulate.py) supplies 7,800 reservations at two fictional hotels. How many room nights were still on the books 30 days before arrival? February had **35%** of its eventual total on the books and August had **42%**.

![Simulated booking pace by arrival month](figures/pickup_curve.png)

Each cutoff includes bookings already made and still open that day. Some are cancelled later, so the ratio to the final volume can exceed 100%. The [monthly KPIs](data/monthly_kpis.csv) allocate every night of a stay to the arrival month. Calculating occupancy would require room inventory.

Online agencies show 24.5% cancellations and direct bookings 9.3%. The generator gives these channels different cancellation probabilities and lead times. Read the heatmap by lead time before comparing two channels.

![Cancellation rates within lead bands for synthetic bookings](figures/cancellations.png)

The permutation test shuffles cancellation flags across the two channels 5,000 times, keeping group sizes fixed. The observed gap was larger than every shuffled gap (corrected p = 0.0002). This exercise reflects the simulation assumptions and cannot identify a real channel effect.

## Run from this directory

```bash
python -m pip install -r requirements.txt
python portugal.py
python pickup.py
python -m pytest -q
```

Both datasets are included. Run `python simulate.py` only to regenerate the synthetic reservations. The descriptive reports work without fitting a model.
