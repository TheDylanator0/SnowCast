# Snowcast

Chance of snow for any town in the lower 48 states, from your terminal.

```
$ snow Duluth MN
Duluth, Minnesota
Snow is very likely Wed 12/23 (>99%). Chance of an inch or more: 97%.

             Any   1 in+   3 in+   6 in+  12 in+
Wed 12/23   >99%     97%     86%     50%      7%
Thu 12/24    96%     73%     21%      3%     <1%
...
```

Days with at least a 50% chance of any snow also get a snowfall estimate (example from Leadville, CO):

```
Snowfall    Estimate     Kuchera  Models        10:1  Models
Fri 12/25    0.87 in     1.22 in      11     0.51 in      12
Sun 12/27    0.76 in     1.02 in      10     0.49 in      11
Total        1.62 in     2.24 in             1.01 in
Estimate is the average of the Kuchera and 10:1 figures.
```

Snowcast reads 13 weather models, corrects each one's known snow bias, trusts the more accurate
ones more, and turns the result into a percentage. No account or API key is needed.

## Install

Needs Python 3.10 or newer. From a copy of this repository:

```
pip install .
```

## Use

```
snow Denver CO
snow "Oswego, NY"
snow 13126
```

Each day runs for 24 hours from 12:00 UTC (7 AM Eastern in winter) and is named for the morning it starts.

## Models

GFS, HRRR, NBM and RRFS (US), ECMWF IFS and AIFS (Europe), GEM and HRDPS (Canada), ICON (Germany), UKMET (UK),
Météo-France, JMA (Japan) and CMA GRAPES (China). HRRR, HRDPS and RRFS are only used about one day ahead.

RRFS is deliberately held to a quarter of the weight its record would earn, because
the calculation uses the new version that only became operational in late 2026. The setting is `TRUST` in `snowcast/config.py`.

## How it works

1. The training set pairs what each model predicted 1, 3 and 5 days ahead with the snow NOAA's analysis
   says fell, for random places and two-week periods since November 2024.
2. Each forecast is sorted into a setup: lake effect, mountain, marginal temperature, coastal storm,
   light cold (clipper) or cold storm.
3. Every model gets a bias correction and a trust weight for each setup and lead time. Setups with few
   past cases lean on the model's overall record.
4. The corrected blend becomes a probability curve that widens when the models disagree.

### Snowfall totals

For each day that reaches a 50% chance of any snow (`TOTAL_CHANCE` in `snowcast/config.py`), Snowcast averages two
versions of the models' snowfall:

- **10:1** counts ten inches of snow for each inch of liquid. All 13 models support it.
- **Kuchera** sets that ratio from the warmest temperature between the ground and 500 hPa. Every model
  except NBM supports it, because NBM has no temperatures aloft.

"Models" is how many covered that day, so it drops further out. The estimate is halfway between the two averages.
These are plain averages: unlike the odds, they are not bias-corrected, weighted or tested against observed
snow, so the two can disagree. GFS and GEM use their global versions here so HRRR and HRDPS are not counted twice.

## Accuracy

Trained on data before February 2026 and tested on 85 later days. "Simple vote" is the share of models
predicting that amount. The error is the Brier score, where lower is better.

| Snow in 24 hours | Snowcast error | Simple vote error | Difference (95% range) |
|---|---|---|---|
| Any (0.1 in) | 0.0492 | 0.0558 | 12% better (9 to 15) |
| 1 in or more | 0.0278 | 0.0293 | 5% better (3 to 7) |
| 3 in or more | 0.0114 | 0.0118 | 3% better (-3 to 7), not conclusive |
| 6 in or more | 0.0048 | 0.0048 | no clear difference |
| 12 in or more | 0.0013 | 0.0013 | too few cases (18) to tell |

The included model was then trained on all of the data, through mid-December 2026. RRFS had no archive
before the test cutoff, so these scores do not measure what it adds.

Known weak spots: the training data has few coastal storms, heavy cold storms and lake-effect events, so
be more skeptical there. Mid-range odds run a little high: "50%" for any snow happened 42% of the time.

**This is a hobby project, not an official forecast. For safety decisions, use [weather.gov](https://www.weather.gov).**

## Retrain

```
pip install ".[train]"
snow --train
```

This downloads any new two-week periods, prints a fresh accuracy report and saves a new model on your
computer. The first run takes an hour or more because of the data service's limits. Files go in `data/`
when running from a source checkout, otherwise in `~/.snowcast`. Set `SNOWCAST_HOME` to change that.

## Data and limits

- Forecasts and place search: [Open-Meteo](https://open-meteo.com) (CC BY 4.0). Its free service is for
  **non-commercial use** and allows 10,000 calls a day. A lookup uses about three,
  or about 18 when it estimates snowfall; Snowcast stays under the cap.
- Observed snowfall: [NOAA National Snowfall Analysis](https://www.nohrsc.noaa.gov/snowfall_v2/).
- State and lake outlines: [Natural Earth](https://www.naturalearthdata.com) (public domain).

The place you search for is sent to Open-Meteo. Nothing else about you is collected.

## Develop

```
pip install -e ".[dev]"
pytest
```

Code is under the [MIT License](LICENSE).
