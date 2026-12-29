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

Days with at least a 50% chance of any snow also get a snowfall estimate (example from the mountains near
Bryson City, NC):

```
Snow (in)    Estimate  Kuchera     Low-High  Models   10:1     Low-High  Models
Sun 12/27        3.08     3.68    1.46-6.46      10   2.78    0.99-4.92      11

WPC (in)      Average     10th     50th     90th
Sun 12/27        2.49     0.99     2.68     3.74
```

Snowcast reads 13 weather models, corrects each one's known snow bias, trusts the more accurate
ones more, and turns the result into a percentage. For the next three days it also mixes in the snow
probabilities from NOAA's Weather Prediction Center (WPC). No account or API key is needed.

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

Two commands show and clear model runs:

```
snow models    # the newest run of each model, and the WPC runs saved on this computer
snow clear     # delete the saved WPC runs
```

Only WPC maps are saved; the 13 models are downloaded fresh for every forecast. `snow clear` leaves the terrain,
training data and trained model alone. For models that join several grids, such as GFS, the run shown is the global one.

Each day runs for 24 hours from 12:00 UTC (7 AM Eastern in winter) and is named for the morning it starts.

## Models

GFS, HRRR, NBM and RRFS (US), ECMWF IFS and AIFS (Europe), GEM and HRDPS (Canada), ICON (Germany), UKMET (UK),
Météo-France, JMA (Japan) and CMA GRAPES (China). HRRR, HRDPS and RRFS only count on days they fully cover, which is
the first one to three. Past one day ahead they count less, because their archive is mostly one day ahead.

ECMWF IFS, AIFS and GFS gain weight with range, up to double what their record would earn at three days and beyond
(`MEDIUM_RANGE` in `snowcast/config.py`). In cross-validation this cut the error by about 0.4% at three and five days.
Extra weight for HRRR and HRDPS on day one made it worse, so they get only what they earn.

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

5. On days WPC covers, its own probabilities make up 20% of the final odds.

### Weather Prediction Center

WPC's [winter probabilities](https://www.wpc.ncep.noaa.gov/pwpf/wwd_accum_probs.php) combine its forecasters' snowfall
map with about 60 model runs, on a 2.5 km grid, twice a day. Snowcast reads its chances of 0.1, 1, 2, 4, 6 and
12 inches (3 inches is read between 2 and 4) and its 10th, 50th and 90th percentiles. If WPC cannot be reached, the
forecast uses the models alone and says so. The maps are about 2 MB per run, saved in `data/wpc` and deleted after
three days.

The 20% share is `WPC_WEIGHT` in `snowcast/config.py`. WPC keeps only two days of these maps, so the share was tested on
a close relative: local NWS forecasts with their 10th and 90th percentiles, over two winters. Change in error
from mixing in 20%:

| Snow in 24 hours | One day ahead | Three days ahead |
|---|---|---|
| Any (0.1 in) | 2.2% better (0.6 to 3.9) | 2.2% better (1.0 to 3.3) |
| 1 in or more | no clear difference | 2.0% better (1.0 to 3.0) |
| 3 in or more | no clear difference | no clear difference |
| 6 in or more | no clear difference | no clear difference |

A 50% share made one-day odds 5 to 11% worse, because the NWS probabilities ran high. The three-day figures flatter it a
little: the NWS forecasts used there were two days old, not three. WPC's own maps have not been scored.

### Snowfall totals

For each day that reaches a 50% chance of any snow (`TOTAL_CHANCE` in `snowcast/config.py`), Snowcast averages two
versions of the models' snowfall:

- **10:1** counts ten inches of snow for each inch of liquid. All 13 models support it.
- **Kuchera** sets that ratio from the warmest temperature between the ground and 500 hPa. Every model
  except NBM supports it, because NBM has no temperatures aloft.

"Models" is how many covered that day, so it drops further out. "Low-High" is the lowest and highest of them. The estimate is halfway between the two averages.
On days WPC covers, 20% of the estimate is WPC's average instead, worked out from its percentiles
(30% of the 10th, 40% of the 50th and 30% of the 90th).
These are plain averages: unlike the odds, they are not bias-corrected, weighted or tested against observed
snow, so the two can disagree. GFS and GEM use their global versions here so HRRR and HRDPS are not counted twice.

### Mountains and valleys

Odds are for the town's own elevation. Weather maps show the average height of a model's grid square, so a valley
town can look snowy on ECMWF and GFS maps when the snow is expected on the ridges above it. In a check of the southern
Appalachians over two winters, three days ahead, there were 24 cases where at least half the models showed snow at
grid height but no more than a quarter did at town height. It snowed in 2 of them.

So mountain towns get a second set of odds and snowfall totals for nearby high ground: the highest of 49 points within 10 miles, if it is at
least 1,000 ft above the town (`RIDGE_KM` and `RIDGE_RISE` in `snowcast/config.py`). It can miss the very top of a peak.

```
Nearby high ground: 5,900 ft, 10 mi north (town: 1,800 ft)
             Any   1 in+   3 in+   6 in+  12 in+
Sun 12/27    97%     85%     48%     13%      1%
```

Checked three days ahead on 24 ridges over six weeks in each of two winters:

| Ridges | Average chance of any snow | How often it snowed | Average chance of 1 in+ | How often |
|---|---|---|---|---|
| Southern Appalachians | 19% | 19% | 9% | 7% |
| Rockies | 23% | 23% | 11% | 12% |
| Northeast | 46% | 61% | 21% | 27% |

Odds run low in the Northeast mountains, for towns as well as ridges.

## Accuracy

Trained on data before February 2026 and tested on 85 later days. "Simple vote" is the share of models
predicting that amount. The error is the Brier score, where lower is better.

| Snow in 24 hours | Snowcast error | Simple vote error | Difference (95% range) |
|---|---|---|---|
| Any (0.1 in) | 0.0493 | 0.0558 | 12% better (8 to 15) |
| 1 in or more | 0.0279 | 0.0293 | 5% better (2 to 7) |
| 3 in or more | 0.0114 | 0.0118 | 3% better (-3 to 9), not conclusive |
| 6 in or more | 0.0048 | 0.0048 | no clear difference |
| 12 in or more | 0.0014 | 0.0013 | too few cases (18) to tell |

The included model was then trained on all of the data, through mid-December 2026. RRFS had no archive
before the test cutoff, so these scores do not measure what it adds.

Known weak spots: the training data has few coastal storms, heavy cold storms and lake-effect events, so
be more skeptical there. Mid-range odds run a little high: "50%" for any snow happened 43% of the time.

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
  about 15 more when it estimates snowfall and the same
  again for high ground. The first lookup of any town also uses 50
  to read the terrain, which is then saved; Snowcast stays under the cap.
- Observed snowfall: [NOAA National Snowfall Analysis](https://www.nohrsc.noaa.gov/snowfall_v2/).
- State and lake outlines: [Natural Earth](https://www.naturalearthdata.com) (public domain).

The place you search for is sent to Open-Meteo. Nothing else about you is collected.

## Develop

```
pip install -e ".[dev]"
pytest
```

## Contributing

Feel free to fork it, change it, do whatever you want with it; I don't really care. If you somehow find a vulnerability, reach out at [dylan@thedylanator.com](mailto:dylan@thedylanator.com). 
Feel free to open a PR if you have a meaningful change, but I can't guarantee I'll merge it.

Code is under the [MIT License](LICENSE).
