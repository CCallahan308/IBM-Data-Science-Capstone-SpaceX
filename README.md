# SpaceX Falcon 9 — First Stage Landing Prediction

**IBM Applied Data Science Capstone** · Christian G. Callahan

Predicting whether a Falcon 9 first stage will be recovered, and using that prediction
to estimate what a launch actually costs.

<p align="center">
  <img src="figures/eda_yearly_success.png" width="88%" alt="Annual landing success rate, 2010-2020">
</p>

---

## Why this matters

SpaceX lists a Falcon 9 launch at roughly **$62M**. Competitors quote upward of
**$165M**. The difference is not manufacturing efficiency — it is that SpaceX intends to
fly the first stage again. The booster is the dominant share of vehicle cost, so a
recovered stage converts a one-time capital expense into an amortised one.

That reduces the commercial question to something answerable from public data:

> Given payload mass, target orbit, launch site, and the booster's own history,
> will the first stage land?

A competitor bidding against SpaceX can observe every one of those inputs. A model that
predicts recovery tells that bidder whether SpaceX is amortising or expending the stage
on a given mission — and therefore where SpaceX's price floor sits for that contract.

## Dataset

| | |
|---|---|
| Launches | **90** Falcon 9 missions |
| Period | 2010-06-04 to 2020-11-05 |
| Outcome | **60 landed / 30 did not** (66.7% success) |
| Features | 81 after one-hot encoding |
| Sources | SpaceX REST API v4, Wikipedia launch log, IBM Skills Network datasets |

Falcon Heavy and multi-payload flights are excluded: a single-booster landing model
cannot represent a three-core recovery. Falcon 1 predates recovery attempts entirely.

## Pipeline

```
01_data_collection_api.py   SpaceX API v4 -> flatten rocket/payload/pad/core IDs
02_webscraping.py           Wikipedia launch log via BeautifulSoup + regex
03_data_wrangling.py        impute, binary-encode outcome, one-hot categoricals
04_eda_visualization.py     matplotlib / seaborn figures
05_eda_sql.py               SQLite, 11 analytical queries
06_folium_map.py            geospatial maps + haversine proximity
07_dash_app.py              interactive Plotly Dash dashboard
08_predictive_modeling.py   4 classifiers, GridSearchCV, confusion matrices
build_report.py             renders slides/deck.md -> 20-page PDF
```

Run everything with `run_all.ps1` (Windows) or `run_all.sh` (macOS/Linux). Details in
[Running it](#running-it).

---

## What the data shows

### Orbit is the sharpest discriminator

![Landing success rate by orbit type](figures/eda_success_by_orbit.png)

Three tiers emerge. ES-L1, GEO, HEO and SSO land reliably. LEO, ISS, PO and MEO occupy a
solid middle band. **GTO is the problem class**, sitting near a coin flip.

This is physics, not execution. Geostationary transfer demands a high-energy trajectory,
which leaves less propellant margin for boost-back and landing burns — the booster is
closer to expendable by design. Note the annotated `n=` counts: several perfect-score
orbits rest on a handful of flights.

### Payload mass matters less than it appears

![Payload mass vs orbit type](figures/eda_payload_orbit.png)

Heavy payloads concentrate in ISS and LEO, both of which land well. The intuitive
hypothesis — heavier payload means failed landing — is not supported. GTO payloads
cluster in a narrow 3,000-7,000 kg band with mixed outcomes, which is the confound to
watch: mass looks predictive only because it co-varies with orbit.

### Experience dominates site

![Flight number vs launch site](figures/eda_flightnumber_launchsite.png)

Failures cluster at low flight numbers across every site. Past roughly the first third of
the programme, failures become sparse. The landing problem was solved by iteration.

### Geography is a three-way constraint

![Launch site outcomes](figures/folium_site_clusters.png)

Every pad is coastal, in the southern United States, close to the equator. An equatorial
launch borrows more of Earth's rotational velocity; an over-water trajectory keeps spent
stages away from population.

![Site proximity to infrastructure](figures/folium_proximity_chart.png)

Rail and road sit close enough to move oversized stage hardware; cities are an order of
magnitude further out. The pattern repeats at all four sites, which is why `LaunchSite`
adds little independent predictive power once `Orbit` is in the model — the sites are not
meaningfully differentiated on the dimensions that affect landing.

Interactive versions: [`outputs/launch_sites_outcomes.html`](outputs/launch_sites_outcomes.html)
and [`outputs/site_proximity.html`](outputs/site_proximity.html).

### Volume and reliability rank differently

![Successful launches by site](figures/dash_success_pie.png)

KSC LC-39A leads on **both** landing rate (76.9%) and absolute successful landings (10),
despite CCAFS LC-40 flying twice as many missions (26) for 7 recoveries. Volume does not
convert to recoveries — CCAFS LC-40 carries the bulk of the early-era flights, when
landing was still unsolved.

---

## Modelling

Four classifiers, each tuned with `GridSearchCV` at `cv=10` on a `StandardScaler`-ed
feature matrix. Split is 80/20, `random_state=42`, **stratified on the target** — success
is strongly time-dependent, so an unstratified split can load the test set with early-era
failures and understate every model at once.

| Model | CV accuracy | Test accuracy | Precision | Recall | F1 |
|---|---|---|---|---|---|
| Logistic Regression | 0.8500 | 0.8333 | 0.800 | 1.000 | 0.889 |
| Support Vector Machine | 0.8500 | 0.8333 | 0.800 | 1.000 | 0.889 |
| **Decision Tree** | **0.8625** | **0.8889** | **0.917** | 0.917 | **0.917** |
| K-Nearest Neighbors | 0.8500 | 0.7778 | 0.750 | 1.000 | 0.857 |

![Confusion matrices](figures/model_confusion_matrices.png)

The **Decision Tree** wins on cross-validated accuracy and is the only model that gets
any real traction on the negative class. The other three predict "landed" almost
indiscriminately — note their perfect 1.000 recall paired with weak precision. On 18 test
launches they miss every failure they can afford to.

That error direction matters commercially. For a bidder estimating a competitor's cost
floor, false positives are the expensive mistake: they understate how often SpaceX has to
expend a stage.

### An important caveat on feature importance

![Top feature drivers](figures/model_feature_importance.png)

The tuned tree is `max_depth=2` and **86% of its importance sits on `LandingPad_None`**.

That feature is null exactly when no landing pad was assigned — which is to say, when no
recovery was attempted. 26 of 90 launches have it null, against 30 failures. The model is
substantially learning *"was a recovery attempted?"* rather than *"will an attempted
recovery succeed?"*

This is close to target leakage, and it is the most important limitation here. The
headline 88.9% accuracy is real against the historical record but overstates predictive
power on the question a bidder actually cares about: given that SpaceX is attempting
recovery, will it work? Re-running on the attempted-recovery subset only, with
`LandingPad` dropped, would be the honest next step and would almost certainly score
lower.

---

## Conclusions

- **Price from predicted recovery probability, not a flat rate.** High-confidence
  recoveries support quoting near the $62M floor; low-confidence missions should be
  costed with the first stage treated as expendable.
- **GTO is where the competitive gap narrows.** SpaceX's recovery advantage is weakest on
  high-energy transfer missions, so that is where an alternate provider's realistic
  pricing opportunity concentrates.
- **The model is honest about the easy cases and weak on the hard one.** It reliably
  identifies missions where recovery was never on the table. Discriminating success from
  failure *within* attempted recoveries is the harder problem and is not solved here.
- **Regime change limits extrapolation.** The training window spans a shift from routine
  failure to routine success. Accuracy on recent high-reuse missions is better than the
  headline suggests; accuracy on any novel configuration will be worse.

Full analysis: [`Data Science Capstone Project Report.pdf`](Data%20Science%20Capstone%20Project%20Report.pdf) (20 slides).

---

## Running it

**Windows** — creates the venv and installs dependencies itself:

```powershell
powershell -ExecutionPolicy Bypass -File .\run_all.ps1
```

**macOS / Linux:**

```bash
python3 -m venv .venv && source .venv/bin/activate
pip install -r requirements.txt
bash run_all.sh
```

Requires **Python 3.10+**. Re-run with `-SkipInstall` to skip the dependency step.
Serve the live dashboard with `python src/07_dash_app.py` (port 8050).

### Notes on the environment

**PDF rendering** tries WeasyPrint first, then falls back to headless Chromium (Edge,
Chrome, Brave). WeasyPrint needs GTK/Pango, which is awkward on Windows, so the browser
path is the expected route there. If neither is available the build still writes
`outputs/deck.html` for manual Print-to-PDF.

**Remote sources** all go through `src/fetch.py`, which retries transient failures
(429, 5xx, Cloudflare 520-525) with exponential backoff, does not retry 404s, and caches
every CSV into `data/` so re-runs are offline.

The community SpaceX API was
[archived read-only in June 2026](https://github.com/r-spacex/SpaceX-API) and now returns
Cloudflare 5xx intermittently. When stage 1 cannot reach it, it falls back to IBM's
hosted snapshot of the same dataset and records `"live_api": false` in
`data/api_summary.json`. **The results above were produced from that snapshot.**

**Folium map screenshots** need Chrome plus a matching chromedriver on `PATH`. Without
it, stage 6 logs a skip, still writes the interactive HTML, and the deck falls back to the
static proximity chart.

## Repository layout

```
src/                  pipeline stages 01-08 + config.py, fetch.py
build_report.py       slides/deck.md -> PDF
slides/deck.md        20-slide source, {{tokens}} filled from data/*.json at build time
data/                 raw CSVs and pipeline artifacts (JSON audit trail)
figures/              26 rendered PNGs
outputs/              interactive Folium maps
run_all.ps1 / .sh     full pipeline
```

No number in the deck or this README is typed by hand — `build_report.py` substitutes
them from the JSON the pipeline emits, so the write-up cannot drift from the code.
