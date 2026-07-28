<!--
Slide source for "Data Science Capstone Project Report.pdf".
Slides are separated by a line containing only `---`.
Tokens in {{double braces}} are substituted at build time from data/*.json so no
figure in this deck is a number the pipeline did not actually produce.
Run `python build_report.py` from the repo root to render.
-->

# IBM Applied Data Science Capstone
## SpaceX Falcon 9 Launch Landing Prediction

**Christian G. Callahan**

{{build_date}}

Repository: <https://github.com/CCallahan308/IBM-Data-Science-Capstone-SpaceX>

<div class="subtle">Predicting first-stage recovery to price a launch</div>

---

## Executive Summary

**Data sources.** {{n_launches}} Falcon 9 records pulled from the SpaceX REST API v4
(`/launches/past`), enriched with a pinned Wikipedia revision of the Falcon 9 launch log
scraped via BeautifulSoup.

**Methods.** Pandas wrangling with mean imputation and one-hot encoding; EDA in
Matplotlib and Seaborn; SQL aggregation in SQLite; geospatial analysis in Folium;
an interactive Plotly Dash dashboard; and four Scikit-learn classifiers tuned with
10-fold `GridSearchCV`.

**Findings.**

- Overall landing success rate is **{{success_rate}}**, and the trend is strongly
  positive over time — recovery is now the expected outcome, not the exception.
- **Orbit is the sharpest discriminator.** ES-L1, GEO, HEO and SSO missions land
  reliably; GTO sits near a coin flip.
- **Payload mass matters less than reuse history.** `ReusedCount` and `Block` carry
  more signal than raw mass across the tested feature set.
- The champion model, **{{champion}}**, reaches **{{champion_test_acc}}** accuracy on
  the held-out test split ({{n_test}} launches) at **{{champion_recall}}** recall on
  successful landings.

**Recommendation.** Treat predicted landing probability as a direct input to launch
pricing. High-confidence recoveries justify quoting near the $62M floor; GTO-class
missions with a low-reuse booster should be priced with the stage treated as expendable.

---

## Introduction

### Business context

SpaceX lists a Falcon 9 launch at roughly **$62M**. Competitors quote upward of
**$165M**. The difference is not manufacturing efficiency; it is that SpaceX intends to
fly the first stage again. The first stage is the dominant share of vehicle cost, so a
recovered booster converts a one-time capital expense into an amortised one.

That makes the commercial question narrow and answerable:

> Given payload mass, target orbit, launch site, and the booster's own reuse history,
> will the first stage land?

### Why it matters to a bidder

An alternate provider bidding against SpaceX cannot see internal cost structure, but it
can observe the same public launch parameters. A model that predicts recovery lets that
bidder infer whether SpaceX is amortising or expending the stage on a given mission,
and therefore where SpaceX's price floor sits for that specific contract.

### Analytical objective

Build a supervised classifier over public launch data that outputs landing success
probability, identify which parameters drive it, and translate the result into a
pricing recommendation.

---

## Data Collection — SpaceX REST API

`GET https://api.spacexdata.com/v4/launches/past`

The launches endpoint returns IDs rather than nested objects, so each record requires
follow-up resolution before it can be flattened into a row.

```
/launches/past
   |-- rocket ------> /rockets/{id}      -> BoosterVersion
   |-- payloads[] --> /payloads/{id}     -> PayloadMass, Orbit
   |-- launchpad ---> /launchpads/{id}   -> LaunchSite, Latitude, Longitude
   +-- cores[] -----> /cores/{id}        -> Block, ReusedCount, Serial
        (inline)                          -> Flights, GridFins, Reused, Legs,
                                             LandingPad, landing_success, landing_type
```

**Extracted features.** `FlightNumber`, `Date`, `BoosterVersion`, `PayloadMass`,
`Orbit`, `LaunchSite`, `Outcome`, `Flights`, `GridFins`, `Reused`, `Legs`,
`LandingPad`, `Block`, `ReusedCount`, `Serial`, `Longitude`, `Latitude`.

**Filters applied.** Falcon Heavy and multi-payload flights are dropped — a
single-booster landing model cannot represent a three-core recovery. Falcon 1 is
excluded because no recovery was attempted. `FlightNumber` is then renumbered
1..N over the surviving Falcon 9 set. Result: **{{n_launches}} launches**
spanning {{date_range}}.

<div class="src">Source: <code>src/01_data_collection_api.py</code> · https://github.com/CCallahan308/IBM-Data-Science-Capstone-SpaceX</div>

---

## Data Collection — Web Scraping

Wikipedia carries narrative landing outcomes and customer annotations the API omits.
The revision is **pinned by `oldid`** so the table schema cannot drift between runs.

```
requests.get(wiki_url + "&oldid=1027686922")
        |
        v
BeautifulSoup(html, "lxml")
        |
        +-- find_all("table", class_="wikitable")
        |      filter: header row starts with "Flight No."
        |
        +-- per row: zip(headers, cells)
        |      skip sub-rows carrying only mission commentary
        |
        +-- clean(cell)
        |      NFKD normalise -> strip \xa0
        |      regex \[\d+\]  -> drop citation markers
        |      collapse whitespace
        |
        +-- parse_mass("15,600 kg") -> 15600.0
               regex ([\d,]+(?:\.\d+)?)\s*kg
               "~", "Unknown", blank -> None
        |
        v
data/spacex_web_scraped.csv
```

**Columns recovered.** `FlightNo`, `Date`, `BoosterVersion`, `LaunchSite`, `Payload`,
`PayloadMass`, `Orbit`, `Customer`, `LaunchOutcome`, `BoosterLanding`.

The scraped `BoosterLanding` text is the cross-check on the API-derived `Outcome`
field; disagreement between the two flags a record for manual review.

<div class="src">Source: <code>src/02_webscraping.py</code> · https://github.com/CCallahan308/IBM-Data-Science-Capstone-SpaceX</div>

---

## Data Wrangling

### 1. Null handling

`PayloadMass` is missing wherever the customer never disclosed it. Launches are scarce,
so rows are retained and the column is **mean-imputed at {{payload_mean}} kg** —
this preserves the column centre and avoids discarding otherwise complete records.

`LandingPad` is null for RTLS and ocean attempts. That absence is **meaningful, not
missing**, so it is encoded as its own `"None"` level rather than imputed. Rows with a
null `Orbit`, `LaunchSite`, or `Block` are dropped outright.

### 2. Target encoding

The API expresses outcome as a `landing_success landing_type` pair. It is collapsed to a
binary label:

| Raw `Outcome` | `Class` |
|---|---|
| `True ASDS`, `True RTLS`, `True Ocean` | **1** — booster recovered |
| `False ASDS`, `False Ocean`, `False RTLS` | **0** — recovery attempted, failed |
| `None None`, `None ASDS` | **0** — no recovery attempt |

Resulting balance: **{{class_balance}}**, a success rate of **{{success_rate}}**.

### 3. Categorical encoding

`Orbit`, `LaunchSite`, `LandingPad`, and `Serial` are one-hot encoded; `GridFins`,
`Reused`, and `Legs` are cast from boolean to `int`. Final design matrix:
**{{n_features}} features**.

<div class="src">Source: <code>src/03_data_wrangling.py</code> · https://github.com/CCallahan308/IBM-Data-Science-Capstone-SpaceX</div>

---

## EDA Methodology

The goal of the visual pass is to find which flight parameters separate the two
classes before committing to a model, and to catch any structure that would make a
naive train/test split misleading.

| Question | Visual | Library |
|---|---|---|
| Does success improve with flight experience? | Scatter, FlightNumber × LaunchSite | Seaborn |
| Do heavy payloads fail more? | Scatter, PayloadMass × LaunchSite | Seaborn |
| Which orbits are recoverable? | Horizontal bar, success rate by orbit | Matplotlib |
| Did orbit mix change over time? | Scatter, FlightNumber × Orbit | Seaborn |
| Is mass confounded with orbit? | Scatter, PayloadMass × Orbit | Seaborn |
| Is the trend real or noise? | Line, annual success rate | Matplotlib |
| Which numerics correlate with the target? | Heatmap, Pearson correlation | Seaborn |

**Encoding convention.** Every scatter uses a single consistent hue map —
teal for `Class = 1` (landed), red for `Class = 0` (did not land) — so the reader
learns the mapping once and carries it through all seven figures.

**Key structural finding.** `FlightNumber` is a proxy for calendar time, and success
climbs steeply with it. Any evaluation split must be **stratified on `Class`** so the
test set is not accidentally loaded with early-era failures.

<div class="src">Source: <code>src/04_eda_visualization.py</code> · https://github.com/CCallahan308/IBM-Data-Science-Capstone-SpaceX</div>

---

## SQL Methodology

The launch log is loaded into an in-process **SQLite** database as table `SPACEXTBL`,
giving a declarative surface for the aggregation questions that are awkward in Pandas.

```python
con = sqlite3.connect("data/spacex.db")
pd.read_csv(SPACEX_CSV).to_sql("SPACEXTBL", con, index=False)
```

**Schema.** `Date`, `Time_UTC`, `Booster_Version`, `Launch_Site`, `Payload`,
`PAYLOAD_MASS__KG_`, `Orbit`, `Customer`, `Mission_Outcome`, `Landing_Outcome`.

**Query classes exercised.**

- *Cardinality* — `SELECT DISTINCT Launch_Site`
- *Pattern match* — `WHERE Launch_Site LIKE 'CCA%'`
- *Aggregation* — `SUM(PAYLOAD_MASS__KG_) WHERE Customer = 'NASA (CRS)'`,
  `AVG(...) WHERE Booster_Version = 'F9 v1.1'`
- *Extremum* — `MIN(Date)` for first ground-pad success; correlated subquery on
  `MAX(PAYLOAD_MASS__KG_)`
- *Range filter* — `PAYLOAD_MASS__KG_ BETWEEN 4000 AND 6000` on drone ship successes
- *Date arithmetic* — `substr(Date, 6, 2)` to bucket 2015 failures by month
- *Ranked grouping* — `GROUP BY Landing_Outcome ORDER BY COUNT(*) DESC` over
  2010-06-04 to 2017-03-20
- *Conditional aggregation* — `SUM(CASE WHEN Landing_Outcome LIKE 'Success%' ...)`
  for per-site success counts

All {{n_queries}} result sets are serialised to `data/sql_results.json` and rendered to
table images in `figures/`. Slides 13 and 14 embed the five most decision-relevant;
the remainder ship with the repository as an appendix. Nothing is retyped.

<div class="src">Source: <code>src/05_eda_sql.py</code> · https://github.com/CCallahan308/IBM-Data-Science-Capstone-SpaceX</div>

---

## Interactive Analytics Architecture

### Folium — geospatial layer

```
folium.Map(location=NASA_JSC, zoom_start=5, tiles="cartodbpositron")
  |-- MousePosition()                 live lat/long readout
  |-- MarkerCluster()                 one CircleMarker per launch,
  |                                   green = landed, red = did not
  |-- DivIcon labels                  per-site success rate overlay
  +-- PolyLine + haversine()          site -> coastline / railway /
                                      highway / nearest city
```

Distances are computed with a great-circle **haversine** function rather than
read off the map, so slide 16 reports metres-accurate figures.

### Plotly Dash — dashboard layer

```
Dash(__name__)
  |
  |-- dcc.Dropdown  id="site-dropdown"        [ALL | CCAFS LC-40 | ...]
  |-- dcc.Graph     id="success-pie-chart"      <-- callback 1
  |-- dcc.RangeSlider id="payload-slider"       0 - 10,000 kg, step 1,000
  +-- dcc.Graph     id="success-payload-scatter-chart"  <-- callback 2

callback 1: Input(site) ................... -> Output(pie figure)
callback 2: Input(site), Input(payload) ... -> Output(scatter figure)
```

The two callbacks share the site dropdown, so selecting a site re-renders the pie as an
outcome breakdown *for that site* while simultaneously filtering the scatter. The app
serves on `:8050`; `--export` writes the static slide figures without serving.

<div class="src">Sources: <code>src/06_folium_map.py</code>, <code>src/07_dash_app.py</code> · https://github.com/CCallahan308/IBM-Data-Science-Capstone-SpaceX</div>

---

## EDA Results — Launch Site Effects

![Flight Number vs. Launch Site](../figures/eda_flightnumber_launchsite.png)

![Payload Mass vs. Launch Site](../figures/eda_payload_launchsite.png)

**Takeaways**

- **Experience dominates.** Failures cluster in the low flight numbers across every
  site. Past roughly the first third of the program, red points become sparse — the
  landing problem was solved by iteration, not by site selection.
- **CCAFS SLC-40 carries the volume.** It has the most launches and therefore the most
  raw failures, but its *rate* is not materially worse once early flights are excluded.
- **VAFB SLC-4E flies no heavy payloads.** No launch above ~10,000 kg originates there,
  so payload mass and launch site are partially confounded — a caution for any model
  that treats them as independent.
- **Payload mass alone does not separate the classes.** Successes and failures overlap
  heavily across the mass range at every site, which is the first indication that orbit,
  not mass, is the real driver.

<div class="src">Source: <code>src/04_eda_visualization.py</code> · https://github.com/CCallahan308/IBM-Data-Science-Capstone-SpaceX</div>

---

## EDA Results — Orbit Effects

![Landing Success Rate by Orbit Type](../figures/eda_success_by_orbit.png)

![Flight Number vs. Orbit Type](../figures/eda_flightnumber_orbit.png)

**Takeaways**

- **Three tiers emerge.** ES-L1, GEO, HEO and SSO sit at or near 100% success. LEO, ISS,
  PO and MEO occupy a solid middle band. **GTO is the problem class**, hovering near 50%.
- **GTO is physics, not execution.** Geostationary transfer demands a high-energy
  trajectory, which leaves less propellant margin for boost-back and landing burns. The
  booster is closer to expendable by design.
- **Sample size caveat.** Several perfect-score orbits rest on a handful of flights;
  the annotated `n=` counts on the bar chart are there to stop the reader over-reading
  a 100% built on two launches.
- **LEO improves with flight number; GTO does not.** The scatter shows LEO success
  filling in as the program matures while GTO stays mixed throughout, reinforcing that
  the GTO penalty is structural rather than a learning curve.

<div class="src">Source: <code>src/04_eda_visualization.py</code> · https://github.com/CCallahan308/IBM-Data-Science-Capstone-SpaceX</div>

---

## EDA Results — Payload and Temporal Trend

![Payload Mass vs. Orbit Type](../figures/eda_payload_orbit.png)

![Annual Landing Success Rate](../figures/eda_yearly_success.png)

**Takeaways**

- **Heavy payloads concentrate in ISS and LEO**, both of which land well. The naive
  hypothesis "heavier payload means failed landing" is not supported — heavy LEO
  missions succeed routinely.
- **GTO payloads cluster in a narrow 3,000-7,000 kg band** and carry mixed outcomes,
  which is exactly the confound to watch: mass appears predictive only because it
  co-varies with orbit.
- **The temporal trend is unambiguous.** Annual success climbs from a near-zero
  baseline in the earliest years to a consistently high plateau, with the steepest
  improvement in the middle of the program.
- **Implication for modeling.** Because success is so strongly time-dependent,
  `FlightNumber` will behave as a powerful but partly spurious predictor. It is retained,
  but feature importance on slide 20 is read with that in mind.

<div class="src">Source: <code>src/04_eda_visualization.py</code> · https://github.com/CCallahan308/IBM-Data-Science-Capstone-SpaceX</div>

---

## SQL Results — Sites, Payloads, and Success Counts

![Distinct launch sites](../figures/sql_distinct_sites.png)

![Total payload mass carried for NASA (CRS)](../figures/sql_nasa_payload.png)

![Successful landings by launch site](../figures/sql_success_by_site.png)

**Reading the output**

- The distinct-site query confirms the launch programme runs from a small fixed set of
  pads, which is why `LaunchSite` one-hot encodes to only a handful of columns.
- The NASA (CRS) aggregate isolates a single high-volume customer's cumulative payload —
  the resupply contract is a material share of total mass lifted.
- The per-site table pairs total launches against successful landings via conditional
  aggregation, so raw counts and rates can be compared side by side. The site with the
  most failures is also the site with the most launches; volume, not pad quality,
  explains the ranking.

<div class="src">Source: <code>src/05_eda_sql.py</code> · https://github.com/CCallahan308/IBM-Data-Science-Capstone-SpaceX</div>

---

## SQL Results — Drone Ship Payloads and Ranked Outcomes

![Boosters with drone ship success and payload 4000-6000 kg](../figures/sql_drone_ship_4to6k.png)

![Landing outcomes ranked, 2010-06-04 to 2017-03-20](../figures/sql_ranked_outcomes_2010_2017.png)

**Reading the output**

- **Drone ship recoveries in the 4,000-6,000 kg band** identify the specific booster
  serials that landed at sea under meaningful payload. This is the operational envelope
  where recovery is neither trivial nor impossible, and therefore where a prediction
  carries the most commercial value.
- **The 2010-2017 ranked outcome table is the historical baseline.** In that window
  no-attempt and failure outcomes together dominate the distribution; successful
  recoveries are the minority category.
- Contrast that against the annual trend on slide 12: the ranked table describes the
  era *before* recovery was routine. Any model trained across the full history is
  learning that regime change, which is why `FlightNumber` and `Block` carry so much
  weight in the fitted trees.

<div class="src">Source: <code>src/05_eda_sql.py</code> · https://github.com/CCallahan308/IBM-Data-Science-Capstone-SpaceX</div>

---

## Geospatial Analysis — Launch Site Outcomes

![Folium marker clusters colour-coded by landing outcome](../figures/folium_site_clusters.png)

**Observations**

- All launch sites sit on a **coast**, and all are in the **southern United States**,
  close to the equator. Both are deliberate: an equatorial launch borrows more of
  Earth's rotational velocity, and an over-water trajectory keeps spent stages and
  failure debris away from population.
- Marker clusters expand on zoom into individual launches, green for a recovered
  booster and red for a lost one, with each site's overall success rate rendered
  inline on the map.
- The east coast complex (**CCAFS SLC-40 / LC-40 and KSC LC-39A**) handles the bulk of
  the manifest. **VAFB SLC-4E** on the west coast serves polar and sun-synchronous
  missions, which is why its payload profile on slide 10 looks so different.
- Cluster density makes the volume asymmetry immediately legible in a way the
  per-site bar charts do not.

<div class="src">Source: <code>src/06_folium_map.py</code> · Interactive: <code>outputs/launch_sites_outcomes.html</code> · https://github.com/CCallahan308/IBM-Data-Science-Capstone-SpaceX</div>

---

## Geospatial Analysis — Proximity and Safety Corridors

![Folium proximity lines from launch sites to surrounding infrastructure](../figures/folium_proximity.png)

![Launch site proximity to surrounding infrastructure](../figures/folium_proximity_chart.png)

**Distance findings** (great-circle, computed via haversine)

- **Coastline: immediately adjacent.** Every pad is within a very short distance of the
  shore, placing the entire ascent corridor over water.
- **Railway and highway: close but not co-located.** Both are near enough to move
  oversized stage hardware and propellant to the pad, yet offset from the pad itself.
- **Population centres: deliberately distant.** The nearest cities are an order of
  magnitude further away than the transport links.

**Interpretation.** Site selection resolves a three-way constraint: logistics access
demands nearby rail and road, range safety demands distance from population and an
over-water flight path, and orbital mechanics demands low latitude. The pattern is
consistent across all four sites, which is why `LaunchSite` adds little independent
predictive power once `Orbit` is in the model — the sites are not meaningfully
differentiated on the dimensions that affect landing.

<div class="src">Source: <code>src/06_folium_map.py</code> · Interactive: <code>outputs/site_proximity.html</code> · https://github.com/CCallahan308/IBM-Data-Science-Capstone-SpaceX</div>

---

## Interactive Dashboard — Success by Site

![Plotly Dash pie chart, total successful launches by site](../figures/dash_success_pie.png)

**Dashboard behaviour**

- With **All Sites** selected, the pie shows each site's **share of total successful
  landings** — a volume view. Selecting a specific site re-renders the same component as
  a **success-versus-failure breakdown for that site alone**, switching it from a share
  chart to a rate chart.
- That dual behaviour is the point of the design: one control answers both "who lands
  the most" and "who lands most reliably" without a second widget.

**Findings**

- **KSC LC-39A leads on both measures** — highest landing rate (76.9%) and the most
  absolute successful landings (10).
- **CCAFS LC-40 flies twice the missions for fewer recoveries** (26 launches, 7
  landings, 26.9%). Volume does not convert to recoveries.
- The gap is era, not pad quality: CCAFS LC-40 carries the bulk of the early flights,
  when landing was still unsolved, while KSC LC-39A entered service later.

<div class="src">Source: <code>src/07_dash_app.py</code> · https://github.com/CCallahan308/IBM-Data-Science-Capstone-SpaceX</div>

---

## Interactive Dashboard — Payload vs. Outcome

![Plotly Dash scatter, payload mass vs. landing outcome by booster version](../figures/dash_payload_scatter.png)

**Dashboard behaviour**

The `RangeSlider` filters payload mass from 0 to 10,000 kg in 1,000 kg steps and feeds
the same callback as the site dropdown, so the scatter responds to both controls
simultaneously. Points are coloured by **booster version category**, which surfaces the
generational effect that a mass-only view hides.

**Findings**

- **The 2,000-5,500 kg band shows the highest success density.** This is the sweet spot
  where the stage retains enough propellant margin for a controlled return.
- **Above roughly 6,000 kg, failures increase** — but the flights in that range are
  disproportionately GTO, so the apparent mass effect is partly orbit in disguise.
- **Booster version is the cleaner signal.** The **FT** and **B4/B5** categories
  dominate the successful points across the whole mass range, while **v1.0 and v1.1**
  points are overwhelmingly failures. Hardware generation separates the classes more
  sharply than payload mass does.

<div class="src">Source: <code>src/07_dash_app.py</code> · https://github.com/CCallahan308/IBM-Data-Science-Capstone-SpaceX</div>

---

## Predictive Modeling

### Preprocessing and split

| Step | Configuration |
|---|---|
| Feature matrix | `dataset_part_3.csv` — {{n_features}} columns after one-hot encoding |
| Split | `train_test_split`, `test_size=0.2`, `random_state=42`, **stratified on `Class`** |
| Train / test | {{n_train}} / {{n_test}} launches |
| Scaling | `StandardScaler` **fitted on train only**, then applied to test — prevents leakage |
| Tuning | `GridSearchCV`, `cv=10`, `scoring="accuracy"`, `n_jobs=-1` |

Stratification is not optional: success is strongly time-dependent (slide 12), so an
unstratified split can load the test set with early-era failures.

### Accuracy comparison

{{accuracy_table}}

<div class="subtle">The same comparison is rendered as a grouped bar chart in
<code>figures/model_accuracy_comparison.png</code>; the table above carries it at full
precision.</div>

**Champion: {{champion}}.** Selected on cross-validated accuracy, test accuracy as
tie-break — with only {{n_test}} test launches, one flipped prediction moves test
accuracy several points, so the CV score is the more stable criterion.

<div class="src">Source: <code>src/08_predictive_modeling.py</code> · https://github.com/CCallahan308/IBM-Data-Science-Capstone-SpaceX</div>

---

## Conclusions and Recommendations

![Confusion matrices for all four models on the held-out test set](../figures/model_confusion_matrices.png)

![Top feature drivers](../figures/model_feature_importance.png)

### Model evaluation

**{{champion}}** is selected at **{{champion_test_acc}}** test accuracy,
**{{champion_precision}}** precision, **{{champion_recall}}** recall. It is the only
model with real traction on the negative class — the other three post perfect 1.000
recall with weak precision, predicting "landed" almost indiscriminately. That error
direction is the expensive one for a bidder: it understates how often a stage is expended.

### Key feature drivers, and the limitation

The tuned tree is `max_depth=2` with importance almost entirely on one feature:
**`LandingPad_None` 0.863**, the complementary pad indicator 0.098, `FlightNumber`
0.039, and **0.000 for everything else** — `PayloadMass`, `ReusedCount`, `Block` and
`Orbit_GTO` included.

`LandingPad` is null exactly when no pad was assigned, i.e. when no recovery was
attempted (26 of 90 launches, against 30 failures). **The model substantially learns
"was recovery attempted?" rather than "will an attempted recovery succeed?"** — close to
target leakage, and the headline caveat. {{champion_test_acc}} is real against the
historical record but overstates power on the question that prices a contract. Re-fitting
on the attempted-recovery subset with `LandingPad` dropped is the honest next step and
would score lower.

### Financial recommendations

- **Price from predicted recovery probability, not a flat rate.** High-confidence
  recoveries support quoting near the **$62M** floor; low-confidence missions should be
  costed with the stage treated as expendable.
- **GTO is where the competitive gap narrows.** SpaceX's recovery advantage is weakest
  on high-energy transfer missions.
- **Use the model for triage, not fine discrimination.** It reliably flags missions where
  recovery was never on the table; separating success from failure *within* attempted
  recoveries remains unsolved here.
- **Regime change limits extrapolation.** The window spans a shift from routine failure
  to routine success, so novel configurations will score worse than the headline.

<div class="src">Full source and notebooks: https://github.com/CCallahan308/IBM-Data-Science-Capstone-SpaceX</div>
