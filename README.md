# RentRadar NYC

**Flag problem buildings before you sign.** RentRadar NYC turns 8.8 million public NYC housing
records into building-level forecasts for renters: will this building have a heat/hot-water
complaint or a hazardous (Class C) violation next winter, when is rent cheapest to sign, and
what does it all mean, written up in plain English by a local open-source LLM.

Big Data Analytics final project, Columbia University, Fall 2026.
Team: [Name A], [Name B], [Name C].

![App screenshot](figures/app_demo.png)

## Results at a glance

Temporal backtest: trained on housing years 2020–2023, tested on the unseen 2024–25 winter,
172,630 residential buildings (3+ units).

| Model | Heat complaint AUC | Class C violation AUC |
| --- | --- | --- |
| Baseline: last year's count | 0.783 | 0.816 |
| Logistic regression | 0.882 | 0.893 |
| Random forest | 0.904 | 0.917 |
| **Gradient-boosted trees** | **0.910** | **0.922** |

- **Finds new problem buildings.** 39% of buildings with a heat complaint in 2024–25 had none the
  year before. Among those, the model's top 10% have a 34.6% hit rate (4.9× the base rate); the
  baseline does no better than chance (6.7%).
- **Works across sizes.** AUC 0.80–0.91 for heat and 0.85–0.91 for Class C, from 3–5-unit to 50+-unit buildings.
- **Weather.** Monthly temperature vs. heat complaints: r = −0.78; colder weather explains about
  15% of the 2024–25 rise.
- **Rent timing.** NYC asking rents are lowest in January and highest in August, about 5% apart.
- **AI reports.** Rewording our own input facts cut reports with an unsupported claim from 50% to 28%
  (see [eval/](eval/README.md)).

Full numbers: [results/](results/). Charts: [figures/](figures/).

## How it works

```
NYC Open Data / Open-Meteo / StreetEasy
        │  scripts/01_download.py      monthly chunks, retries, resume
        ▼
Spark ETL (PySpark + Spark SQL)        scripts/02–04  clean, join by BBL, building × year panel (Parquet)
        ▼
Spark MLlib                            scripts/05–06  LR / RF / GBT, temporal backtest, subgroups
        ▼
Weather + rent analysis                scripts/07–08
        ▼
App table + 2025–26 forecast           scripts/09
        ▼
Report layer (rules + local LLM)       app/rentradar_core.py, scripts/10_llm_eval.py
        ▼
Streamlit web app                      app/app.py
```

## Data

All sources are free and public. Raw data is **not** in this repository; `01_download.py` fetches it.

| Source | Used for | Period |
| --- | --- | --- |
| [311 Service Requests](https://data.cityofnewyork.us/d/erm2-nwe9) (+ [2010–2019](https://data.cityofnewyork.us/d/76ig-c548)) | HPD complaints, incl. heat/hot water | Jan 2019 – May 2025 |
| [HPD Housing Maintenance Code Violations](https://data.cityofnewyork.us/d/wvxf-dwi5) | Class A/B/C violations, days to resolve | Jan 2019 – May 2025 |
| [HPD Housing Litigations](https://data.cityofnewyork.us/d/59kj-x8nc) | Housing-court cases | all (app shows 2019 on) |
| [PLUTO](https://data.cityofnewyork.us/d/64uk-42ks) | Units, age, floors, borough, location, address | current release |
| [Open-Meteo archive](https://open-meteo.com/en/docs/historical-weather-api) | Central Park daily temperature | Jan 2019 – May 2025 |
| [StreetEasy Data Dashboard](https://streeteasy.com/blog/data-dashboard/) | Median asking rent by area and month | 2010 – 2026 |

Raw: 3,874,557 311 complaints + 4,927,705 violations (8.8M); 8.35M after cleaning.
90.4% of complaints and 93.6% of violations matched a study building by BBL.

## Run it

### Option A: Google Colab (what we used, free)

Open [`notebooks/colab_quickstart.ipynb`](notebooks/colab_quickstart.ipynb) in Colab. It mounts
Google Drive for storage, clones this repo and runs the scripts in order. The full download takes
a few hours; every step can be re-run and resumes where it stopped.

### Option B: local

Requires Python 3.10+ and Java 11/17 (for Spark).

```bash
git clone https://github.com/[team]/rentradar-nyc.git
cd rentradar-nyc
pip install -r requirements.txt
export RENTRADAR_DATA=$PWD/data     # where raw data, Parquet and models go

cd scripts
python 01_download.py               # re-run if interrupted; it resumes
python 02_clean.py
python 03_pluto.py
python 04_build_panel.py
python 05_train_backtest.py
python 06_subgroups.py
python 07_weather.py
python 08_rent.py
python 09_build_app_table.py        # writes app/app_buildings.parquet
```

### The web app

```bash
cd app
pip install -r requirements.txt
streamlit run app.py
```

AI-written reports need [Ollama](https://ollama.com) running locally with `qwen2.5:7b`
(`ollama serve` and `ollama pull qwen2.5:7b`; a GPU helps). Without it, the app shows a
template report built from the same facts.

## Design notes

- **Labels use the heat season (Oct–May)** for every year, because our data ends in May 2025.
- **The verdict comes from code, not the LLM.** Rules weight heat, hazard and landlord risk by
  the renter's priorities; 3+ open Class C violations always give "Not recommended". The LLM
  only explains the verdict from facts computed in code.
- **Fair housing.** Recommendations use building records and the renter's priorities only,
  never information about residents or neighbourhood demographics.

## Limitations

- Complaints reflect what tenants report, not true conditions; some buildings under-report.
- Data ends in May 2025: 2025–26 scores are unchecked forecasts, and their most recent year
  covers eight months instead of twelve.
- Small buildings are harder to predict (AUC 0.80 for 3–5 units).
- Days to resolve measure when HPD closed a record, not necessarily when a repair happened.
- 28% of v3 AI reports still contained an unsupported phrase.

## Repository layout

```
scripts/     pipeline steps 01–10 (+ common.py, features.py)
app/         Streamlit app and shared report logic
results/     backtest, subgroup and rent results from our run
eval/        AI report evaluation (3 versions × 50 reports)
figures/     charts and the scripts that draw them
notebooks/   Colab quickstart
```

## License

[MIT](LICENSE)
