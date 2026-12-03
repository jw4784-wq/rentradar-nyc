"""Shared settings and helpers for the RentRadar NYC pipeline.

Set RENTRADAR_DATA to choose where raw data, Parquet tables and models are stored
(default: ./data). On Google Colab we used /content/drive/MyDrive/RentRadar/data.
"""
import io
import os
import time

import pandas as pd
import requests

DATA = os.environ.get("RENTRADAR_DATA", os.path.join(os.path.dirname(__file__), "..", "data"))
APP = os.environ.get("RENTRADAR_APP", os.path.join(os.path.dirname(__file__), "..", "app"))

# Safety check for Colab: if DATA points into Google Drive but Drive is not mounted, stop here.
# Creating the folder anyway would put an empty local folder at /content/drive and block mounting.
if DATA.startswith("/content/drive") and not os.path.ismount("/content/drive"):
    raise SystemExit("Google Drive is not mounted. Run drive.mount('/content/drive') first.")
os.makedirs(DATA, exist_ok=True)

# Socrata timestamps look like 2024-12-21T08:15:00.000
TS = "yyyy-MM-dd'T'HH:mm:ss.SSS"
# NYC tax-lot ID: borough digit 1-5 followed by 9 digits (block + lot)
BBL_REGEX = "^[1-5][0-9]{9}$"


def get_spark(app_name="RentRadar", driver_memory="8g"):
    """Local SparkSession. 8 GB driver memory was enough on a free Colab runtime."""
    from pyspark.sql import SparkSession
    return (SparkSession.builder.appName(app_name)
            .config("spark.driver.memory", driver_memory).getOrCreate())


def hyear(c):
    """Housing year: Oct 1 to Sep 30, named by its start year (2024 = Oct 2024 - Sep 2025)."""
    from pyspark.sql import functions as F
    return F.when(F.month(c) >= 10, F.year(c)).otherwise(F.year(c) - 1)


def in_heat_season(c):
    """True for October-May, the NYC heat season."""
    from pyspark.sql import functions as F
    return (F.month(c) >= 10) | (F.month(c) <= 5)


def norm_bbl(col_name):
    """PLUTO sometimes stores BBL as '1000010001.00000000'; turn it into a 10-digit string."""
    from pyspark.sql import functions as F
    return F.format_string("%d", F.col(col_name).cast("double").cast("long"))


# --------------------------------------------------------------------------------------
# Download helpers (NYC Open Data / Socrata API)
# --------------------------------------------------------------------------------------
def download(dataset_id, where, out_dir, select=None, page=20000, max_retries=6):
    """Download a Socrata dataset as CSV pages.

    Retries on dropped connections and skips pages already on disk, so it can be
    re-run to resume. Returns True on success, False if a page kept failing.
    """
    os.makedirs(out_dir, exist_ok=True)
    url = f"https://data.cityofnewyork.us/resource/{dataset_id}.csv"
    part, total = 0, 0
    while True:
        path = f"{out_dir}/part_{part:04d}.csv"
        if os.path.exists(path):                      # resume: page already downloaded
            n = len(pd.read_csv(path, dtype=str))
            total += n
            if n < page:
                break
            part += 1
            continue
        params = {"$order": ":id", "$limit": page, "$offset": part * page}
        if where:
            params["$where"] = where
        if select:
            params["$select"] = select
        for attempt in range(1, max_retries + 1):
            try:
                r = requests.get(url, params=params, timeout=300)
                r.raise_for_status()
                df = pd.read_csv(io.StringIO(r.text), dtype=str)
                break
            except Exception as e:  # noqa: BLE001 - network errors vary
                print(f"  page {part}, attempt {attempt} failed: {type(e).__name__}; retrying in {5 * attempt}s")
                time.sleep(5 * attempt)
        else:
            return False
        if len(df) == 0:
            break
        df.to_csv(path, index=False)
        total += len(df)
        if len(df) < page:
            break
        part += 1
        time.sleep(1)
    print(f"  {total:,} rows")
    return True


def month_ranges(start_ym, end_ym):
    """Yield (label, start, end) for each month, e.g. ('2019-01', '2019-01-01T00:00:00', '2019-02-01T00:00:00')."""
    y, m = start_ym
    while (y, m) <= end_ym:
        ny, nm = (y + 1, 1) if m == 12 else (y, m + 1)
        yield f"{y}-{m:02d}", f"{y}-{m:02d}-01T00:00:00", f"{ny}-{nm:02d}-01T00:00:00"
        y, m = ny, nm


def download_by_month(dataset_for_year, date_col, extra_where, select, out_root,
                      start_ym, end_ym, page=20000):
    """Download one month at a time and write a _DONE marker per finished month.

    Full pulls kept failing with connection resets; monthly chunks make the
    download resumable. `dataset_for_year` maps a year to a dataset ID, because
    311 data before 2020 lives in a separate dataset.
    """
    for label, a, b in month_ranges(start_ym, end_ym):
        out_dir = f"{out_root}/{label}"
        if os.path.exists(f"{out_dir}/_DONE"):
            print(label, "done, skipping")
            continue
        where = f"{date_col} >= '{a}' AND {date_col} < '{b}'"
        if extra_where:
            where = f"{extra_where} AND {where}"
        print("====", label, "====")
        ok = download(dataset_for_year(int(label[:4])), where, out_dir, select=select, page=page)
        if not ok:
            print("This month did not finish. Re-run the script to continue from here.")
            return False
        open(f"{out_dir}/_DONE", "w").close()
    print("All months done.")
    return True
