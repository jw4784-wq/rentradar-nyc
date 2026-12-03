"""Step 9: score every building for winter 2025-26 and build the app's one-row-per-building table.

Note: the most recent year (2024) covers Oct 2024 - May 2025 only, so lag-1 features for the
2025-26 forecast span eight months instead of twelve.
"""
import glob
import os
import shutil

import pandas as pd
from pyspark.ml import PipelineModel
from pyspark.ml.functions import vector_to_array
from pyspark.sql import Window
from pyspark.sql import functions as F

from common import APP, DATA, get_spark, norm_bbl
from features import add_lags, add_model_features, yearly_aggregates

spark = get_spark()
os.makedirs(APP, exist_ok=True)

# ---------- Addresses and HPD housing-court cases ----------
addr = (spark.read.csv(f"{DATA}/raw/pluto_addr/*.csv", header=True)
        .withColumn("bbl", norm_bbl("bbl")).dropDuplicates(["bbl"]))

lit = pd.concat([pd.read_csv(f, dtype=str) for f in sorted(glob.glob(f"{DATA}/raw/litigation/part_*.csv"))],
                ignore_index=True)
lit["bbl"] = pd.to_numeric(lit["bbl"], errors="coerce").astype("Int64").astype(str)
lit["open_date"] = pd.to_datetime(lit["caseopendate"], errors="coerce")
lit = lit[lit["open_date"] >= "2019-01-01"].sort_values("open_date")
lit_agg = lit.groupby("bbl").agg(
    lit_cases_total=("open_date", "size"),
    lit_cases_recent=("open_date", lambda s: int((s >= "2023-01-01").sum())),
    last_case_type=("casetype", "last"),
    last_case_date=("open_date", "last"),
    last_case_status=("casestatus", "last")).reset_index()
lit_agg["last_case_date"] = lit_agg["last_case_date"].astype(str)
print("Buildings with HPD court cases since 2019:", len(lit_agg))

# ---------- Building history shown in the app ----------
c311 = spark.read.parquet(f"{DATA}/parquet/311_all_clean")
viol = spark.read.parquet(f"{DATA}/parquet/violations_all_clean")
heat = (c311.filter("category = 'heat' AND hyear BETWEEN 2022 AND 2024")
        .groupBy("bbl").pivot("hyear", [2022, 2023, 2024]).count()
        .withColumnRenamed("2022", "heat_2022_23").withColumnRenamed("2023", "heat_2023_24")
        .withColumnRenamed("2024", "heat_2024_25"))
openv = viol.filter("violationstatus = 'Open'").groupBy("bbl").agg(
    F.sum((F.col("class") == "C").cast("int")).alias("open_class_c"),
    F.sum((F.col("class") == "B").cast("int")).alias("open_class_b"))
fix = viol.filter("hyear >= 2022").groupBy("bbl").agg(
    F.expr("percentile_approx(days_to_resolve, 0.5)").alias("median_fix_days"))

# ---------- Forecast for winter 2025-26 with the saved GBT models ----------
pluto = spark.read.parquet(f"{DATA}/parquet/pluto")
p = add_model_features(add_lags(pluto.withColumn("hyear", F.lit(2025)), yearly_aggregates(c311, viol)))

scores = p.select("bbl")
for label, name in [("y_heat", "heat_risk"), ("y_classC", "hazard_risk")]:
    model = PipelineModel.load(f"{DATA}/models/gbt_{label}")
    s = (model.transform(p).select("bbl", vector_to_array("probability")[1].alias(f"{name}_prob"))
         .withColumn(f"{name}_pct", F.percent_rank().over(Window.orderBy(f"{name}_prob"))))
    scores = scores.join(s, "bbl", "left")

# ---------- One table for the app ----------
app = (pluto.select("bbl", "borough", "zipcode", "units", "building_age", "floors", "latitude", "longitude")
       .join(addr, "bbl", "left").join(heat, "bbl", "left").join(openv, "bbl", "left")
       .join(fix, "bbl", "left").join(scores, "bbl", "left"))
appdf = app.toPandas().merge(lit_agg, on="bbl", how="left")
for c in ["heat_2022_23", "heat_2023_24", "heat_2024_25", "open_class_c", "open_class_b",
          "lit_cases_total", "lit_cases_recent"]:
    appdf[c] = appdf[c].fillna(0).astype(int)

appdf.to_parquet(f"{APP}/app_buildings.parquet", index=False)
shutil.copy(f"{DATA}/rent_seasonality.csv", f"{APP}/rent_seasonality.csv")
print("App table:", appdf.shape)
print(appdf.sort_values("heat_risk_prob", ascending=False)
      [["address", "borough", "units", "heat_2024_25", "open_class_c", "heat_risk_prob"]].head(10).to_string(index=False))
