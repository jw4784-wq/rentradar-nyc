"""Step 4: build the modelling panel, one row per study building x housing year (2020-2024).

Features come from the 1-3 previous years; labels come from the heat season (Oct-May) of the
row's own year. Labels use the heat season only because our data ends in May 2025, so every
year is measured over the same eight months.
"""
from pyspark.sql import functions as F

from common import DATA, get_spark, in_heat_season
from features import add_lags, yearly_aggregates

spark = get_spark()
pluto = spark.read.parquet(f"{DATA}/parquet/pluto")
c311 = spark.read.parquet(f"{DATA}/parquet/311_all_clean")
viol = spark.read.parquet(f"{DATA}/parquet/violations_all_clean")

years = spark.createDataFrame([(y,) for y in range(2020, 2025)], ["hyear"])
panel = add_lags(pluto.crossJoin(years), yearly_aggregates(c311, viol))

# Labels: any heat complaint / any Class C violation during this year's heat season
lab_heat = (c311.filter(in_heat_season(F.col("created_ts")) & (F.col("category") == "heat"))
            .select("bbl", "hyear").distinct().withColumn("y_heat", F.lit(1)))
lab_c = (viol.filter(in_heat_season(F.col("inspection_ts")) & (F.col("class") == "C"))
         .select("bbl", "hyear").distinct().withColumn("y_classC", F.lit(1)))
panel = (panel.join(lab_heat, ["bbl", "hyear"], "left")
              .join(lab_c, ["bbl", "hyear"], "left")
              .na.fill(0, subset=["y_heat", "y_classC"]))

panel.write.mode("overwrite").parquet(f"{DATA}/parquet/model_panel")
panel = spark.read.parquet(f"{DATA}/parquet/model_panel")
print("Rows:", panel.count(), " Columns:", len(panel.columns))
panel.groupBy("hyear").agg(
    F.count("*").alias("buildings"),
    F.round(F.mean("y_heat"), 3).alias("share_with_heat_complaint"),
    F.round(F.mean("y_classC"), 3).alias("share_with_classC_violation"),
).orderBy("hyear").show()
