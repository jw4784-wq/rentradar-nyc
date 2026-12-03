"""Step 3: build the study set of residential buildings (PLUTO, 3+ units) and check how many records match.

Our run: 172,630 buildings; 90.4% of 311 complaints and 93.6% of violations matched.
"""
from pyspark.sql import functions as F

from common import BBL_REGEX, DATA, get_spark, norm_bbl

spark = get_spark()

pluto_raw = spark.read.csv(f"{DATA}/raw/pluto/*.csv", header=True, multiLine=True, escape='"')
pluto = (pluto_raw
    .withColumn("bbl", norm_bbl("bbl"))
    .filter(F.col("bbl").rlike(BBL_REGEX))
    .withColumn("units", F.col("unitsres").cast("int"))
    .withColumn("year_built", F.col("yearbuilt").cast("int"))
    .withColumn("floors", F.col("numfloors").cast("double"))
    .withColumn("building_age", F.when(F.col("year_built") > 1800, 2024 - F.col("year_built")))
    .select("bbl", "borough", "zipcode", "units", "building_age", "floors",
            "bldgclass", "ownername", "latitude", "longitude")
    .dropDuplicates(["bbl"]))
print("Study buildings (residential, 3+ units):", pluto.count())
pluto.write.mode("overwrite").parquet(f"{DATA}/parquet/pluto")

# Entity-resolution check: share of records that join to a study building
pluto = spark.read.parquet(f"{DATA}/parquet/pluto")
for name, path in [("311 complaints", "311_all_clean"), ("HPD violations", "violations_all_clean")]:
    df = spark.read.parquet(f"{DATA}/parquet/{path}")
    total = df.count()
    matched = df.join(pluto.select("bbl"), "bbl", "inner").count()
    print(f"{name}: {matched:,} of {total:,} records matched to study buildings ({matched / total:.1%})")
