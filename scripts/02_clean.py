"""Step 2: clean 311 complaints and HPD violations with Spark; save Parquet partitioned by housing year.

Our run: 311 3,874,557 raw -> 3,856,089 clean; violations 4,927,705 raw -> 4,496,925 clean (classes A/B/C).
"""
from pyspark.sql import functions as F

from common import BBL_REGEX, DATA, TS, get_spark, hyear

spark = get_spark()

# ---------- 311 complaints ----------
raw311 = spark.read.csv(f"{DATA}/raw/311_monthly/*/*.csv", header=True, multiLine=True, escape='"')
c311 = (raw311
    .dropDuplicates(["unique_key"])
    .filter(F.col("bbl").rlike(BBL_REGEX))
    .withColumn("created_ts", F.to_timestamp("created_date", TS))
    .withColumn("closed_ts", F.to_timestamp("closed_date", TS))
    .filter(F.col("created_ts").isNotNull())
    .withColumn("days_to_close", (F.unix_timestamp("closed_ts") - F.unix_timestamp("created_ts")) / 86400)
    .withColumn("hyear", hyear(F.col("created_ts")))
    .withColumn("category",
        F.when(F.col("complaint_type") == "HEAT/HOT WATER", "heat")
         .when(F.col("complaint_type") == "UNSANITARY CONDITION", "unsanitary")
         .when(F.col("complaint_type").isin("WATER LEAK", "PLUMBING"), "water")
         .otherwise("other")))

# ---------- HPD violations ----------
rawv = spark.read.csv(f"{DATA}/raw/violations_monthly/*/*.csv", header=True, multiLine=True, escape='"')
viol = (rawv
    .dropDuplicates(["violationid"])
    .filter(F.col("bbl").rlike(BBL_REGEX))
    .filter(F.col("class").isin("A", "B", "C"))           # drop class I (administrative notices)
    .withColumn("inspection_ts", F.to_timestamp("inspectiondate", TS))
    .withColumn("status_ts", F.to_timestamp("currentstatusdate", TS))
    .filter(F.col("inspection_ts").isNotNull())
    .withColumn("is_closed", F.col("violationstatus") == "Close")
    .withColumn("days_to_resolve", F.when(F.col("is_closed"), F.datediff("status_ts", "inspection_ts")))
    .withColumn("is_heat", F.upper(F.col("novdescription")).rlike("HEAT|HOT WATER"))
    .withColumn("hyear", hyear(F.col("inspection_ts"))))

print("311 raw:", raw311.count(), "-> clean:", c311.count())
print("Violations raw:", rawv.count(), "-> clean (A/B/C only):", viol.count())

print("Heat complaints per housing year:")
c311.filter("category = 'heat'").groupBy("hyear").count().orderBy("hyear").show()
print("Violations per housing year by class:")
viol.groupBy("hyear").pivot("class", ["A", "B", "C"]).count().orderBy("hyear").show()

c311.write.mode("overwrite").partitionBy("hyear").parquet(f"{DATA}/parquet/311_all_clean")
viol.write.mode("overwrite").partitionBy("hyear").parquet(f"{DATA}/parquet/violations_all_clean")
print("Saved.")
