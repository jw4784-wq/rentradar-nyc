"""Feature engineering shared by training (05) and the 2025-26 forecast (09)."""
from pyspark.sql import functions as F

AGG_COLS = ["heat", "unsan", "water", "other", "close_days", "vA", "vB", "vC", "vheat", "resolve_days"]
COUNT_BASE = ["heat", "unsan", "water", "other", "vA", "vB", "vC", "vheat"]
LAG_COUNT_COLS = [f"{c}_l{k}" for k in [1, 2, 3] for c in COUNT_BASE]

FEATURES = LAG_COUNT_COLS + ["heat_per_unit_l1", "vC_per_unit_l1", "heat_trend",
                             "close_days_l1", "resolve_days_l1",
                             "units", "building_age", "floors", "borough_idx"]


def yearly_aggregates(c311, viol):
    """One row per building x housing year (full Oct-Sep year)."""
    a311 = c311.groupBy("bbl", "hyear").agg(
        F.sum((F.col("category") == "heat").cast("int")).alias("heat"),
        F.sum((F.col("category") == "unsanitary").cast("int")).alias("unsan"),
        F.sum((F.col("category") == "water").cast("int")).alias("water"),
        F.sum((F.col("category") == "other").cast("int")).alias("other"),
        F.expr("percentile_approx(days_to_close, 0.5)").cast("double").alias("close_days"))
    aviol = viol.groupBy("bbl", "hyear").agg(
        F.sum((F.col("class") == "A").cast("int")).alias("vA"),
        F.sum((F.col("class") == "B").cast("int")).alias("vB"),
        F.sum((F.col("class") == "C").cast("int")).alias("vC"),
        F.sum(F.col("is_heat").cast("int")).alias("vheat"),
        F.expr("percentile_approx(days_to_resolve, 0.5)").cast("double").alias("resolve_days"))
    return a311.join(aviol, ["bbl", "hyear"], "full")


def lagged(agg, k):
    """Move year (hyear - k) onto row hyear, so a row only sees the past."""
    out = agg.withColumn("hyear", F.col("hyear") + k)
    for c in AGG_COLS:
        out = out.withColumnRenamed(c, f"{c}_l{k}")
    return out


def add_lags(skeleton, agg):
    """Join lags 1-3 onto a (bbl, hyear) skeleton; missing counts become 0."""
    for k in [1, 2, 3]:
        skeleton = skeleton.join(lagged(agg, k), ["bbl", "hyear"], "left")
    return skeleton.na.fill(0, subset=LAG_COUNT_COLS)


def add_model_features(df):
    """Size-normalised rates, trend, and placeholders for missing values (-1 = no data)."""
    return (df
        .withColumn("units", F.coalesce(F.col("units"), F.lit(0)))
        .withColumn("units_safe", F.greatest(F.col("units"), F.lit(1)))
        .withColumn("heat_per_unit_l1", F.col("heat_l1") / F.col("units_safe"))
        .withColumn("vC_per_unit_l1", F.col("vC_l1") / F.col("units_safe"))
        .withColumn("heat_trend", F.col("heat_l1") - F.col("heat_l2"))
        # -1 means "no complaints / violations last year", so this also signals "any record last year"
        .withColumn("close_days_l1", F.coalesce(F.col("close_days_l1"), F.lit(-1.0)))
        .withColumn("resolve_days_l1", F.coalesce(F.col("resolve_days_l1"), F.lit(-1.0)))
        .withColumn("building_age", F.coalesce(F.col("building_age"), F.lit(-1)))
        .withColumn("floors", F.coalesce(F.col("floors"), F.lit(-1.0))))
