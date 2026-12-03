"""Step 6: subgroup analysis on the 2024 test year.

(1) Buildings with no such problem last year: can the model find NEW problem buildings?
(2) Results by building size, since large buildings get more complaints just by having more units.
"""
import pandas as pd
from pyspark.ml.evaluation import BinaryClassificationEvaluator
from pyspark.sql import functions as F

from common import DATA, get_spark

spark = get_spark()
pred = spark.read.parquet(f"{DATA}/parquet/predictions_2024")
test = spark.read.parquet(f"{DATA}/parquet/model_panel").filter("hyear = 2024")
df = test.join(pred, "bbl").cache()


def metrics(d, label, score):
    """Size, base rate, AUC, precision of the top 10% and lift, within a subgroup."""
    d = d.withColumn("s", F.col(score).cast("double"))
    n = d.count()
    rate = d.agg(F.mean(label)).first()[0]
    distinct_scores = d.select("s").distinct().limit(2).count()
    auc = (BinaryClassificationEvaluator(labelCol=label, rawPredictionCol="s").evaluate(d)
           if distinct_scores > 1 and 0 < rate < 1 else 0.5)
    k = max(int(n * 0.10), 1)
    p10 = d.orderBy(F.desc("s"), F.rand(42)).limit(k).agg(F.mean(label)).first()[0]
    return n, round(rate, 3), round(auc, 3), round(p10, 3), round(p10 / rate, 2) if rate else None


rows = []
for label, score, base_col in [("y_heat", "p_y_heat", "heat_l1"), ("y_classC", "p_y_classC", "vC_l1")]:
    new = df.filter(F.col(base_col) == 0)
    rows.append((label, f"No {base_col} last year", "GBT", *metrics(new, label, score)))
    rows.append((label, f"No {base_col} last year", "Baseline", *metrics(new, label, base_col)))
    for name, cond in [("3-5 units", "units BETWEEN 3 AND 5"), ("6-19 units", "units BETWEEN 6 AND 19"),
                       ("20-49 units", "units BETWEEN 20 AND 49"), ("50+ units", "units >= 50")]:
        rows.append((label, name, "GBT", *metrics(df.filter(cond), label, score)))

out = pd.DataFrame(rows, columns=["target", "group", "model", "buildings", "base_rate",
                                  "AUC", "precision_top10pct", "lift_top10pct"])
print(out.to_string(index=False))
out.to_csv(f"{DATA}/results_subgroups.csv", index=False)

for label, base_col in [("y_heat", "heat_l1"), ("y_classC", "vC_l1")]:
    total = df.filter(F.col(label) == 1).count()
    new_n = df.filter((F.col(label) == 1) & (F.col(base_col) == 0)).count()
    print(f"{label}: {new_n:,} of {total:,} problem buildings in 2024 had none last year ({new_n / total:.1%})")
