"""Step 5: temporal backtest. Train on housing years 2020-2023, test on 2024 (winter 2024-25).

Compares a last-year's-count baseline with logistic regression, random forest and GBT (Spark MLlib).
Saves results/results_backtest.csv, the GBT models and 2024 test predictions.
"""
import pandas as pd
from pyspark.ml import Pipeline
from pyspark.ml.classification import GBTClassifier, LogisticRegression, RandomForestClassifier
from pyspark.ml.evaluation import BinaryClassificationEvaluator
from pyspark.ml.feature import StandardScaler, StringIndexer, VectorAssembler
from pyspark.ml.functions import vector_to_array
from pyspark.sql import functions as F

from common import DATA, get_spark
from features import FEATURES, add_model_features

spark = get_spark()
panel = add_model_features(spark.read.parquet(f"{DATA}/parquet/model_panel"))

indexer = StringIndexer(inputCol="borough", outputCol="borough_idx", handleInvalid="keep")
assembler = VectorAssembler(inputCols=FEATURES, outputCol="features", handleInvalid="keep")
scaler = StandardScaler(inputCol="features", outputCol="scaled")

train = panel.filter("hyear BETWEEN 2020 AND 2023").cache()
test = panel.filter("hyear = 2024").cache()
print("Train rows:", train.count(), " Test rows:", test.count())


def evaluate(df, label):
    """AUC, PR-AUC, precision of the 10% riskiest buildings, and lift over the base rate."""
    ev = BinaryClassificationEvaluator(labelCol=label, rawPredictionCol="score")
    auc = ev.evaluate(df, {ev.metricName: "areaUnderROC"})
    pr = ev.evaluate(df, {ev.metricName: "areaUnderPR"})
    k = int(df.count() * 0.10)
    p10 = df.orderBy(F.desc("score"), F.rand(42)).limit(k).agg(F.mean(label)).first()[0]
    rate = df.agg(F.mean(label)).first()[0]
    return round(auc, 3), round(pr, 3), round(p10, 3), round(p10 / rate, 2)


results, preds_2024 = [], test.select("bbl")
for label, base_col in [("y_heat", "heat_l1"), ("y_classC", "vC_l1")]:
    # Baseline: rank buildings by last year's count only
    b = test.withColumn("score", F.col(base_col).cast("double"))
    results.append((label, f"Baseline: last year's {base_col}", *evaluate(b, label)))

    models = {
        "Logistic Regression": [assembler, scaler,
                                LogisticRegression(featuresCol="scaled", labelCol=label, maxIter=50)],
        "Random Forest": [assembler, RandomForestClassifier(featuresCol="features", labelCol=label,
                                                            numTrees=100, maxDepth=8, seed=42)],
        "Gradient-Boosted Trees": [assembler, GBTClassifier(featuresCol="features", labelCol=label,
                                                            maxIter=60, maxDepth=5, seed=42)],
    }
    for name, stages in models.items():
        print(f"Training {name} for {label} ...")
        model = Pipeline(stages=[indexer] + stages).fit(train)
        pred = model.transform(test).withColumn("score", vector_to_array("probability")[1])
        results.append((label, name, *evaluate(pred, label)))
        if name == "Gradient-Boosted Trees":
            imp = model.stages[-1].featureImportances.toArray()
            print(f"Top 10 features for {label}:")
            for f_name, v in sorted(zip(FEATURES, imp), key=lambda x: -x[1])[:10]:
                print(f"   {f_name:20s} {v:.3f}")
            model.write().overwrite().save(f"{DATA}/models/gbt_{label}")
            preds_2024 = preds_2024.join(pred.select("bbl", F.col("score").alias(f"p_{label}")), "bbl", "left")

res = pd.DataFrame(results, columns=["target", "model", "AUC", "PR_AUC", "precision_top10pct", "lift_top10pct"])
print(res.to_string(index=False))
res.to_csv(f"{DATA}/results_backtest.csv", index=False)
preds_2024.write.mode("overwrite").parquet(f"{DATA}/parquet/predictions_2024")
