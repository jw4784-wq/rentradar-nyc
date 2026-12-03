"""Step 10: generate AI reports for 50 sample buildings and flag unsupported numbers.

Needs Ollama running locally with the model pulled, e.g.:
    ollama serve &   ollama pull qwen2.5:7b
Sample: 25 buildings with heat-risk percentile >= 0.9 and 25 below (random_state=1).
Ratings (correct / partly / wrong, unsupported claim, error type) were added afterwards;
see eval/README.md and Section 7 of the report.
"""
import os
import re
import sys
import time

import pandas as pd

from common import APP

sys.path.append(APP)
import rentradar_core as core  # noqa: E402

MODEL = os.environ.get("RENTRADAR_LLM", "qwen2.5:7b")

app = pd.read_parquet(f"{APP}/app_buildings.parquet")
seas = pd.read_csv(f"{APP}/rent_seasonality.csv")
seasonality = {a: dict(zip(g["month"], g["index"]))
               for a, g in seas[seas["area_type"].isin(["borough", "city"])].groupby("area")}

sample = pd.concat([app[app["heat_risk_pct"] >= 0.9].sample(25, random_state=1),
                    app[app["heat_risk_pct"] < 0.9].sample(25, random_state=1)])
rows = []
for _, b in sample.iterrows():
    b = b.to_dict()
    facts = core.build_facts(b)
    rt = core.rent_timing_fact(b["borough"], seasonality)
    if rt:
        facts.append(rt)
    verdict, reasons = core.recommend(b)
    t0 = time.time()
    text = core.llm_report(core.build_prompt(facts, verdict, reasons), model=MODEL)
    rows.append(dict(bbl=b["bbl"], address=b.get("address"), verdict=verdict, facts="\n".join(facts),
                     report=text, seconds=round(time.time() - t0, 1)))
    print(f"{len(rows):2d}. {b.get('address')} -> {verdict} ({rows[-1]['seconds']}s)")


def unsupported_numbers(facts, report):
    """Numbers that appear in the report but nowhere in its facts."""
    if not isinstance(report, str):
        return None
    in_facts = set(re.findall(r"\d+(?:\.\d+)?", facts))
    return sorted(n for n in set(re.findall(r"\d+(?:\.\d+)?", report)) if n not in in_facts)


ev = pd.DataFrame(rows)
ev["unsupported_numbers"] = [unsupported_numbers(f, r) for f, r in zip(ev["facts"], ev["report"])]
out = f"llm_eval_50_{core.PROMPT_VERSION}.csv"
ev.to_csv(out, index=False)
bad = ev[ev["unsupported_numbers"].str.len() > 0]
print(f"Saved {out}. {len(bad)} of {len(ev)} reports contain a number not in their facts.")
