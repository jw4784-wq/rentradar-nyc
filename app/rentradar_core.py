"""RentRadar NYC - shared logic for building reports and recommendations.

Used by both the evaluation script (scripts/10_llm_eval.py) and the Streamlit
app, so the demo runs the same code that was evaluated. The 50-report evaluation
used prompt v3; v3.1 adds two small fixes found during that evaluation.

Design rule: every fact and number is computed in code. The LLM only turns
those facts into readable sentences; it never adds information.
"""
import math

import requests

BOROUGH_NAMES = {"MN": "Manhattan", "BX": "Bronx", "BK": "Brooklyn",
                 "QN": "Queens", "SI": "Staten Island"}
MONTHS = ["January", "February", "March", "April", "May", "June", "July",
          "August", "September", "October", "November", "December"]


# ----------------------------------------------------------------------------
# Small helpers
# ----------------------------------------------------------------------------
def _num(x, default=0.0):
    """Turn NaN / None / strings into a float."""
    try:
        x = float(x)
        return default if math.isnan(x) else x
    except (TypeError, ValueError):
        return default


def pct_phrase(pct):
    """Describe a risk percentile so low values do not sound alarming."""
    if pct >= 0.99:
        return "among the highest 1% of all NYC buildings"
    if pct >= 0.5:
        return f"higher than {pct:.0%} of NYC buildings"
    if pct < 0.01:
        return "among the lowest of all NYC buildings"
    return f"lower than {1 - pct:.0%} of NYC buildings"


def pct_short(pct):
    """Short version for UI badges."""
    if pct >= 0.99:
        return "top 1% riskiest in NYC"
    return f"riskier than {pct:.0%} of buildings"


def risk_level(pct):
    """Map a risk percentile (0-1, higher = riskier) to a label."""
    if pct >= 0.90:
        return "High"
    if pct >= 0.70:
        return "Elevated"
    return "Typical"


# ----------------------------------------------------------------------------
# Recommendation (rule-based, transparent)
# ----------------------------------------------------------------------------
DEFAULT_PREFS = {"heat": 3, "hazard": 3, "landlord": 2}   # importance 0-3


def recommend(b, prefs=None):
    """Return (verdict, reasons) for building record `b` given renter priorities.

    Only building conditions and the renter's stated priorities are used.
    Nothing about residents or neighborhood demographics is used (fair housing).
    """
    prefs = prefs or DEFAULT_PREFS
    heat_pct = _num(b.get("heat_risk_pct"))
    hazard_pct = _num(b.get("hazard_risk_pct"))
    fix_days = _num(b.get("median_fix_days"), default=-1)
    lit_recent = _num(b.get("lit_cases_recent"))
    open_c = _num(b.get("open_class_c"))

    # Landlord responsiveness: slow repairs and recent HPD lawsuits raise risk
    landlord_pct = 0.0
    if fix_days >= 0:
        landlord_pct = min(fix_days / 365.0, 1.0)
    if lit_recent > 0:
        landlord_pct = max(landlord_pct, 0.8)

    w = {k: max(int(prefs.get(k, 0)), 0) for k in ("heat", "hazard", "landlord")}
    total_w = sum(w.values()) or 1
    weighted = (w["heat"] * heat_pct + w["hazard"] * hazard_pct
                + w["landlord"] * landlord_pct) / total_w

    reasons = []
    if w["heat"] and heat_pct >= 0.70:
        reasons.append(f"its forecast heat risk is {pct_phrase(heat_pct)}")
    if w["hazard"] and hazard_pct >= 0.70:
        reasons.append(f"its forecast hazardous-violation risk is {pct_phrase(hazard_pct)}")
    if w["landlord"] and fix_days >= 120:
        reasons.append(f"its violations took a median of {fix_days:.0f} days to close")
    if w["landlord"] and lit_recent > 0:
        reasons.append("it has had at least one HPD housing-court case opened since 2023")

    # Guardrails that override the score
    if open_c >= 3:
        return "Not recommended", [f"{open_c:.0f} hazardous (Class C) violations are still open"] + reasons
    if weighted >= 0.80:
        verdict = "Not recommended"
    elif weighted >= 0.50:
        verdict = "Consider with caution"
    else:
        verdict = "Recommended"
    if verdict == "Recommended" and lit_recent > 0:
        verdict = "Consider with caution"
    if not reasons and verdict == "Recommended":
        if open_c == 0:
            reasons.append("it has no open hazardous (Class C) violations")
        reasons.append(f"its forecast heat risk is {pct_phrase(heat_pct)}")
        reasons.append(f"its forecast hazardous-violation risk is {pct_phrase(hazard_pct)}")
    return verdict, reasons


# ----------------------------------------------------------------------------
# Facts (computed in code, used by both the template and the LLM)
# ----------------------------------------------------------------------------
def build_facts(b):
    facts = []
    boro = BOROUGH_NAMES.get(str(b.get("borough")), str(b.get("borough")))
    units = int(_num(b.get("units")))
    age = _num(b.get("building_age"), default=-1)
    facts.append(f"{b.get('address', 'This building')}, {boro}: {units} residential units"
                 + (f", built about {age:.0f} years ago." if age > 0 else "."))

    h22, h23, h24 = (int(_num(b.get(c))) for c in ("heat_2022_23", "heat_2023_24", "heat_2024_25"))
    facts.append(f"Heat/hot-water complaints to 311: {h22} in winter 2022-23, "
                 f"{h23} in 2023-24, {h24} in 2024-25.")
    if h24 > h23 > h22:
        facts.append("Heat complaints have risen three winters in a row.")

    oc, ob = int(_num(b.get("open_class_c"))), int(_num(b.get("open_class_b")))
    if oc or ob:
        facts.append(f"Open HPD violations: {oc} hazardous (Class C) and {ob} Class B.")
    else:
        facts.append("No open Class B or C HPD violations in our data.")

    fix = _num(b.get("median_fix_days"), default=-1)
    if fix >= 0:
        facts.append(f"Violations since 2022 took a median of {fix:.0f} days to close.")

    lit_total = int(_num(b.get("lit_cases_total")))
    if lit_total:
        facts.append(f"HPD housing-court cases since 2019: {lit_total}; most recent: "
                     f"{b.get('last_case_type', 'n/a')} opened {str(b.get('last_case_date', ''))[:10]}"
                     f" (status: {b.get('last_case_status', 'n/a')}).")
    else:
        facts.append("No HPD housing-court cases against this building since 2019.")

    hp, zp = _num(b.get("heat_risk_pct")), _num(b.get("hazard_risk_pct"))
    facts.append(f"Model forecast for winter 2025-26 (a prediction, not a count): heat-complaint risk is "
                 f"{pct_phrase(hp)} ({risk_level(hp)}); hazardous-violation risk is "
                 f"{pct_phrase(zp)} ({risk_level(zp)}).")

    if h22 + h23 + h24 == 0 and not oc and not lit_total:
        facts.append("Few records exist for this building, which can mean good conditions "
                     "or under-reporting.")
    return facts


def rent_timing_fact(borough_code, seasonality):
    """seasonality: dict {borough_name: {month_int: index}} from rent_seasonality.csv."""
    name = BOROUGH_NAMES.get(str(borough_code))
    si = seasonality.get(name) or seasonality.get("NYC")
    if not si:
        return None
    lo, hi = min(si, key=si.get), max(si, key=si.get)
    gap = (si[hi] / si[lo] - 1) * 100
    note = " (Staten Island has few listings, so this pattern is noisy.)" if name == "Staten Island" else ""
    return (f"In {name or 'NYC'}, asking rents are usually lowest in {MONTHS[lo - 1]} and highest in "
            f"{MONTHS[hi - 1]}, about {gap:.1f}% apart.{note}")


# ----------------------------------------------------------------------------
# Report text
# ----------------------------------------------------------------------------
def template_report(facts, verdict, reasons):
    """Fallback report when no LLM is available."""
    why = "; ".join(reasons)
    return (f"Verdict: {verdict}" + (f" because {why}." if why else ".")
            + "\n\n" + "\n".join(f"- {f}" for f in facts))


PROMPT_VERSION = "v3.1"


def build_prompt(facts, verdict, reasons):
    fact_lines = "\n".join(f"- {f}" for f in facts)
    reason_text = "; ".join(reasons) or "its records look typical"
    return f"""You are a careful housing assistant. Write a short note to a renter in New York City
who is considering an apartment in this building.

Write exactly two short paragraphs of plain prose (110-160 words in total). No headings, no bullet points, no lists.
Paragraph 1: begin with "Our verdict: {verdict}." Then explain why in your own words, using the reasons and facts.
Paragraph 2: mention the building's complaint history, open violations and any housing-court cases, then the rent-timing fact if one is given.
End with one practical question the renter could ask the landlord, written as a direct question.

Strict rules:
- Use ONLY the facts below. Never add a number, date, name, comparison or claim that is not in them.
  Do not say things like "above average", "worse than most" or "longer than usual" unless a fact says so.
- Keep each number attached to what it describes. Percentages describe the model forecast only.
  Never attach a percentage to a count of complaints or violations, or to a number of days.
- Percentages compare with ALL NYC buildings. Never say "for the area" or "in the neighborhood".
- Describe forecasts as forecasts, never as the building's history.
- Heat and hot-water problems are a winter issue (heating season, October to May). Never mention summer.
- A "Typical" risk level is not a warning sign; do not describe it as high or concerning.
- Repair times are medians; do not call them averages or maximums, and do not call them long or short unless a fact says so.
- Speak to the renter as "you".
- Never mention or guess anything about the people who live in the building or the neighborhood's population.
- If a fact says records are few, say this can mean good conditions or under-reporting.

Reasons for the verdict: {reason_text}

Facts:
{fact_lines}

Note to the renter:"""


def llm_report(prompt, model="qwen2.5:7b", host="http://localhost:11434", timeout=180):
    """Ask a local Ollama model. Returns None if Ollama is not running."""
    try:
        r = requests.post(f"{host}/api/generate",
                          json={"model": model, "prompt": prompt, "stream": False,
                                "options": {"temperature": 0.1}},
                          timeout=timeout)
        r.raise_for_status()
        return r.json().get("response", "").strip()
    except Exception:
        return None
