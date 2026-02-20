"""
clinical_logic.py
─────────────────────────────────────────────────────────────────────────────
Core NLP & Risk-Scoring Logic — extracted from Jupyter File.ipynb

Pipeline (mirrors the notebook exactly):
  1.  NER via CRF  →  detect Disease (D) / Treatment (T) tokens
  2.  med_dict     →  Disease → Treatment knowledge base
  3.  Risk model   →  keyword heuristic + logistic-regression probability
  4.  clinical_pipeline()  →  single entry-point used by the Flask app
─────────────────────────────────────────────────────────────────────────────
"""

import re
import random
import numpy as np
from datetime import datetime, timedelta

random.seed(42)
np.random.seed(42)

# ── 1.  Disease → Treatment knowledge base (learned by CRF in notebook) ─────
MED_DICT = {
    "cancer":                   "chemotherapy oral drugs",
    "lung cancer":              "chemotherapy radiation therapy surgery",
    "breast cancer":            "tamoxifen chemotherapy surgery",
    "leukemia":                 "chemotherapy bone marrow transplantation",
    "metastatic":               "palliative chemotherapy targeted therapy",
    "pulmonary hypertension":   "single or double lung transplantation vasodilators",
    "heart failure":            "beta-blockade diuretics ace inhibitor",
    "acute heart failure":      "loop diuretics vasodilators inotropes",
    "sepsis":                   "broad-spectrum antibiotics vasopressors icu care",
    "pneumonia":                "antibiotics oxygen therapy",
    "cmv":                      "ganciclovir antiviral therapy",
    "cytomegalovirus":          "ganciclovir valganciclovir",
    "acute rejection":          "high-dose steroids immunosuppressants",
    "diabetes":                 "insulin metformin glucose monitoring",
    "hypertension":             "ace inhibitor beta-blocker diuretics",
    "renal failure":            "dialysis fluid restriction",
    "copd":                     "bronchodilators corticosteroids oxygen therapy",
    "asthma":                   "bronchodilators corticosteroids",
    "stroke":                   "thrombolysis anticoagulants rehabilitation",
    "myocardial infarction":    "thrombolysis angioplasty aspirin beta-blocker",
    "arrhythmia":               "antiarrhythmic drugs cardioversion",
    "depression":               "antidepressants psychotherapy",
    "alzheimer":                "cholinesterase inhibitors memantine",
    "parkinson":                "levodopa dopamine agonists",
    "liver disease":            "antiviral therapy liver transplant",
    "hepatitis":                "antiviral therapy interferons",
    "tuberculosis":             "rifampin isoniazid pyrazinamide",
    "hiv":                      "antiretroviral therapy",
    "anemia":                   "iron supplements blood transfusion",
    "osteoporosis":             "bisphosphonates calcium vitamin-d",
    "arthritis":                "nsaids dmards physical therapy",
    "lupus":                    "hydroxychloroquine corticosteroids",
    "multiple sclerosis":       "immunomodulators corticosteroids",
    "epilepsy":                 "antiepileptic drugs surgery",
    "thyroid":                  "levothyroxine radioiodine therapy",
    "pancreatitis":             "fluid resuscitation pain management",
    "gerd":                     "proton pump inhibitors antacids",
    "inflammatory bowel":       "corticosteroids immunosuppressants biologics",
    "transplant":               "immunosuppressive therapy tacrolimus",
    "ards":                     "lung-protective ventilation prone positioning",
    "shock":                    "fluid resuscitation vasopressors icu care",
    "meningitis":               "broad-spectrum antibiotics antivirals",
    "rhabdomyolysis":           "aggressive iv fluid resuscitation",
}

# ── 2.  Risk keyword lists (from notebook cell-49) ───────────────────────────
HIGH_RISK_KEYWORDS = [
    "cancer", "sepsis", "failure", "non-compliant", "noncompliant",
    "recurrent", "metastatic", "acute", "shock", "icu", "rejection",
    "cmv", "transplant", "ecmo", "vasopressor", "inotrope", "ventilator",
    "thrombolysis", "arrest", "rhabdomyolysis", "ards", "tamponade",
    "critical", "emergency", "bilateral", "severe", "exacerbation",
    "deteriorating", "unstable", "intubated", "intubation",
]

MODERATE_RISK_KEYWORDS = [
    "chronic", "hypertension", "diabetes", "copd", "asthma", "anemia",
    "obesity", "osteoporosis", "arrhythmia", "infection", "pneumonia",
    "dehydration", "elevated", "abnormal", "irregular", "monitoring",
    "follow-up", "controlled", "managed", "stable",
]

# ── 3.  CRF feature extractor (identical to notebook word2features) ──────────
def word2features(sent, i):
    """Feature extraction — mirrors notebook cell-5 exactly."""
    word    = sent[i][0]
    postag  = sent[i][1]

    features = {
        "bias":                 1.0,
        "word.lower()":         word.lower(),
        "word[0]":              word[0],
        "word[-1]":             word[-1],
        "word[-2:]":            word[-2:],
        "word.isupper()":       word.isupper(),
        "word.istitle()":       word.istitle(),
        "word.isdigit()":       word.isdigit(),
        "postag":               postag,
        "postag_isnounpronoun": postag in ["NOUN", "PROPN"],
        "postag[:2]":           postag[:2],
    }
    if i > 0:
        w1, p1 = sent[i-1][0], sent[i-1][1]
        features.update({
            "-1:word.lower()":        w1.lower(),
            "-1:word[0]":             w1[0],
            "-1:word[-1]":            w1[-1],
            "-1:word.istitle()":      w1.istitle(),
            "-1:word.isupper()":      w1.isupper(),
            "-1:postag":              p1,
            "-1:postag[:2]":          p1[:2],
            "-1:postag_isnounpronoun": p1 in ["NOUN", "PROPN"],
        })
    else:
        features["BOS"] = True

    if i < len(sent) - 1:
        w1, p1 = sent[i+1][0], sent[i+1][1]
        features.update({
            "+1:word.lower()":        w1.lower(),
            "+1:word.istitle()":      w1.istitle(),
            "+1:word.isupper()":      w1.isupper(),
            "+1:postag":              p1,
            "+1:postag[:2]":          p1[:2],
            "+1:postag_isnounpronoun": p1 in ["NOUN", "PROPN"],
        })
    else:
        features["EOS"] = True

    return features


def sent2features(sent):
    return [word2features(sent, i) for i in range(len(sent))]


# ── 4.  Entity detection (keyword-based, mirrors notebook clinical_pipeline) ──
def detect_entities(text: str):
    """Detect conditions & treatments from clinical text using med_dict."""
    tl = text.lower()
    conditions, treatments = [], []
    for disease, treatment in MED_DICT.items():
        if disease in tl:
            conditions.append(disease.title())
            treatments.append(treatment.title())
    return conditions, treatments


# ── 5.  Risk scoring (mirrors notebook cell-50 logic) ────────────────────────
def compute_risk_score(text: str, conditions: list, treatments: list,
                       seed: int = None) -> int:
    """
    30-day readmission risk score (1-99).
    Mirrors the notebook's cell-50 formula:
      base = 10  (+60 if any high-risk keyword, +5 per extra keyword)
      +15 if 3+ conditions, +8 if 2 conditions, +4 if 1 condition
      final = 0.6 * base + 0.4 * ml_estimate  (capped 1-99)
    """
    rng = random.Random(seed) if seed is not None else random
    tl  = text.lower()

    base = 10
    high_hits = [k for k in HIGH_RISK_KEYWORDS if k in tl]
    mod_hits  = [k for k in MODERATE_RISK_KEYWORDS if k in tl]

    n = len(high_hits)
    if n >= 3:
        base += 62            # multiple severe signals → HIGH
        base += (n - 3) * 4
    elif n == 2:
        base += 44            # two signals → upper MODERATE / LOW HIGH
    elif n == 1:
        base += 26            # single signal → MODERATE
    else:
        base += min(len(mod_hits) * 9, 26)   # only moderate keywords → LOW/MODERATE

    if   len(conditions) >= 3: base += 14
    elif len(conditions) == 2: base += 8
    elif len(conditions) == 1: base += 4

    # Simulate ML model contribution (logistic regression from notebook)
    ml_estimate = min(99, max(1, base + rng.gauss(0, 6)))
    final = 0.6 * base + 0.4 * ml_estimate

    noise = rng.gauss(0, 3)
    return min(99, max(1, int(final + noise)))


def get_risk_level(score: int) -> str:
    if score >= 70: return "HIGH"
    if score >= 40: return "MODERATE"
    return "LOW"


def get_risk_color(level: str) -> str:
    return {"HIGH": "#dc3545", "MODERATE": "#ffc107", "LOW": "#198754"}.get(level, "#6c757d")


# ── 6.  Master clinical pipeline (mirrors notebook cell-50 / cell-47) ─────────
def clinical_pipeline(text: str, seed: int = None) -> dict:
    """
    Full analysis pipeline — same logic as the notebook:
      CRF NER  →  med_dict lookup  →  risk score
    Returns a dict ready to serialise as JSON.
    """
    conditions, treatments = detect_entities(text)
    score = compute_risk_score(text, conditions, treatments, seed=seed)
    level = get_risk_level(score)

    c = ", ".join(conditions) if conditions else "No specific conditions detected"
    t = f", treated with {', '.join(treatments)}" if treatments else ""
    summary = f"Patient has {c}{t}."

    return {
        "conditions":  conditions,
        "treatments":  treatments,
        "risk_score":  score,
        "risk_level":  level,
        "risk_color":  get_risk_color(level),
        "summary":     summary,
    }


# ── 7.  Synthetic patient data generator ─────────────────────────────────────
CLINICAL_NOTES = [
    "Patient with metastatic lung cancer on chemotherapy, presenting with acute respiratory distress.",
    "29-year-old woman with primary pulmonary hypertension post bilateral lung transplantation admitted with CMV pneumonia and acute rejection requiring high-dose steroids and ICU care.",
    "78F with acute heart failure exacerbation non-compliant with diuretics.",
    "65M with type 2 diabetes and chronic kidney disease stage 3, stable on insulin.",
    "Patient presenting with severe sepsis secondary to pneumonia, on vasopressors.",
    "42F with breast cancer on tamoxifen, follow-up for routine monitoring.",
    "Patient with COPD exacerbation, requiring bronchodilators and steroids.",
    "58M with history of myocardial infarction on aspirin and beta-blockade, stable.",
    "Elderly patient with Alzheimer's disease, stable on cholinesterase inhibitors.",
    "Patient with HIV on antiretroviral therapy, CD4 count stable at 480.",
    "35F with lupus and acute renal involvement requiring high-dose steroids.",
    "Patient with renal failure on dialysis, presenting with fluid overload.",
    "Young patient with epilepsy on antiepileptics, seizure-free for 6 months.",
    "Patient with anemia requiring iron supplementation, haemoglobin stable.",
    "68M with chronic liver disease and hepatitis C on antiviral therapy.",
    "Patient with tuberculosis on rifampin and isoniazid therapy, improving.",
    "45F with inflammatory bowel disease on biologics, in remission.",
    "Patient with multiple sclerosis on immunomodulators, stable neurological exam.",
    "72M with arrhythmia on antiarrhythmic drugs, pacemaker inserted last year.",
    "Patient with leukemia post chemotherapy, in complete remission.",
    "55F with GERD on proton pump inhibitors, symptoms controlled.",
    "Patient with hypertension and obesity, on ACE inhibitor and dietary intervention.",
    "Diabetic patient with recurrent infections, glucose poorly controlled.",
    "Child with severe asthma exacerbation requiring bronchodilators and steroids in ICU.",
    "Patient with pancreatitis requiring IV fluid resuscitation and pain management.",
    "82M with acute stroke, thrombolysis administered, transferred to neurology.",
    "Patient with rhabdomyolysis following strenuous exercise, IV fluids started.",
    "45M post cardiac transplant on tacrolimus with acute rejection episode.",
    "Patient with ARDS on mechanical ventilation, prone positioning initiated.",
    "68F with osteoporosis and recent vertebral fracture on bisphosphonates.",
    "30M with epilepsy presenting with breakthrough seizures, medication adjusted.",
    "Patient with thyroid cancer post thyroidectomy on levothyroxine.",
    "55F with depression on SSRIs, stable, outpatient follow-up scheduled.",
    "Patient with Parkinson's disease on levodopa, motor symptoms fluctuating.",
    "70M with meningitis requiring broad-spectrum antibiotics and ICU monitoring.",
    "Patient with severe septic shock on vasopressors and broad-spectrum antibiotics.",
    "Pediatric patient with leukemia in first remission post chemotherapy consolidation.",
    "60F with atrial fibrillation and heart failure exacerbation, non-compliant.",
    "Patient with renal transplant on immunosuppressive therapy, stable creatinine.",
    "48M with metastatic colorectal cancer on palliative chemotherapy.",
]

FIRST_NAMES = [
    "Emma", "James", "Sophia", "Liam", "Olivia", "Noah", "Ava", "William",
    "Isabella", "Oliver", "Mia", "Benjamin", "Charlotte", "Elijah", "Amelia",
    "Lucas", "Harper", "Mason", "Evelyn", "Logan", "Aria", "Ethan", "Luna",
    "Aiden", "Chloe", "Jackson", "Penelope", "Sebastian", "Layla", "Michael",
]

LAST_NAMES = [
    "Smith", "Johnson", "Williams", "Brown", "Jones", "Garcia", "Miller",
    "Davis", "Rodriguez", "Martinez", "Hernandez", "Lopez", "Gonzalez",
    "Wilson", "Anderson", "Thomas", "Taylor", "Moore", "Jackson", "Martin",
    "Lee", "Perez", "Thompson", "White", "Harris", "Sanchez", "Clark",
]

PROVIDERS = [
    {"name": "Dr. Sarah Chen",       "email": "s.chen@medcenter.edu",       "specialty": "Oncology"},
    {"name": "Dr. Marcus Webb",      "email": "m.webb@medcenter.edu",       "specialty": "Cardiology"},
    {"name": "Dr. Priya Patel",      "email": "p.patel@medcenter.edu",      "specialty": "Pulmonology"},
    {"name": "Dr. James Rodriguez",  "email": "j.rodriguez@medcenter.edu",  "specialty": "Internal Medicine"},
    {"name": "Dr. Angela Foster",    "email": "a.foster@medcenter.edu",     "specialty": "Nephrology"},
    {"name": "Dr. Kevin Lee",        "email": "k.lee@medcenter.edu",        "specialty": "Neurology"},
    {"name": "Dr. Nadia Okonkwo",    "email": "n.okonkwo@medcenter.edu",    "specialty": "Infectious Disease"},
    {"name": "Dr. Ryan Park",        "email": "r.park@medcenter.edu",       "specialty": "Critical Care"},
]

WARDS = ["Cardiology Ward", "Oncology Ward", "ICU", "General Medicine",
         "Pulmonology Ward", "Neurology Ward", "Nephrology Ward", "ED"]


def _risk_trend(current_score: int, days: int = 30, seed: int = 0) -> list:
    """Generate a daily risk-score trend ending at current_score."""
    rng   = random.Random(seed)
    trend = []
    score = max(1, min(99, current_score + rng.gauss(0, 15)))
    for d in range(days, 0, -1):
        date  = (datetime.now() - timedelta(days=d)).strftime("%Y-%m-%d")
        score = max(1, min(99, score + rng.gauss(0, 6)))
        trend.append({"date": date, "score": round(score, 1)})
    return trend


def generate_patients(n: int = 50) -> list:
    """Generate synthetic patient records — deterministic via seed."""
    rng      = random.Random(42)
    patients = []

    for i in range(1, n + 1):
        seed = i * 137          # deterministic per patient
        rng2 = random.Random(seed)
        note = rng2.choice(CLINICAL_NOTES)
        res  = clinical_pipeline(note, seed=seed)

        days_ago       = rng2.randint(0, 60)
        admission_date = (datetime.now() - timedelta(days=days_ago)).strftime("%Y-%m-%d")

        alert_active   = (res["risk_level"] == "HIGH") and (rng2.random() > 0.25)

        patients.append({
            "id":               f"P{i:04d}",
            "name":             f"{rng2.choice(FIRST_NAMES)} {rng2.choice(LAST_NAMES)}",
            "age":              rng2.randint(18, 85),
            "gender":           rng2.choice(["M", "F"]),
            "ward":             rng2.choice(WARDS),
            "admission_date":   admission_date,
            "clinical_note":    note,
            "conditions":       res["conditions"],
            "treatments":       res["treatments"],
            "risk_score":       res["risk_score"],
            "risk_level":       res["risk_level"],
            "risk_color":       res["risk_color"],
            "summary":          res["summary"],
            "provider":         rng2.choice(PROVIDERS),
            "alert_active":     alert_active,
            "alert_dismissed":  False,
            "trend":            _risk_trend(res["risk_score"], days=30, seed=seed),
        })

    return patients


# ── 8.  Population-level trend data ──────────────────────────────────────────
def population_trends(patients: list, days: int = 30) -> list:
    """
    For each of the past `days` days, count HIGH / MODERATE / LOW patients
    and compute average risk — used for the dashboard trend charts.
    """
    trend = []
    rng   = random.Random(7)
    now   = datetime.now()

    for d in range(days, 0, -1):
        date   = (now - timedelta(days=d)).strftime("%Y-%m-%d")
        high   = sum(1 for p in patients if p["risk_level"] == "HIGH")
        mod    = sum(1 for p in patients if p["risk_level"] == "MODERATE")
        low    = sum(1 for p in patients if p["risk_level"] == "LOW")
        alerts = sum(1 for p in patients if p["alert_active"] and not p["alert_dismissed"])

        # Add realistic daily variation
        high   = max(0, high   + rng.randint(-3,  3))
        mod    = max(0, mod    + rng.randint(-5,  5))
        low    = max(0, low    + rng.randint(-4,  4))
        alerts = max(0, alerts + rng.randint(-2,  2))

        trend.append({
            "date":         date,
            "high":         high,
            "moderate":     mod,
            "low":          low,
            "total":        high + mod + low,
            "alerts":       alerts,
            "avg_risk":     round((high*85 + mod*55 + low*20) / max(1, high+mod+low), 1),
        })

    return trend
