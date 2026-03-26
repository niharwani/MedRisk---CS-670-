"""
app.py — MedRisk AI Dashboard
─────────────────────────────────────────────────────────────────────────────
Flask web application for the CS 670 Final Project.
Core ML / NLP logic lives in clinical_logic.py (extracted from Jupyter notebook).

Routes
------
  GET  /                      → Dashboard (overview)
  GET  /patients              → All patients table
  GET  /alerts                → Alert centre
  GET  /analyze               → Clinical-note analyser (live demo)

  API (JSON)
  GET  /api/stats             → Summary card numbers
  GET  /api/patients          → Full patient list
  GET  /api/trends            → 30-day population trend data
  GET  /api/alerts            → Active (non-dismissed) alerts
  POST /api/analyze           → Analyse a free-text clinical note
  POST /api/send-message      → Send alert message to provider
  POST /api/dismiss-alert/<id>→ Dismiss an alert
  GET  /api/messages          → Message log
─────────────────────────────────────────────────────────────────────────────
"""

from flask import Flask, render_template, jsonify, request, Response
from datetime import datetime
import json
import csv
import io
import random

from clinical_logic import (
    clinical_pipeline,
    generate_patients,
    population_trends,
    get_risk_level,
    HIGH_RISK_KEYWORDS,
    PROVIDERS,
    risk_trend,
)

# ── App setup ─────────────────────────────────────────────────────────────────
app = Flask(__name__)
app.secret_key = "medrisk-cs670-secret"

# ── In-memory data store (populated once at startup) ─────────────────────────
PATIENTS      = generate_patients(50)
MESSAGES_LOG  = []          # list of sent provider messages
TREND_DATA    = population_trends(PATIENTS, days=30)


# ─────────────────────────────────────────────────────────────────────────────
#  Helper utilities
# ─────────────────────────────────────────────────────────────────────────────
def _stats() -> dict:
    """Aggregate dashboard summary numbers."""
    active_alerts = [p for p in PATIENTS if p["alert_active"] and not p["alert_dismissed"]]
    return {
        "total_patients":  len(PATIENTS),
        "high_risk":       sum(1 for p in PATIENTS if p["risk_level"] == "HIGH"),
        "moderate_risk":   sum(1 for p in PATIENTS if p["risk_level"] == "MODERATE"),
        "low_risk":        sum(1 for p in PATIENTS if p["risk_level"] == "LOW"),
        "active_alerts":   len(active_alerts),
        "messages_sent":   len(MESSAGES_LOG),
    }


def _patient_by_id(pid: str):
    return next((p for p in PATIENTS if p["id"] == pid), None)


# ─────────────────────────────────────────────────────────────────────────────
#  Page routes
# ─────────────────────────────────────────────────────────────────────────────
@app.route("/")
def dashboard():
    stats = _stats()
    return render_template("dashboard.html", stats=stats)


@app.route("/patients")
def patients_page():
    return render_template("patients.html")


@app.route("/alerts")
def alerts_page():
    active = [p for p in PATIENTS if p["alert_active"] and not p["alert_dismissed"]]
    return render_template("alerts.html", alert_count=len(active))


@app.route("/analyze")
def analyze_page():
    return render_template("analyze.html")


# ─────────────────────────────────────────────────────────────────────────────
#  JSON API routes
# ─────────────────────────────────────────────────────────────────────────────
@app.route("/api/stats")
def api_stats():
    return jsonify(_stats())


@app.route("/api/patients")
def api_patients():
    """Return patient list; supports ?risk=HIGH|MODERATE|LOW filter and ?q= search."""
    risk_filter = request.args.get("risk", "").upper()
    q           = request.args.get("q", "").lower()

    result = PATIENTS
    if risk_filter in ("HIGH", "MODERATE", "LOW"):
        result = [p for p in result if p["risk_level"] == risk_filter]
    if q:
        result = [p for p in result
                  if q in p["name"].lower()
                  or q in p["id"].lower()
                  or any(q in c.lower() for c in p["conditions"])]

    # Return lightweight version (omit per-patient trend to keep payload small)
    slim = []
    for p in result:
        slim.append({k: v for k, v in p.items() if k != "trend"})
    return jsonify(slim)


@app.route("/api/patient/<pid>")
def api_patient_detail(pid: str):
    p = _patient_by_id(pid)
    if not p:
        return jsonify({"error": "Patient not found"}), 404
    return jsonify(p)


@app.route("/api/trends")
def api_trends():
    return jsonify(TREND_DATA)


@app.route("/api/alerts")
def api_alerts():
    active = [
        {k: v for k, v in p.items() if k != "trend"}
        for p in PATIENTS
        if p["alert_active"] and not p["alert_dismissed"]
    ]
    return jsonify(active)


@app.route("/api/analyze", methods=["POST"])
def api_analyze():
    """Analyse a free-text clinical note and return risk data."""
    data = request.get_json(silent=True) or {}
    text = data.get("text", "").strip()
    if not text:
        return jsonify({"error": "No clinical note provided"}), 400

    result = clinical_pipeline(text)
    return jsonify(result)


@app.route("/api/send-message", methods=["POST"])
def api_send_message():
    """Log a provider alert message."""
    data       = request.get_json(silent=True) or {}
    patient_id = data.get("patient_id")
    message    = data.get("message", "").strip()

    p = _patient_by_id(patient_id)
    if not p:
        return jsonify({"success": False, "error": "Patient not found"}), 404
    if not message:
        return jsonify({"success": False, "error": "Message is empty"}), 400

    entry = {
        "id":           len(MESSAGES_LOG) + 1,
        "patient_id":   patient_id,
        "patient_name": p["name"],
        "risk_level":   p["risk_level"],
        "risk_score":   p["risk_score"],
        "provider":     p["provider"]["name"],
        "specialty":    p["provider"]["specialty"],
        "email":        p["provider"]["email"],
        "message":      message,
        "sent_at":      datetime.now().strftime("%Y-%m-%d %H:%M"),
    }
    MESSAGES_LOG.append(entry)

    return jsonify({"success": True, "message": f"Alert sent to {p['provider']['name']}"})


@app.route("/api/dismiss-alert/<pid>", methods=["POST"])
def api_dismiss_alert(pid: str):
    p = _patient_by_id(pid)
    if not p:
        return jsonify({"success": False}), 404
    p["alert_dismissed"] = True
    return jsonify({"success": True, "active_alerts": len(
        [x for x in PATIENTS if x["alert_active"] and not x["alert_dismissed"]])})


@app.route("/api/messages")
def api_messages():
    return jsonify(list(reversed(MESSAGES_LOG)))     # newest first


@app.route("/api/upload-patients", methods=["POST"])
def api_upload_patients():
    """Upload a CSV file to bulk-add patients. Each row is run through the NLP pipeline."""
    if "file" not in request.files:
        return jsonify({"success": False, "error": "No file attached"}), 400

    f = request.files["file"]
    if not f.filename.lower().endswith(".csv"):
        return jsonify({"success": False, "error": "Please upload a .csv file"}), 400

    try:
        stream = io.StringIO(f.stream.read().decode("utf-8"), newline=None)
    except UnicodeDecodeError:
        return jsonify({"success": False, "error": "File encoding must be UTF-8"}), 400

    reader = csv.DictReader(stream)
    REQUIRED = {"name", "age", "gender", "ward", "clinical_note"}

    added, errors = [], []
    next_id = max((int(p["id"][1:]) for p in PATIENTS), default=0) + 1

    for i, row in enumerate(reader, 1):
        row = {k.strip().lower(): (v or "").strip() for k, v in row.items()}
        missing = REQUIRED - set(row.keys())
        if missing:
            errors.append(f"Row {i}: missing columns: {', '.join(sorted(missing))}")
            continue
        if not row["name"]:
            errors.append(f"Row {i}: name is empty")
            continue
        if not row["clinical_note"]:
            errors.append(f"Row {i}: clinical_note is empty")
            continue
        try:
            age = int(row["age"])
        except ValueError:
            errors.append(f"Row {i}: age must be a number (got '{row['age']}')")
            continue

        seed  = next_id * 137
        res   = clinical_pipeline(row["clinical_note"], seed=seed)
        rng   = random.Random(seed)

        admission = row.get("admission_date") or datetime.now().strftime("%Y-%m-%d")
        gender    = row["gender"].upper()[0] if row.get("gender") else "U"

        patient = {
            "id":              f"P{next_id:04d}",
            "name":            row["name"],
            "age":             age,
            "gender":          gender,
            "ward":            row["ward"],
            "admission_date":  admission,
            "clinical_note":   row["clinical_note"],
            "conditions":      res["conditions"],
            "treatments":      res["treatments"],
            "risk_score":      res["risk_score"],
            "risk_level":      res["risk_level"],
            "risk_color":      res["risk_color"],
            "summary":         res["summary"],
            "provider":        rng.choice(PROVIDERS),
            "alert_active":    res["risk_level"] == "HIGH",
            "alert_dismissed": False,
            "trend":           risk_trend(res["risk_score"], days=30, seed=seed),
        }
        PATIENTS.append(patient)
        added.append(f"P{next_id:04d}")
        next_id += 1

    return jsonify({
        "success": True,
        "added":          len(added),
        "errors":         errors,
        "new_ids":        added,
        "total_patients": len(PATIENTS),
    })


@app.route("/api/template.csv")
def api_template_csv():
    """Return a sample CSV template for patient upload."""
    template = (
        "name,age,gender,ward,admission_date,clinical_note\n"
        "John Smith,65,M,ICU,2024-03-15,"
        "Patient with severe sepsis secondary to pneumonia on vasopressors and broad-spectrum antibiotics.\n"
        "Maria Garcia,45,F,Oncology Ward,2024-03-10,"
        "Patient with metastatic breast cancer on chemotherapy presenting with fever and fatigue.\n"
        "Robert Lee,72,M,Cardiology Ward,2024-03-12,"
        "Elderly patient with acute heart failure exacerbation non-compliant with diuretics.\n"
        "Aisha Khan,38,F,General Medicine,2024-03-18,"
        "Patient with type 2 diabetes and chronic hypertension on insulin and ACE inhibitor.\n"
    )
    return Response(
        template,
        mimetype="text/csv",
        headers={"Content-Disposition": "attachment; filename=patient_template.csv"},
    )


# ─────────────────────────────────────────────────────────────────────────────
#  Entry point
# ─────────────────────────────────────────────────────────────────────────────
if __name__ == "__main__":
    print("\n" + "=" * 60)
    print("  MedRisk AI Dashboard -- CS 670 Final Project")
    print("  Running at: http://127.0.0.1:5000")
    print("=" * 60 + "\n")
    app.run(debug=True, port=5000)
