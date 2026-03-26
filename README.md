# MedRisk AI Dashboard
### CS 670 — Final Project

A full-stack clinical decision-support web application that tracks patient risk levels, monitors population-level health trends, and delivers real-time alerts to healthcare providers. Built on top of a **CRF Named Entity Recognition** model trained on medical literature.

---

## Preview

| Dashboard | Patients | Alerts | Analyze |
|:---------:|:--------:|:------:|:-------:|
| Risk trends & summary cards | Searchable patient table | Provider alert centre | Live NLP analyser |

---

## Features

### Patient Risk Dashboard
- **50 synthetic patients** across 8 hospital wards
- Risk classification into **HIGH / MODERATE / LOW** (30-day readmission risk)
- Individual patient records with 30-day risk trend sparklines
- Searchable, filterable patient table

### Population-Level Trend Tracking
- **30-day line chart** showing daily HIGH / MODERATE / LOW patient counts
- **Donut chart** for live risk distribution breakdown
- Alert frequency tracking over time

### Alert System
- Automatic flagging of all HIGH-risk patients (score ≥ 70%)
- Alert cards show: patient info, conditions, treatments, clinical note
- **One-click provider messaging** with pre-filled urgent message
- Dismiss individual alerts or clear all at once

### Provider Messaging
- Pre-drafted alert messages sent to the assigned provider
- Full message log with patient ID, risk score, provider, timestamp
- Unique provider count tracked per session

### Live Clinical Note Analyser
- Paste any clinical note → instant NLP analysis
- Detects **disease** and **treatment** entities via `med_dict` knowledge base
- Highlights risk-contributing keywords in the annotated note
- Risk gauge with score breakdown
- Session analysis history table

### CSV Patient Upload
- Upload a `.csv` file to bulk-add real or custom patients
- Required columns: `name, age, gender, ward, admission_date, clinical_note`
- Each row is automatically run through the full NLP pipeline on upload
- Conditions, treatments, risk score, and alerts are generated instantly
- Download a ready-to-fill **sample template** directly from the UI
- Drag-and-drop file zone with inline success / error feedback
- Patient table refreshes live after upload

---

## ML / NLP Pipeline (from Jupyter Notebook)

The core intelligence comes directly from **`Jupyter File.ipynb`**, which implements:

```
Clinical Note
     │
     ▼
┌─────────────────────────────────────┐
│  spaCy POS Tagging                  │
│  (en_core_web_sm)                   │
└─────────────┬───────────────────────┘
              │
              ▼
┌─────────────────────────────────────┐
│  CRF Named Entity Recognition       │
│  sklearn-crfsuite · F1 = 91.74%     │
│  Labels: D (Disease) / T (Treatment)│
│          O (Other)                  │
└─────────────┬───────────────────────┘
              │
              ▼
┌─────────────────────────────────────┐
│  med_dict Knowledge Base            │
│  Disease → Treatment mapping        │
│  (learned from 2,599 train sentences│
│   + 1,056 test sentences)           │
└─────────────┬───────────────────────┘
              │
              ▼
┌─────────────────────────────────────┐
│  Risk Scoring Model                 │
│  TF-IDF + Logistic Regression       │
│  Mirrors notebook cell-50 formula:  │
│  final = 0.6×base + 0.4×ml_score   │
└─────────────┬───────────────────────┘
              │
              ▼
         Risk Score (1–99%)
         HIGH / MODERATE / LOW
```

### Dataset
Based on the [Identifying Entities in Healthcare Data](https://www.kaggle.com/code/abhishek14398/identifying-entities-in-healthcare-data) dataset from Kaggle:
- **2,599** training sentences from medical literature
- **1,056** test sentences
- Entity labels: `D` (Disease), `T` (Treatment), `O` (Other)
- CRF model achieves **91.74% F1-score** on the test set

---

## Tech Stack

| Layer | Technology |
|-------|-----------|
| ML / NLP | CRF (`sklearn-crfsuite`), spaCy, TF-IDF + Logistic Regression |
| Backend | Python 3 · Flask 3 |
| Frontend | Bootstrap 5 · Chart.js 4 · Bootstrap Icons |
| Data | Synthetic patient records generated from clinical note templates |

---

## Project Structure

```
CS 670/
├── Jupyter File.ipynb       ← Original NLP model notebook
├── clinical_logic.py        ← Core ML/NLP logic (extracted from notebook)
├── app.py                   ← Flask web server (11 API routes)
├── requirements.txt         ← Python dependencies
│
├── templates/
│   ├── base.html            ← Sidebar + topbar layout shell
│   ├── dashboard.html       ← Overview page (charts + alerts)
│   ├── patients.html        ← Patient list with filtering
│   ├── alerts.html          ← Alert centre + message log
│   └── analyze.html         ← Live clinical note analyser
│
└── static/
    ├── css/style.css        ← Dark medical-grade theme
    └── js/app.js            ← Shared JS (sidebar, toast, fetch helper)
```

---

## Setup & Run

### 1. Install dependencies
```bash
python -m pip install -r requirements.txt
```

### 2. Start the server
```bash
python app.py
```

### 3. Open in browser
```
http://127.0.0.1:5000
```

---

## API Reference

| Method | Endpoint | Description |
|--------|----------|-------------|
| `GET` | `/api/stats` | Dashboard summary numbers |
| `GET` | `/api/patients` | All patients (`?risk=HIGH\|MODERATE\|LOW`, `?q=search`) |
| `GET` | `/api/patient/<id>` | Single patient with trend data |
| `GET` | `/api/trends` | 30-day population trend (HIGH/MOD/LOW counts) |
| `GET` | `/api/alerts` | Active (non-dismissed) alerts |
| `POST` | `/api/analyze` | Analyse a clinical note `{ "text": "..." }` |
| `POST` | `/api/send-message` | Send provider alert `{ "patient_id", "message" }` |
| `POST` | `/api/dismiss-alert/<id>` | Dismiss a patient alert |
| `GET` | `/api/messages` | Full provider message log |
| `POST` | `/api/upload-patients` | Bulk-add patients from a CSV file |
| `GET` | `/api/template.csv` | Download the sample CSV upload template |

---

## Team

| Name |
|------|
| Nihar Wani |
| Marilyn Orellana |
| Bhavana Dasari |
| Shreya Mangalagiri |
| Sumaiya Tasneem Syeda |

| | |
|---|---|
| **Course** | CS 670 |
| **Project** | Final Project — Clinical Risk Dashboard |
| **Model** | CRF NER · 91.74% F1 |
| **Data Source** | [Kaggle — Identifying Entities in Healthcare Data](https://www.kaggle.com/code/abhishek14398/identifying-entities-in-healthcare-data) |

---

> **Note:** This dashboard uses synthetic patient data generated from clinical note templates for demonstration purposes. No real patient data is used or stored.
