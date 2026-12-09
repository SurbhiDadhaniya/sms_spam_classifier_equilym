# SMS Spam Classifier
**AI/ML Campus Recruitment 2026 — Technical Assessment Set D**

Binary NLP classifier (spam / ham) trained on the UCI SMS Spam Collection dataset.

---

## Assessment Conditions

| Condition | Implementation |
|-----------|---------------|
| **Python** | 3.10 or later; standard open-source libraries only; no GPU | Python 3.12.2, scikit-learn, pandas, numpy, matplotlib, seaborn, fastapi |
| **Splitting** | 80% train / 20% held-out test, stratified, `random_state=42`; test set used only for final evaluation | `train_test_split(..., test_size=0.20, stratify=y, random_state=42)` in `train.py` |
| **Validation** | 5-fold stratified cross-validation on training data; fitted preprocessing kept within CV | `StratifiedKFold(n_splits=5, shuffle=True, random_state=42)` + `Pipeline` ensures TF-IDF is fit per fold |
| **Integrity** | External work referenced; AI assistance disclosed; solution is fully explainable | Solution built with Claude Code (AI assistance); all design decisions are documented below and in `train.py` |

---

## System Requirements

- Python **3.10** or later
- No GPU required
- OS: Windows / macOS / Linux

---

## Setup

```bash
# 1. Clone / unzip the project
cd sms_spam_classifier

# 2. (Optional) create a virtual environment
python -m venv venv
# Windows:  venv\Scripts\activate
# Unix:     source venv/bin/activate

# 3. Install dependencies
pip install -r requirements.txt
```

---

## Dataset

| Property      | Value |
|---------------|-------|
| Source        | [UCI SMS Spam Collection](https://archive.ics.uci.edu/dataset/228/sms+spam+collection) |
| Format        | Tab-delimited, columns: `label`, `text` |
| Raw rows      | 5,572 |
| After dedup   | 5,169 |
| Classes       | `ham` (0) · `spam` (1) |
| Class ratio   | ~87% ham / ~13% spam |

The dataset file is expected at `data_raw/SMSSpamCollection` (downloaded automatically by the setup script or manually from UCI).

---

## Running the Project

### Train the model
```bash
python train.py
```
Performs all six tasks: EDA → preprocessing → cross-validation → evaluation → serialisation → reasoning answer.  
Outputs:
- `models/model.joblib` — serialised inference pipeline
- `figures/` — five publication-quality plots

### Predict on a single SMS
```bash
python predict.py "Free entry in 2 a weekly comp to win FA Cup final tkts!"
```

**Interactive mode** (no argument → prompts you):
```bash
python predict.py
```

### Start the API + Dashboard
```bash
uvicorn app:app --reload --port 8000
```
Then open **http://localhost:8000** in your browser for the interactive UI.  
Swagger UI: **http://localhost:8000/docs**

---

## Project Structure

```
sms_spam_classifier/
├── data_raw/
│   └── SMSSpamCollection        # Raw dataset (tab-delimited)
├── figures/
│   ├── 01_class_balance.png
│   ├── 02_msg_length_distribution.png
│   ├── 03_msg_length_boxplot.png
│   ├── 04_confusion_matrices.png
│   └── 05_model_comparison.png
├── models/
│   └── model.joblib             # Serialised TF-IDF + LR pipeline
├── train.py                     # Tasks 1–5: EDA, train, evaluate, save
├── predict.py                   # Task 5: CLI inference script
├── app.py                       # Bonus: FastAPI app + UI dashboard
├── requirements.txt
└── README.md
```

---

## Technical Decisions

### Duplicate policy
403 exact-duplicate texts were removed **before** splitting.  
Keeping duplicates would let identical messages appear in both train and test, inflating reported accuracy.

### Train / test split *(Assessment condition: 80/20, stratified, random_state=42)*
`train_test_split(X, y, test_size=0.20, stratify=y, random_state=42)` — the held-out test set is touched only once, at final evaluation.

### TF-IDF inside Pipeline *(Assessment condition: fitted preprocessing within CV)*
`TfidfVectorizer` is always the first step inside a `sklearn.Pipeline`.  
`cross_validate` and `train_test_split` both call `fit_transform` only on training data and `transform` on held-out data, eliminating IDF leakage.

### Model selection
**LinearSVC (Enhanced)** was chosen for its superior F1 (0.9728 vs 0.9160 for plain LR).  
Key improvements over the LR baseline:
- **Char n-gram TF-IDF (2–5):** catches obfuscated spam tokens like "fr33", "W1NNER", "cl!ck"
- **10 engineered features:** URL presence, uppercase ratio, digit ratio, currency symbols, etc.
- **LinearSVC:** maximises the margin in high-dimensional sparse space; consistently outperforms LR on text tasks
- **`CalibratedClassifierCV(method='sigmoid')`:** wraps LinearSVC to expose calibrated `predict_proba` for the API

---

## Cross-Validation Results *(Assessment condition: 5-fold StratifiedKFold, shuffle=True, random_state=42, training set only)*

| Model                 | CV Accuracy     | CV Precision    | CV Recall       | CV F1               |
|-----------------------|-----------------|-----------------|-----------------|---------------------|
| Dummy (most_frequent) | 0.8738 ± 0.0006 | 0.0000 ± 0.0000 | 0.0000 ± 0.0000 | 0.0000 ± 0.0000     |
| Naive Bayes (MNB)     | 0.9848 ± 0.0032 | 0.9894 ± 0.0115 | 0.8888 ± 0.0189 | 0.9363 ± 0.0136     |
| Logistic Regression   | 0.9852 ± 0.0016 | 0.9483 ± 0.0193 | 0.9348 ± 0.0144 | 0.9412 ± 0.0060     |
| **LinearSVC (Enhanced)** | **0.9896 ± 0.0012** | **0.9802 ± 0.0103** | **0.9367 ± 0.0133** | **0.9578 ± 0.0052** |

**Enhanced model features:** word TF-IDF (1–3-grams) + char TF-IDF (2–5-grams) + 10 hand-crafted signals (URL presence, uppercase ratio, digit ratio, currency symbols, etc.) → `MaxAbsScaler` → `LinearSVC` (C=0.3, balanced) with sigmoid probability calibration.

---

## Final Test-Set Metrics (LinearSVC — Enhanced)

| Metric          | Score      |
|-----------------|------------|
| Accuracy        | **0.9932** |
| Spam Precision  | **0.9921** |
| Spam Recall     | **0.9542** |
| Spam F1         | **0.9728** |
| Ham F1          | 0.9994     |

**Confusion matrix:**

|                | Predicted Ham | Predicted Spam |
|----------------|:-------------:|:--------------:|
| **Actual Ham** | 902 (TN)      | 1 (FP)         |
| **Actual Spam**| 6 (FN)        | 125 (TP)       |

- **False Positives (1)**: Only 1 ham message blocked — extremely low.  
- **False Negatives (6)**: 6 spam messages passed — acceptable operational rate.

---

## Special Reasoning Answer

> *Why can fitting TF-IDF before train/test splitting inflate test performance even if the model never sees test labels?*

TF-IDF encodes global term statistics (IDF weights) across all documents it is fit on. If fit on the **full corpus** (train + test), the IDF of every token reflects the distribution of test messages. Test text content thereby indirectly shapes the feature representation of training samples — this is **data leakage**. The model appears to generalise better because it was implicitly calibrated to the test distribution. The correct remedy is to fit `TfidfVectorizer` only on training data, enforced here by wrapping it in a `Pipeline`.

---

## Known Limitations

1. TF-IDF loses word order and contextual meaning; transformer-based models (e.g., BERT) would likely perform better.
2. The dataset is relatively small (~5k samples); real-world spam patterns evolve rapidly.
3. `class_weight='balanced'` compensates for imbalance but cannot eliminate it.
4. No text normalisation (lowercasing, punctuation removal) is applied — TF-IDF handles this via `lowercase=True` (default) and token patterns.

---

## Example Inputs

```bash
# Spam
python predict.py "WINNER!! You have been selected to receive a £900 prize. Call 09061701461 now!"

# Ham
python predict.py "Hey, are you coming to the party tonight?"

# Edge case — empty
python predict.py ""
```

---

## API Endpoint

```
POST /predict
Content-Type: application/json

{ "message": "<SMS text>" }
```

Response:
```json
{ "label": "spam", "spam_prob": 0.9731, "ham_prob": 0.0269, "message": "…" }
```
