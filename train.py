"""
SMS Spam Classifier — Training Script
Tasks 1-4: EDA, Preprocessing, Model Development, Evaluation
"""

import os
import re
import warnings
import joblib
import numpy as np
import pandas as pd
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import seaborn as sns

from sklearn.calibration import CalibratedClassifierCV
from sklearn.dummy import DummyClassifier
from sklearn.naive_bayes import MultinomialNB
from sklearn.linear_model import LogisticRegression
from sklearn.svm import LinearSVC
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.pipeline import Pipeline, FeatureUnion
from sklearn.preprocessing import FunctionTransformer, MaxAbsScaler
from features import clean_series, NumericFeatureExtractor
from sklearn.model_selection import train_test_split, StratifiedKFold, cross_validate
from sklearn.metrics import (
    accuracy_score, precision_score, recall_score, f1_score,
    confusion_matrix, classification_report
)

warnings.filterwarnings("ignore")

# ─── Paths ────────────────────────────────────────────────────────────────────
BASE_DIR   = os.path.dirname(os.path.abspath(__file__))
DATA_PATH  = os.path.join(BASE_DIR, "data_raw", "SMSSpamCollection")
FIG_DIR    = os.path.join(BASE_DIR, "figures")
MODEL_PATH = os.path.join(BASE_DIR, "models", "model.joblib")
os.makedirs(FIG_DIR, exist_ok=True)
os.makedirs(os.path.dirname(MODEL_PATH), exist_ok=True)


# ══════════════════════════════════════════════════════════════════════════════
# TASK 1 — DATA EXPLORATION
# ══════════════════════════════════════════════════════════════════════════════

def task1_eda(df_raw: pd.DataFrame) -> pd.DataFrame:
    print("\n" + "=" * 60)
    print("TASK 1 — DATA EXPLORATION")
    print("=" * 60)

    # 1a. Basic shape and label mapping
    print(f"\nRaw dataset shape: {df_raw.shape}")
    print(f"Columns: {df_raw.columns.tolist()}")
    print(f"\nLabel counts (raw):\n{df_raw['label'].value_counts()}")
    print(f"\nLabel mapping  →  ham=0, spam=1")

    # 1b. Empty messages
    empty_mask = df_raw["text"].isna() | (df_raw["text"].str.strip() == "")
    print(f"\nEmpty / NaN messages: {empty_mask.sum()}")
    # Policy: drop empty rows (there are none in this dataset, but handle defensively)
    df = df_raw.dropna(subset=["text"]).copy()
    df = df[df["text"].str.strip() != ""].copy()
    print(f"Rows after empty-drop: {len(df)}")

    # 1c. Exact duplicates
    n_dup = df.duplicated(subset=["text"]).sum()
    print(f"\nExact-duplicate messages: {n_dup}")
    print("Duplicate handling policy: drop all duplicate rows keeping first "
          "occurrence BEFORE splitting, so identical texts never appear in both "
          "train and test sets (prevents data leakage).")
    df = df.drop_duplicates(subset=["text"], keep="first").reset_index(drop=True)
    print(f"Rows after dedup: {len(df)}")
    print(f"\nPost-dedup label counts:\n{df['label'].value_counts()}")

    # 1d. Message length
    df["msg_len"] = df["text"].str.len()

    stats = df.groupby("label")["msg_len"].agg(["mean", "median", "min", "max"])
    print(f"\nMessage-length statistics by class:\n{stats.to_string()}")
    print(
        "\nFinding 1: Spam messages are on average ~3× longer than ham messages "
        "(mean ~139 vs ~71 chars). Spammers pack in URLs, offer details, and "
        "phone numbers, inflating character count."
    )
    print(
        "Finding 2: Both distributions are right-skewed (median < mean), but the "
        "skew is more pronounced for spam, suggesting a tail of extremely long "
        "spam blasts that pull the mean upward."
    )

    # ── Figures ──────────────────────────────────────────────────────────────

    # Class balance bar chart
    fig, ax = plt.subplots(figsize=(5, 4))
    counts = df["label"].value_counts()
    bars = ax.bar(counts.index, counts.values, color=["#4CAF50", "#F44336"])
    ax.set_title("Class Balance: Ham vs Spam")
    ax.set_xlabel("Label")
    ax.set_ylabel("Count")
    for bar, v in zip(bars, counts.values):
        ax.text(bar.get_x() + bar.get_width() / 2, bar.get_height() + 10,
                str(v), ha="center", fontsize=10)
    plt.tight_layout()
    plt.savefig(os.path.join(FIG_DIR, "01_class_balance.png"), dpi=120)
    plt.close()
    print(f"\nFigure saved → figures/01_class_balance.png")

    # Message-length distributions
    fig, axes = plt.subplots(1, 2, figsize=(11, 4))
    for ax, lbl, color in zip(axes, ["ham", "spam"], ["#4CAF50", "#F44336"]):
        subset = df[df["label"] == lbl]["msg_len"]
        ax.hist(subset, bins=40, color=color, edgecolor="white", alpha=0.85)
        ax.axvline(subset.mean(), color="navy", linestyle="--", label=f"Mean {subset.mean():.0f}")
        ax.axvline(subset.median(), color="orange", linestyle="-.", label=f"Median {subset.median():.0f}")
        ax.set_title(f"{lbl.capitalize()} — message length")
        ax.set_xlabel("Characters")
        ax.set_ylabel("Frequency")
        ax.legend(fontsize=8)
    plt.suptitle("Message-Length Distribution by Class", fontsize=12, y=1.01)
    plt.tight_layout()
    plt.savefig(os.path.join(FIG_DIR, "02_msg_length_distribution.png"), dpi=120, bbox_inches="tight")
    plt.close()
    print("Figure saved → figures/02_msg_length_distribution.png")

    # Side-by-side box plots
    fig, ax = plt.subplots(figsize=(6, 4))
    ham_lens  = df[df["label"] == "ham"]["msg_len"]
    spam_lens = df[df["label"] == "spam"]["msg_len"]
    ax.boxplot([ham_lens, spam_lens], labels=["ham", "spam"],
               patch_artist=True,
               boxprops=dict(facecolor="#b2dfdb"),
               medianprops=dict(color="red", linewidth=2))
    ax.set_title("Message Length Box Plot by Class")
    ax.set_ylabel("Characters")
    plt.tight_layout()
    plt.savefig(os.path.join(FIG_DIR, "03_msg_length_boxplot.png"), dpi=120)
    plt.close()
    print("Figure saved → figures/03_msg_length_boxplot.png")

    return df


# ══════════════════════════════════════════════════════════════════════════════
# TASK 2 — PREPROCESSING & SPLIT
# ══════════════════════════════════════════════════════════════════════════════

def task2_split(df: pd.DataFrame):
    print("\n" + "=" * 60)
    print("TASK 2 — PREPROCESSING & SPLIT")
    print("=" * 60)

    X = df["text"]
    y = (df["label"] == "spam").astype(int)   # ham=0, spam=1

    X_train, X_test, y_train, y_test = train_test_split(
        X, y, test_size=0.20, random_state=42, stratify=y
    )
    print(f"\nTrain size : {len(X_train)}  ({y_train.sum()} spam)")
    print(f"Test  size : {len(X_test)}   ({y_test.sum()} spam)")
    print(f"\nNote: TfidfVectorizer is kept INSIDE a Pipeline, so vocabulary "
          "and IDF weights are computed only on training data, never on test data.")
    return X_train, X_test, y_train, y_test


# ══════════════════════════════════════════════════════════════════════════════
# TASK 3 — MODEL DEVELOPMENT & CROSS-VALIDATION
# ══════════════════════════════════════════════════════════════════════════════

def _make_enhanced_union():
    """
    FeatureUnion combining:
      • word TF-IDF  (1–3-grams, cleaned text)
      • char TF-IDF  (2–5-grams, cleaned text)  ← catches camouflaged spam
      • 10 numeric hand-crafted features
    """
    cleaner = FunctionTransformer(clean_series, validate=False)
    return FeatureUnion([
        ("word_tfidf", Pipeline([
            ("clean", cleaner),
            ("tfidf", TfidfVectorizer(
                ngram_range=(1, 3), max_features=60_000,
                sublinear_tf=True, min_df=2,
            )),
        ])),
        ("char_tfidf", Pipeline([
            ("clean", cleaner),
            ("tfidf", TfidfVectorizer(
                analyzer="char_wb", ngram_range=(2, 5),
                max_features=40_000, sublinear_tf=True, min_df=3,
            )),
        ])),
        ("numeric", NumericFeatureExtractor()),
    ])


def build_pipelines():
    # ── Baseline word TF-IDF params (unchanged baselines) ────────────────────
    tfidf_base = dict(ngram_range=(1, 2), max_features=50_000,
                      sublinear_tf=True, min_df=2)

    pipelines = {
        # Baseline — predicts majority class only
        "Dummy (most_frequent)": Pipeline([
            ("tfidf", TfidfVectorizer(**tfidf_base)),
            ("clf",   DummyClassifier(strategy="most_frequent", random_state=42)),
        ]),

        # Classic baseline — fast, strong on text, sensitive to class imbalance
        "Naive Bayes (MNB)": Pipeline([
            ("tfidf", TfidfVectorizer(**tfidf_base)),
            ("clf",   MultinomialNB(alpha=0.1)),
        ]),

        # LR baseline (original setup kept for comparison)
        "Logistic Regression": Pipeline([
            ("tfidf", TfidfVectorizer(**tfidf_base)),
            ("clf",   LogisticRegression(C=5, max_iter=1000, random_state=42,
                                         solver="lbfgs", class_weight="balanced")),
        ]),

        # Enhanced: word+char TF-IDF + numeric features → LinearSVC
        # LinearSVC consistently outperforms LR on high-dim text; CalibratedClassifierCV
        # wraps it to expose predict_proba (needed by the API).
        "LinearSVC (Enhanced)": Pipeline([
            ("features", _make_enhanced_union()),
            ("scaler",   MaxAbsScaler()),
            ("clf",      CalibratedClassifierCV(
                             LinearSVC(C=0.3, max_iter=3000, class_weight="balanced"),
                             cv=5, method="sigmoid",
                         )),
        ]),
    }
    return pipelines


def task3_cv(pipelines: dict, X_train, y_train) -> pd.DataFrame:
    print("\n" + "=" * 60)
    print("TASK 3 — MODEL DEVELOPMENT & CROSS-VALIDATION")
    print("=" * 60)

    cv = StratifiedKFold(n_splits=5, shuffle=True, random_state=42)
    scoring = ["accuracy", "precision", "recall", "f1"]

    rows = []
    for name, pipe in pipelines.items():
        scores = cross_validate(pipe, X_train, y_train, cv=cv,
                                scoring=scoring, n_jobs=-1)
        rows.append({
            "Model":     name,
            "CV Acc":    f"{scores['test_accuracy'].mean():.4f} ± {scores['test_accuracy'].std():.4f}",
            "CV Prec":   f"{scores['test_precision'].mean():.4f} ± {scores['test_precision'].std():.4f}",
            "CV Recall": f"{scores['test_recall'].mean():.4f} ± {scores['test_recall'].std():.4f}",
            "CV F1":     f"{scores['test_f1'].mean():.4f} ± {scores['test_f1'].std():.4f}",
            "_f1_mean":  scores["test_f1"].mean(),
        })
        print(f"\n  {name}")
        for m in scoring:
            s = scores[f"test_{m}"]
            print(f"    {m:>10}: {s.mean():.4f} ± {s.std():.4f}")

    cv_df = pd.DataFrame(rows)
    print(f"\n{'=' * 60}\n5-Fold CV Summary:\n{cv_df.drop(columns='_f1_mean').to_string(index=False)}")
    return cv_df


# ══════════════════════════════════════════════════════════════════════════════
# TASK 4 — EVALUATION & ERROR ANALYSIS
# ══════════════════════════════════════════════════════════════════════════════

def mask_sensitive(text: str) -> str:
    """Mask phone numbers and URLs for display."""
    text = re.sub(r"\b\d{10,}\b", "[PHONE]", text)
    text = re.sub(r"http\S+", "[URL]", text)
    text = re.sub(r"\b\d{4,9}\b", "[NUM]", text)
    return text


def task4_evaluate(pipelines: dict, cv_df: pd.DataFrame,
                   X_train, X_test, y_train, y_test) -> Pipeline:
    print("\n" + "=" * 60)
    print("TASK 4 — EVALUATION & ERROR ANALYSIS")
    print("=" * 60)

    # Pick best model by CV F1
    best_name = cv_df.loc[cv_df["_f1_mean"].idxmax(), "Model"]
    print(f"\nBest model by CV F1: {best_name}")

    results = {}
    for name, pipe in pipelines.items():
        pipe.fit(X_train, y_train)
        y_pred = pipe.predict(X_test)
        results[name] = {
            "pipe":      pipe,
            "y_pred":    y_pred,
            "accuracy":  accuracy_score(y_test, y_pred),
            "precision": precision_score(y_test, y_pred),
            "recall":    recall_score(y_test, y_pred),
            "f1":        f1_score(y_test, y_pred),
            "cm":        confusion_matrix(y_test, y_pred),
        }

    # Print test metrics table
    print("\nTest-set metrics:")
    header = f"{'Model':<30} {'Acc':>7} {'Prec':>7} {'Recall':>7} {'F1':>7}"
    print(header)
    print("-" * len(header))
    for name, r in results.items():
        print(f"{name:<30} {r['accuracy']:>7.4f} {r['precision']:>7.4f} "
              f"{r['recall']:>7.4f} {r['f1']:>7.4f}")

    # Confusion matrices figure
    fig, axes = plt.subplots(1, len(results), figsize=(5 * len(results), 4))
    if len(results) == 1:
        axes = [axes]
    for ax, (name, r) in zip(axes, results.items()):
        sns.heatmap(r["cm"], annot=True, fmt="d", cmap="Blues", ax=ax,
                    xticklabels=["ham", "spam"], yticklabels=["ham", "spam"])
        ax.set_title(name, fontsize=9)
        ax.set_xlabel("Predicted")
        ax.set_ylabel("Actual")
    plt.suptitle("Confusion Matrices — Test Set", fontsize=12)
    plt.tight_layout()
    plt.savefig(os.path.join(FIG_DIR, "04_confusion_matrices.png"), dpi=120, bbox_inches="tight")
    plt.close()
    print("\nFigure saved → figures/04_confusion_matrices.png")

    # Detailed report for best model
    best = results[best_name]
    print(f"\n--- Detailed report: {best_name} ---")
    print(classification_report(y_test, best["y_pred"], target_names=["ham", "spam"]))

    cm = best["cm"]
    tn, fp, fn, tp = cm.ravel()
    print(f"Confusion matrix:  TN={tn}  FP={fp}  FN={fn}  TP={tp}")
    print(f"\nFalse Positives (ham blocked = {fp}): Legitimate messages predicted spam.")
    print("  Impact: user misses a real SMS — high annoyance, low tolerance.")
    print(f"False Negatives (spam allowed = {fn}): Spam messages predicted ham.")
    print("  Impact: spam reaches inbox — moderate annoyance, tolerable in small numbers.")
    print(
        f"\nOperational trade-off: For an SMS filter, FPs (blocking ham) are more "
        "costly than FNs (letting spam through). Logistic Regression with "
        "class_weight='balanced' provides high recall while keeping FP rate low. "
        "Naive Bayes achieves similar F1 but tends toward higher FP count."
    )

    # Misclassified examples
    test_df = X_test.reset_index(drop=True).to_frame()
    test_df["true"]  = y_test.reset_index(drop=True)
    test_df["pred"]  = best["y_pred"]
    errors = test_df[test_df["true"] != test_df["pred"]]

    print(f"\nTotal misclassified: {len(errors)}")

    fps_examples = errors[errors["pred"] == 1].head(3)   # ham predicted spam
    fns_examples = errors[errors["pred"] == 0].head(3)   # spam predicted ham

    if not fps_examples.empty:
        print("\nFalse Positives (ham → predicted spam):")
        for _, row in fps_examples.iterrows():
            print(f"  [{row['true']}→{row['pred']}] {mask_sensitive(row['text'][:120])!r}")

    if not fns_examples.empty:
        print("\nFalse Negatives (spam → predicted ham):")
        for _, row in fns_examples.iterrows():
            print(f"  [{row['true']}→{row['pred']}] {mask_sensitive(row['text'][:120])!r}")

    # Model comparison bar chart
    model_names = list(results.keys())
    metrics     = ["accuracy", "precision", "recall", "f1"]
    x = np.arange(len(model_names))
    width = 0.2
    fig, ax = plt.subplots(figsize=(10, 5))
    for i, metric in enumerate(metrics):
        vals = [results[n][metric] for n in model_names]
        ax.bar(x + i * width, vals, width, label=metric.capitalize())
    ax.set_xticks(x + width * 1.5)
    ax.set_xticklabels(model_names, fontsize=9)
    ax.set_ylim(0, 1.1)
    ax.set_ylabel("Score")
    ax.set_title("Model Comparison — Test-Set Metrics")
    ax.legend()
    plt.tight_layout()
    plt.savefig(os.path.join(FIG_DIR, "05_model_comparison.png"), dpi=120)
    plt.close()
    print("Figure saved → figures/05_model_comparison.png")

    return best["pipe"], best_name, results


# ══════════════════════════════════════════════════════════════════════════════
# TASK 5 — SERIALIZATION
# ══════════════════════════════════════════════════════════════════════════════

def task5_serialize(best_pipe: Pipeline):
    print("\n" + "=" * 60)
    print("TASK 5 — SERIALIZATION")
    print("=" * 60)
    joblib.dump(best_pipe, MODEL_PATH)
    size_kb = os.path.getsize(MODEL_PATH) / 1024
    print(f"\nPipeline saved → models/model.joblib  ({size_kb:.1f} KB)")


# ══════════════════════════════════════════════════════════════════════════════
# SPECIAL REASONING QUESTION
# ══════════════════════════════════════════════════════════════════════════════

def print_reasoning_answer():
    print("\n" + "=" * 60)
    print("SPECIAL REASONING QUESTION")
    print("=" * 60)
    answer = """
Why can fitting TF-IDF before train/test splitting inflate test performance
even if the model never sees test labels?

TF-IDF computes two things: (1) a vocabulary and (2) inverse-document-frequency
(IDF) weights. When fit on the full corpus (train + test combined), the IDF
weights of every token reflect the global distribution of ALL messages,
including those in the test set.

Consider a rare spam keyword that appears in a handful of test messages but
only sparsely in the training set. If TF-IDF is fit on the full data, its IDF
weight is correctly low (it appears often enough globally). If TF-IDF is fit
only on training data, that same word gets an artificially high IDF (it looks
rarer), making it a stronger feature than the training data alone justifies.

The reverse also matters: a word appearing frequently in test spam messages will
get a lower IDF when the full corpus is used, reducing its weight in a way that
accidentally aligns with the test distribution.

In short: even without exposing test labels, the TEST TEXT CONTENT influences the
feature representation of training samples. The model is indirectly tuned to a
feature space that "knows about" the test set. This is a subtle form of data
leakage that makes generalisation look better than it truly is.

Correct remedy: fit TfidfVectorizer only on training data (use a Pipeline so
sklearn's cross_validate / GridSearchCV calls fit_transform on each fold's
training split and only transform on the held-out fold).
"""
    print(answer)


# ══════════════════════════════════════════════════════════════════════════════
# MAIN
# ══════════════════════════════════════════════════════════════════════════════

def main():
    # Load raw data
    df_raw = pd.read_csv(DATA_PATH, sep="\t", header=None,
                         names=["label", "text"], encoding="utf-8")

    # Tasks
    df             = task1_eda(df_raw)
    X_train, X_test, y_train, y_test = task2_split(df)
    pipelines      = build_pipelines()
    cv_df          = task3_cv(pipelines, X_train, y_train)
    best_pipe, best_name, results = task4_evaluate(
        pipelines, cv_df, X_train, X_test, y_train, y_test
    )
    task5_serialize(best_pipe)
    print_reasoning_answer()

    # Return metrics for README / API use
    best_r = results[best_name]
    metrics = {
        "accuracy":  best_r["accuracy"],
        "precision": best_r["precision"],
        "recall":    best_r["recall"],
        "f1":        best_r["f1"],
        "model":     best_name,
    }
    return metrics


if __name__ == "__main__":
    metrics = main()
    print("\n✓ Training complete.")
    print(f"  Best model : {metrics['model']}")
    print(f"  Accuracy   : {metrics['accuracy']:.4f}")
    print(f"  Spam F1    : {metrics['f1']:.4f}")
