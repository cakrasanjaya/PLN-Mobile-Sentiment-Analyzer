from pathlib import Path
import json
import numpy as np
import pandas as pd
import joblib
import matplotlib.pyplot as plt
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.linear_model import LogisticRegression
from sklearn.svm import LinearSVC
from sklearn.metrics import (
    accuracy_score, precision_recall_fscore_support,
    classification_report, confusion_matrix
)

ROOT = Path(__file__).resolve().parent
ART = ROOT / "artifacts"
SEED = 42
LABELS = ["negatif", "netral", "positif"]

def main():
    train = pd.read_csv(ART / "train.csv")
    val = pd.read_csv(ART / "validation.csv")
    test = pd.read_csv(ART / "test.csv")
    y_train = train["label"].astype(str).to_numpy()
    y_val = val["label"].astype(str).to_numpy()
    y_test = test["label"].astype(str).to_numpy()

    # Refit TF-IDF only on the UTS training split, using the same UTS settings.
    vectorizer = TfidfVectorizer(
        lowercase=False,
        token_pattern=r"(?u)\b\w+\b",
        ngram_range=(1, 2),
        min_df=2,
        max_df=0.95,
        sublinear_tf=True,
        norm="l2"
    )
    X_train = vectorizer.fit_transform(train["clean_text"].fillna("").astype(str))
    X_val = vectorizer.transform(val["clean_text"].fillna("").astype(str))
    X_test = vectorizer.transform(test["clean_text"].fillna("").astype(str))
    joblib.dump(vectorizer, ART / "tfidf_vectorizer_uas.joblib")

    experiments = []
    best = None
    configs = [
        ("Logistic Regression", [0.1, 1.0, 5.0, 10.0]),
        ("Linear SVM", [0.1, 0.5, 1.0, 2.0])
    ]
    for name, values in configs:
        for c in values:
            if name == "Logistic Regression":
                model = LogisticRegression(
                    C=c, class_weight="balanced",
                    max_iter=3000, random_state=SEED
                )
            else:
                model = LinearSVC(
                    C=c, class_weight="balanced",
                    random_state=SEED, max_iter=10000
                )
            model.fit(X_train, y_train)
            pred = model.predict(X_val)
            p, r, f, _ = precision_recall_fscore_support(
                y_val, pred, labels=LABELS, zero_division=0
            )
            row = {
                "model": name, "C": c,
                "validation_accuracy": accuracy_score(y_val, pred),
                "validation_macro_f1": float(np.mean(f))
            }
            for label, pv, rv, fv in zip(LABELS, p, r, f):
                row[f"{label}_precision"] = pv
                row[f"{label}_recall"] = rv
                row[f"{label}_f1"] = fv
            experiments.append(row)
            if best is None or row["validation_macro_f1"] > best["validation_macro_f1"]:
                best = row

    if best["model"] == "Logistic Regression":
        final_model = LogisticRegression(
            C=best["C"], class_weight="balanced",
            max_iter=3000, random_state=SEED
        )
    else:
        final_model = LinearSVC(
            C=best["C"], class_weight="balanced",
            random_state=SEED, max_iter=10000
        )
    final_model.fit(X_train, y_train)
    pred = final_model.predict(X_test)

    p, r, f, support = precision_recall_fscore_support(
        y_test, pred, labels=LABELS, zero_division=0
    )
    summary = {
        "selected_model": best["model"],
        "selected_C": float(best["C"]),
        "validation_macro_f1": float(best["validation_macro_f1"]),
        "test_accuracy": float(accuracy_score(y_test, pred)),
        "test_macro_f1": float(np.mean(f)),
        "test_weighted_f1": float(np.average(f, weights=support)),
        "tfidf_features": int(X_train.shape[1]),
        "test_per_class": {}
    }
    for label, pv, rv, fv, n in zip(LABELS, p, r, f, support):
        summary["test_per_class"][label] = {
            "precision": float(pv), "recall": float(rv),
            "f1": float(fv), "support": int(n)
        }

    pd.DataFrame(experiments).sort_values(
        "validation_macro_f1", ascending=False
    ).to_csv(ART / "model_comparison_validation.csv", index=False)
    with open(ART / "test_evaluation.json", "w", encoding="utf-8") as f:
        json.dump(summary, f, ensure_ascii=False, indent=2)
    pd.DataFrame(classification_report(
        y_test, pred, labels=LABELS, output_dict=True, zero_division=0
    )).T.to_csv(ART / "classification_report_test.csv")

    cm = confusion_matrix(y_test, pred, labels=LABELS)
    pd.DataFrame(cm, index=LABELS, columns=LABELS).to_csv(
        ART / "confusion_matrix_test.csv"
    )
    plt.figure(figsize=(6, 5))
    plt.imshow(cm)
    plt.title("Confusion Matrix - Test Set")
    plt.xlabel("Prediksi")
    plt.ylabel("Label Aktual")
    plt.xticks(range(3), LABELS)
    plt.yticks(range(3), LABELS)
    for i in range(3):
        for j in range(3):
            plt.text(j, i, str(cm[i, j]), ha="center", va="center")
    plt.tight_layout()
    plt.savefig(ART / "confusion_matrix_test.png", dpi=180)
    plt.close()

    errors = test[["content", "clean_text", "label", "score"]].copy()
    errors["prediksi"] = pred
    errors = errors[errors["label"] != errors["prediksi"]]
    errors.to_csv(ART / "misclassified_test.csv", index=False)

    joblib.dump({
        "model": final_model,
        "vectorizer": vectorizer,
        "labels": LABELS,
        "model_name": best["model"],
        "C": float(best["C"]),
        "seed": SEED
    }, ART / "model_bundle.joblib")

    print(json.dumps(summary, ensure_ascii=False, indent=2))
    print(f"Model tersimpan: {ART / 'model_bundle.joblib'}")

if __name__ == "__main__":
    main()
