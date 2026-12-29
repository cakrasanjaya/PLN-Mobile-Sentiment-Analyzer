
from pathlib import Path
import json
import numpy as np
import pandas as pd
import joblib

from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.svm import LinearSVC
from sklearn.metrics import (
    accuracy_score,
    precision_recall_fscore_support,
    confusion_matrix,
    classification_report
)

from nlp_utils import preprocess

ROOT = Path(__file__).resolve().parent
ART = ROOT / "artifacts"

SEED = 42
C_VALUE = 2.0
LABELS = ["negatif", "netral", "positif"]


def build_vectorizer():
    return TfidfVectorizer(
        lowercase=False,
        token_pattern=r"(?u)\b\w+\b",
        ngram_range=(1, 2),
        min_df=2,
        max_df=0.95,
        sublinear_tf=True,
        norm="l2"
    )


def evaluate(model, vectorizer, data):
    X = vectorizer.transform(
        data["clean_text"].fillna("").astype(str)
    )
    y = data["label"].astype(str).to_numpy()

    pred = model.predict(X)

    p, r, f, support = precision_recall_fscore_support(
        y, pred, labels=LABELS, zero_division=0
    )

    return {
        "accuracy": float(accuracy_score(y, pred)),
        "macro_f1": float(np.mean(f)),
        "weighted_f1": float(np.average(f, weights=support)),
        "per_class": {
            label: {
                "precision": float(pv),
                "recall": float(rv),
                "f1": float(fv),
                "support": int(n)
            }
            for label, pv, rv, fv, n
            in zip(LABELS, p, r, f, support)
        },
        "predictions": pred
    }


def main():
    # Membaca dataset asli
    train = pd.read_csv(ART / "train.csv")
    val = pd.read_csv(ART / "validation.csv")
    test = pd.read_csv(ART / "test.csv")

    feedback = pd.read_csv(ART / "feedback_log_v2.csv")

    # Hanya mengambil feedback yang memiliki label koreksi
    corrections = feedback[
        (feedback["feedback"] == "Tidak sesuai")
        & (feedback["label_koreksi"].isin(LABELS))
    ].copy()

    if corrections.empty:
        raise ValueError("Tidak ada feedback dengan label koreksi valid.")

    # Preprocessing feedback
    corrections["clean_text"] = corrections[
        "teks_ulasan"
    ].apply(preprocess)

    corrections["label"] = corrections["label_koreksi"]

    corrections = corrections[
        corrections["clean_text"].str.strip() != ""
    ]

    # Memeriksa duplikasi identik dengan training
    existing = set(train["clean_text"].fillna("").astype(str))

    corrections = corrections[
        ~corrections["clean_text"].isin(existing)
    ].copy()

    if corrections.empty:
        raise ValueError(
            "Semua data koreksi sudah terdapat dalam training."
        )

    # Data baseline
    X_base = build_vectorizer()
    X_train_base = X_base.fit_transform(
        train["clean_text"].fillna("").astype(str)
    )

    model_base = LinearSVC(
        C=C_VALUE,
        class_weight="balanced",
        random_state=SEED,
        max_iter=10000
    )

    model_base.fit(
        X_train_base,
        train["label"].astype(str)
    )

    # Data training tambahan
    augmented = pd.concat(
        [
            train[["clean_text", "label"]],
            corrections[["clean_text", "label"]]
        ],
        ignore_index=True
    )

    # Model feedback
    X_feedback = build_vectorizer()
    X_train_feedback = X_feedback.fit_transform(
        augmented["clean_text"].fillna("").astype(str)
    )

    model_feedback = LinearSVC(
        C=C_VALUE,
        class_weight="balanced",
        random_state=SEED,
        max_iter=10000
    )

    model_feedback.fit(
        X_train_feedback,
        augmented["label"].astype(str)
    )

    # Evaluasi kedua model pada data yang sama
    results = {}

    for name, model, vectorizer in [
        ("baseline", model_base, X_base),
        ("feedback", model_feedback, X_feedback)
    ]:
        results[name] = {
            "validation": evaluate(model, vectorizer, val),
            "test": evaluate(model, vectorizer, test)
        }

    # Menyimpan model eksperimen tanpa menimpa model awal
    joblib.dump(
        {
            "model": model_feedback,
            "vectorizer": X_feedback,
            "labels": LABELS,
            "model_name": "Linear SVM",
            "C": C_VALUE,
            "seed": SEED,
            "training_count": len(augmented)
        },
        ART / "model_bundle_feedback.joblib"
    )

    # Ringkasan metrik
    summary = {
        "model": "Linear SVM",
        "C": C_VALUE,
        "original_training_count": len(train),
        "feedback_added": len(corrections),
        "augmented_training_count": len(augmented),
        "validation_count": len(val),
        "test_count": len(test),
        "baseline": {},
        "feedback": {}
    }

    for name in ["baseline", "feedback"]:
        for split in ["validation", "test"]:
            result = results[name][split]

            summary[name][split] = {
                key: value
                for key, value in result.items()
                if key != "predictions"
            }

    # Menyimpan perbandingan
    rows = []

    for name in ["baseline", "feedback"]:
        for split in ["validation", "test"]:
            result = results[name][split]

            rows.append({
                "model": name,
                "dataset": split,
                "accuracy": result["accuracy"],
                "macro_f1": result["macro_f1"],
                "weighted_f1": result["weighted_f1"]
            })

    pd.DataFrame(rows).to_csv(
        ART / "feedback_model_comparison.csv",
        index=False
    )

    # Menyimpan confusion matrix model feedback
    pred = results["feedback"]["test"]["predictions"]
    y_test = test["label"].astype(str).to_numpy()

    cm = confusion_matrix(y_test, pred, labels=LABELS)

    pd.DataFrame(
        cm,
        index=LABELS,
        columns=LABELS
    ).to_csv(ART / "confusion_matrix_feedback.csv")

    pd.DataFrame(
        classification_report(
            y_test,
            pred,
            labels=LABELS,
            output_dict=True,
            zero_division=0
        )
    ).T.to_csv(
        ART / "classification_report_feedback.csv"
    )

    with open(
        ART / "feedback_experiment.json",
        "w",
        encoding="utf-8"
    ) as f:
        json.dump(summary, f, ensure_ascii=False, indent=2)

    print("\nEKSPERIMEN FEEDBACK SELESAI")
    print("-" * 45)
    print("Training awal:", len(train))
    print("Feedback ditambahkan:", len(corrections))
    print("Training baru:", len(augmented))

    print("\nPERBANDINGAN HASIL TEST")

    for name in ["baseline", "feedback"]:
        result = results[name]["test"]

        print(f"\nModel: {name}")
        print(f"Accuracy: {result['accuracy']:.4f}")
        print(f"Macro-F1: {result['macro_f1']:.4f}")
        print(f"Weighted-F1: {result['weighted_f1']:.4f}")

    print("\nFile eksperimen tersimpan di folder artifacts.")


if __name__ == "__main__":
    main()
