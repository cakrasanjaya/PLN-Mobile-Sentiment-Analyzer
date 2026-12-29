import time
from pathlib import Path

import joblib
from nlp_utils import preprocess

ROOT = Path(__file__).resolve().parent
ART = ROOT / "artifacts"

feedback_path = ART / "model_bundle_feedback.joblib"
baseline_path = ART / "model_bundle.joblib"

if feedback_path.exists():
    model_path = feedback_path
else:
    model_path = baseline_path

if not model_path.exists():
    raise FileNotFoundError("Model bundle tidak ditemukan di folder artifacts.")

bundle = joblib.load(model_path)
model = bundle["model"]
vectorizer = bundle["vectorizer"]

reviews = [
    "Aplikasi PLN Mobile sangat membantu dan mudah digunakan.",
    "Aplikasi sering error dan pembayaran selalu gagal.",
    "Saya menggunakan aplikasi untuk melihat tagihan listrik.",
    "Pelayanan pengaduan sangat buruk dan tidak ditindaklanjuti.",
    "Aplikasi ini cukup baik untuk kebutuhan listrik sehari-hari."
]

print("PENGUJIAN WAKTU RESPONS MODEL")
print("-" * 48)
print("Model bundle:", model_path.name)

# Warm-up tidak dihitung ke dalam hasil pengukuran.
sample = preprocess(reviews[0])
model.predict(vectorizer.transform([sample]))

times = []
for i, review in enumerate(reviews, start=1):
    start = time.perf_counter()
    clean_text = preprocess(review)
    features = vectorizer.transform([clean_text])
    prediction = model.predict(features)[0]
    elapsed = (time.perf_counter() - start) * 1000
    times.append(elapsed)

    print(f"\nPengujian {i}")
    print(f"Prediksi: {prediction}")
    print(f"Waktu respons: {elapsed:.3f} ms")

print("\n" + "-" * 48)
print(f"Rata-rata waktu respons: {sum(times)/len(times):.3f} ms")
print(f"Waktu tercepat: {min(times):.3f} ms")
print(f"Waktu terlama: {max(times):.3f} ms")
print("\nWaktu ini mencakup preprocessing, transformasi TF-IDF, dan prediksi.")
