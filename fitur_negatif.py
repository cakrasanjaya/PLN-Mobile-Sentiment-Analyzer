from pathlib import Path
import pandas as pd
import matplotlib.pyplot as plt

# Script ini dijalankan dari folder PLN_Mobile_Project_UTS_NLP
BASE_DIR = Path(__file__).resolve().parent
ART_DIR = BASE_DIR / "artifacts"
INPUT_FILE = ART_DIR / "top_features_by_class.csv"
OUTPUT_FILE = ART_DIR / "gambar6_fitur_negatif.png"

if not INPUT_FILE.exists():
    raise FileNotFoundError(
        f"File tidak ditemukan: {INPUT_FILE}\n"
        "Pastikan script dijalankan dari folder proyek yang berisi folder artifacts."
    )

df = pd.read_csv(INPUT_FILE)

required = {"label", "rank", "fitur", "mean_tfidf"}
missing = required - set(df.columns)
if missing:
    raise ValueError(
        f"Kolom berikut tidak ditemukan di top_features_by_class.csv: {sorted(missing)}\n"
        f"Kolom yang tersedia: {list(df.columns)}"
    )

neg = df[df["label"].astype(str).str.strip().str.lower() == "negatif"].copy()
if neg.empty:
    raise ValueError("Tidak ditemukan baris dengan label 'negatif'.")

neg["rank"] = pd.to_numeric(neg["rank"], errors="coerce")
neg["mean_tfidf"] = pd.to_numeric(neg["mean_tfidf"], errors="coerce")
neg = neg.dropna(subset=["rank", "mean_tfidf"])
neg = neg.sort_values("rank").head(10)

if neg.empty:
    raise ValueError("Tidak ada nilai rank/mean_tfidf numerik untuk kelas negatif.")

# Horizontal bar chart of the actual top features from the generated CSV.
plot_df = neg.sort_values("mean_tfidf", ascending=True)

plt.figure(figsize=(9, 5.5))
bars = plt.barh(plot_df["fitur"].astype(str), plot_df["mean_tfidf"])
plt.xlabel("Mean TF-IDF")
plt.ylabel("Fitur")
plt.title("10 Fitur dengan Mean TF-IDF Tertinggi pada Kelas Negatif")

max_value = float(plot_df["mean_tfidf"].max())
plt.xlim(0, max_value * 1.25)

for bar, value in zip(bars, plot_df["mean_tfidf"]):
    plt.text(
        value + max_value * 0.015,
        bar.get_y() + bar.get_height() / 2,
        f"{value:.6f}",
        va="center",
        fontsize=8
    )

plt.tight_layout()
plt.savefig(OUTPUT_FILE, dpi=200, bbox_inches="tight")
plt.close()

print("Berhasil membuat Gambar 6.")
print(f"Sumber data : {INPUT_FILE}")
print(f"File grafik : {OUTPUT_FILE}")
print("\n10 fitur negatif yang digunakan:")
print(neg[["rank", "fitur", "mean_tfidf"]].to_string(index=False))
