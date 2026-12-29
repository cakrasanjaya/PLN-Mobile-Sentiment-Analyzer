from pathlib import Path
import json
import matplotlib.pyplot as plt

# Jalankan script ini dari folder proyek PLN_Mobile_Project_UTS_NLP.
BASE_DIR = Path(__file__).resolve().parent
ART_DIR = BASE_DIR / "artifacts"
MANIFEST_FILE = ART_DIR / "manifest.json"
OUTPUT_FILE = ART_DIR / "gambar4_distribusi_label.png"

if not MANIFEST_FILE.exists():
    raise FileNotFoundError(
        f"File tidak ditemukan: {MANIFEST_FILE}\n"
        "Jalankan python step2_build_dataset.py terlebih dahulu."
    )

with MANIFEST_FILE.open("r", encoding="utf-8") as f:
    manifest = json.load(f)

distribution = manifest.get("label_distribution")
if not isinstance(distribution, dict):
    raise ValueError(
        "Kolom 'label_distribution' tidak ditemukan di manifest.json."
    )

labels = ["negatif", "netral", "positif"]
counts = [int(distribution.get(label, 0)) for label in labels]

if sum(counts) == 0:
    raise ValueError("Jumlah label pada manifest.json semuanya nol atau kosong.")

plt.figure(figsize=(8, 5))
bars = plt.bar(labels, counts)

plt.title("Distribusi Label Sentimen Setelah Preprocessing")
plt.xlabel("Label Sentimen")
plt.ylabel("Jumlah Ulasan")
plt.ylim(0, max(counts) * 1.18)

for bar, count in zip(bars, counts):
    plt.text(
        bar.get_x() + bar.get_width() / 2,
        bar.get_height() + max(counts) * 0.025,
        f"{count}",
        ha="center",
        va="bottom",
        fontsize=10
    )

plt.tight_layout()
plt.savefig(OUTPUT_FILE, dpi=200, bbox_inches="tight")
plt.close()

print("Berhasil membuat Gambar 4.")
print(f"Jumlah ulasan setelah preprocessing: {sum(counts)}")
for label, count in zip(labels, counts):
    print(f"{label}: {count}")
print(f"File grafik tersimpan di: {OUTPUT_FILE}")
