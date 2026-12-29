
from pathlib import Path
import json, pandas as pd
ART=Path(__file__).resolve().parent/"artifacts"
def main():
    f=ART/"manifest.json"
    if not f.exists(): raise FileNotFoundError("Jalankan step2_build_dataset.py dahulu.")
    d=json.loads(f.read_text(encoding="utf-8"))
    print("=== RINGKASAN PROJECT UTS PLN MOBILE ===")
    for k in ["raw_count","duplicate_exact","duplicate_normalized","empty_after_preprocessing",
              "processed_count","label_distribution","train_count","validation_count","test_count",
              "train_distribution","validation_distribution","test_distribution","split_method","tfidf"]:
        print(f"{k}: {d.get(k)}")
    for name in ["before_after_examples.csv","vocabulary_idf.csv","top_features_by_class.csv","tfidf_preview.csv"]:
        print(f"\n=== {name} ===")
        df=pd.read_csv(ART/name)
        print(df.head(20).to_string(index=False))
if __name__=="__main__": main()
