
from pathlib import Path
from datetime import datetime
import hashlib, json, warnings
import numpy as np, pandas as pd, matplotlib.pyplot as plt
from scipy.sparse import save_npz
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.model_selection import StratifiedGroupKFold, GroupShuffleSplit
import joblib
from nlp_utils import preprocess

ROOT=Path(__file__).resolve().parent
DATA=ROOT/"data"; ART=ROOT/"artifacts"; ART.mkdir(exist_ok=True)
SEED=42

def label(score):
    return "negatif" if int(score)<=2 else ("netral" if int(score)==3 else "positif")

def dist(df):
    return {k:int(v) for k,v in df.label.value_counts().reindex(
        ["negatif","netral","positif"],fill_value=0).items()}

def split_grouped(df):
    y=df.label.to_numpy(); groups=df.group_id.to_numpy(); idx=np.arange(len(df))
    try:
        sg=StratifiedGroupKFold(n_splits=10,shuffle=True,random_state=SEED)
        fold=np.full(len(df),-1)
        for k,(_,test) in enumerate(sg.split(idx,y,groups)): fold[test]=k
        train=idx[fold<7]; temp=idx[fold>=7]
        sub=df.iloc[temp]
        inner=StratifiedGroupKFold(n_splits=2,shuffle=True,random_state=SEED+1)
        v,t=next(inner.split(np.zeros(len(sub)),sub.label,sub.group_id))
        val=temp[v]; test=temp[t]; method="StratifiedGroupKFold 10-fold + 2-fold"
    except Exception as e:
        warnings.warn(f"Fallback GroupShuffleSplit: {e}")
        outer=GroupShuffleSplit(n_splits=1,test_size=.30,random_state=SEED)
        train,temp=next(outer.split(idx,y,groups))
        sub=df.iloc[temp]
        inner=GroupShuffleSplit(n_splits=1,test_size=.50,random_state=SEED+1)
        v,t=next(inner.split(np.arange(len(sub)),groups=sub.group_id))
        val=temp[v]; test=temp[t]; method="GroupShuffleSplit fallback"
    sets=[set(df.iloc[x].group_id) for x in (train,val,test)]
    assert sets[0].isdisjoint(sets[1]) and sets[0].isdisjoint(sets[2]) and sets[1].isdisjoint(sets[2])
    return train,val,test,method

def main():
    rawfile=DATA/"raw_reviews.csv"; summaryfile=DATA/"scrape_summary.json"
    if not rawfile.exists(): raise FileNotFoundError("Jalankan python scrape_pln.py terlebih dahulu.")
    raw=pd.read_csv(rawfile)
    scrape=json.loads(summaryfile.read_text(encoding="utf-8"))
    raw["content"]=raw.content.fillna("").astype(str)
    raw["score"]=pd.to_numeric(raw.score,errors="coerce")
    raw=raw.dropna(subset=["score"]); raw=raw[raw.score.between(1,5)].copy()
    raw["score"]=raw.score.astype(int)
    raw["raw_norm"]=raw.content.str.lower().str.replace(r"\s+"," ",regex=True).str.strip()
    dup_exact=int(raw.duplicated("content").sum())
    dup_norm=int(raw.duplicated("raw_norm").sum())
    df=raw.copy(); df["label"]=df.score.map(label); df["clean_text"]=df.content.map(preprocess)
    empty=int(df.clean_text.str.strip().eq("").sum())
    df=df[df.clean_text.str.strip().ne("")].reset_index(drop=True)
    df["row_index"]=np.arange(len(df))
    df["group_id"]=df.clean_text.map(lambda x:hashlib.sha256(x.encode()).hexdigest())

    df.sample(min(12,len(df)),random_state=SEED)[
        ["score","label","content","clean_text","id"]
    ].to_csv(ART/"before_after_examples.csv",index=False,encoding="utf-8-sig")

    ti,vi,xi,method=split_grouped(df)
    tr,va,te=(df.iloc[i].copy() for i in (ti,vi,xi))
    vec=TfidfVectorizer(lowercase=False,token_pattern=r"(?u)\b\w+\b",
        ngram_range=(1,2),min_df=2,max_df=.95,sublinear_tf=True,norm="l2")
    Xtr=vec.fit_transform(tr.clean_text); Xva=vec.transform(va.clean_text); Xte=vec.transform(te.clean_text)
    for name,X in [("X_train_tfidf",Xtr),("X_validation_tfidf",Xva),("X_test_tfidf",Xte)]:
        save_npz(ART/f"{name}.npz",X)
    joblib.dump(vec,ART/"tfidf_vectorizer.joblib")
    names=vec.get_feature_names_out()
    pd.DataFrame({"fitur":names,"idf":vec.idf_}).sort_values("idf",ascending=False).to_csv(
        ART/"vocabulary_idf.csv",index=False,encoding="utf-8-sig")
    top=[]
    for lab in ["negatif","netral","positif"]:
        mask=tr.label.to_numpy()==lab
        if mask.sum():
            means=np.asarray(Xtr[mask].mean(axis=0)).ravel()
            for rank,j in enumerate(np.argsort(means)[::-1][:20],1):
                top.append({"label":lab,"rank":rank,"fitur":names[j],"mean_tfidf":float(means[j])})
    pd.DataFrame(top).to_csv(ART/"top_features_by_class.csv",index=False,encoding="utf-8-sig")
    preview=[]
    for d in range(min(5,Xtr.shape[0])):
        row=Xtr.getrow(d)
        for pos in np.argsort(row.data)[::-1][:10]:
            j=row.indices[pos]
            preview.append({"train_doc":d,"label":tr.iloc[d].label,"fitur":names[j],"tfidf":float(row.data[pos])})
    pd.DataFrame(preview).to_csv(ART/"tfidf_preview.csv",index=False,encoding="utf-8-sig")
    for name,part in [("train",tr),("validation",va),("test",te)]:
        part.drop(columns=["raw_norm","group_id"]).to_csv(ART/f"{name}.csv",index=False,encoding="utf-8-sig")
    (ART/"split_indices.json").write_text(json.dumps({
        "seed":SEED,"method":method,"train":tr.row_index.tolist(),
        "validation":va.row_index.tolist(),"test":te.row_index.tolist()
    },indent=2),encoding="utf-8")

    # Grafik rating dan panjang teks
    rc=raw.score.value_counts().reindex([1,2,3,4,5],fill_value=0)
    plt.figure(figsize=(7,4)); rc.plot(kind="bar"); plt.title("Distribusi Rating Sampel PLN Mobile")
    plt.xlabel("Rating"); plt.ylabel("Jumlah"); plt.xticks(rotation=0); plt.tight_layout()
    plt.savefig(ART/"gambar1_distribusi_rating.png",dpi=180); plt.close()
    lens=raw.content.str.split().str.len()
    plt.figure(figsize=(7,4)); plt.hist(lens,bins=20); plt.title("Panjang Ulasan PLN Mobile")
    plt.xlabel("Jumlah kata"); plt.ylabel("Frekuensi"); plt.tight_layout()
    plt.savefig(ART/"gambar1b_panjang_ulasan.png",dpi=180); plt.close()
    pool=scrape["pool_count_by_star"]; samp=scrape["sample_count_by_star"]; x=np.arange(1,6)
    plt.figure(figsize=(7,4))
    plt.bar(x-.18,[pool[str(i)] for i in x],.36,label="Pool 45 hari")
    plt.bar(x+.18,[samp[str(i)] for i in x],.36,label="Sampel")
    plt.title("Pool Ulasan dan Sampel per Rating"); plt.xlabel("Rating"); plt.ylabel("Jumlah")
    plt.xticks(x); plt.legend(); plt.tight_layout(); plt.savefig(ART/"gambar2_pool_dan_sampel.png",dpi=180); plt.close()
    s=pd.DataFrame({"Train":pd.Series(dist(tr)),"Validation":pd.Series(dist(va)),
                    "Test":pd.Series(dist(te))}).reindex(["negatif","netral","positif"])
    ax=s.plot(kind="bar",figsize=(7,4)); ax.set_title("Distribusi Label per Split")
    ax.set_xlabel("Label"); ax.set_ylabel("Jumlah"); plt.xticks(rotation=0); plt.tight_layout()
    plt.savefig(ART/"gambar3_distribusi_split.png",dpi=180); plt.close()

    sparsity=1-Xtr.nnz/(Xtr.shape[0]*Xtr.shape[1]) if Xtr.shape[0]*Xtr.shape[1] else 0
    manifest={
      "created_at":datetime.now().isoformat(sep=" ",timespec="seconds"),
      "raw_count":int(len(raw)),"duplicate_exact":dup_exact,"duplicate_normalized":dup_norm,
      "empty_after_preprocessing":empty,"processed_count":int(len(df)),
      "label_distribution":dist(df),"train_count":len(tr),"validation_count":len(va),"test_count":len(te),
      "train_distribution":dist(tr),"validation_distribution":dist(va),"test_distribution":dist(te),
      "split_method":method,"seed":SEED,"group_overlap":False,
      "tfidf":{"ngram_range":[1,2],"min_df":2,"max_df":.95,"sublinear_tf":True,
        "lowercase":False,"token_pattern":r"(?u)\b\w+\b","fit_on":"train_only",
        "vocabulary_size":int(Xtr.shape[1]),"train_shape":list(Xtr.shape),
        "validation_shape":list(Xva.shape),"test_shape":list(Xte.shape),
        "train_sparsity_percent":round(float(sparsity*100),3)},
      "weak_label":{"1-2":"negatif","3":"netral","4-5":"positif"},
      "sampling":scrape
    }
    (ART/"manifest.json").write_text(json.dumps(manifest,ensure_ascii=False,indent=2),encoding="utf-8")
    print(json.dumps(manifest,ensure_ascii=False,indent=2))
    print("\nSelesai. Periksa folder artifacts/.")

if __name__=="__main__": main()
