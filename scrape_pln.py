
from datetime import datetime, timedelta
from pathlib import Path
import hashlib, json, time
import pandas as pd
from google_play_scraper import Sort, reviews, app

ROOT=Path(__file__).resolve().parent
DATA=ROOT/"data"; DATA.mkdir(exist_ok=True)
APP_ID="com.icon.pln123"; LANG="id"; COUNTRY="id"
WINDOW_DAYS=45; PER_STAR=150; PAGE=200; SEED=42

def dt(x):
    try: return pd.to_datetime(x).to_pydatetime().replace(tzinfo=None)
    except Exception: return None

def get_pool(star, cutoff):
    result=[]; token=None; seen=set()
    while True:
        batch, nxt=reviews(APP_ID, lang=LANG, country=COUNTRY, sort=Sort.NEWEST,
                          count=PAGE, filter_score_with=star, continuation_token=token)
        if not batch: break
        old=0
        for x in batch:
            when=dt(x.get("at"))
            if when is None or when<cutoff:
                old+=1
            else:
                result.append(x)
        if old==len(batch) or nxt is None: break
        marker=repr(nxt)
        if marker in seen: break
        seen.add(marker); token=nxt; time.sleep(.15)
    unique={}
    for x in result:
        key=str(x.get("reviewId") or (x.get("content","")+str(x.get("at"))))
        unique[key]=x
    return list(unique.values())

def main():
    now=datetime.now(); cutoff=now-timedelta(days=WINDOW_DAYS)
    rows=[]; pool_counts={}; sample_counts={}
    print(f"PLN Mobile | {cutoff:%Y-%m-%d} s.d. {now:%Y-%m-%d}")
    for star in range(1,6):
        pool=get_pool(star,cutoff)
        pool_counts[str(star)]=len(pool)
        pool=sorted(pool,key=lambda x:dt(x.get("at")) or datetime.min,reverse=True)
        chosen=pool[:PER_STAR]; sample_counts[str(star)]=len(chosen)
        for x in chosen:
            rid=x.get("reviewId") or (str(x.get("content",""))+str(x.get("at")))
            rows.append({
                "content":str(x.get("content") or ""), "score":int(x.get("score") or star),
                "at":str(x.get("at") or ""), "thumbsUpCount":int(x.get("thumbsUpCount") or 0),
                "reviewCreatedVersion":x.get("reviewCreatedVersion"),
                "id":hashlib.sha256(("PLN_UTS_2026|"+str(rid)).encode()).hexdigest()[:12],
                "lang_scraped":"id-id", "scraped_at":now.isoformat(sep=" ",timespec="seconds")
            })
        print(f"Rating {star}: pool={len(pool)}, sampel={len(chosen)}")
    if not rows: raise RuntimeError("Ulasan tidak ditemukan. Periksa koneksi dan package ID.")
    df=pd.DataFrame(rows)
    df.to_csv(DATA/"raw_reviews.csv",index=False,encoding="utf-8-sig")
    context={}
    try:
        meta=app(APP_ID,lang=LANG,country=COUNTRY)
        context={k:meta.get(k) for k in ["title","developer","score","ratings","reviews","installs","updated"]}
    except Exception as e: context={"metadata_error":str(e)}
    summary={
        "app":"PLN Mobile","package_id":APP_ID,"scraped_at":now.isoformat(sep=" ",timespec="seconds"),
        "window_days":WINDOW_DAYS,"window_start":cutoff.isoformat(sep=" ",timespec="seconds"),
        "window_end":now.isoformat(sep=" ",timespec="seconds"),"sample_per_star_target":PER_STAR,
        "pool_count_by_star":pool_counts,"sample_count_by_star":sample_counts,
        "total_pool_count":sum(pool_counts.values()),"total_sample_count":len(df),
        "note":"Maksimal 150 ulasan terbaru per bintang; sampel seimbang bukan distribusi asli seluruh ulasan.",
        "app_context":context
    }
    (DATA/"scrape_summary.json").write_text(json.dumps(summary,ensure_ascii=False,indent=2,default=str),encoding="utf-8")
    print("Tersimpan:",DATA/"raw_reviews.csv")

if __name__=="__main__": main()
