
import re, unicodedata

URL=re.compile(r"(https?://\S+|www\.\S+)",re.I)
EMAIL=re.compile(r"\b[\w.+-]+@[\w.-]+\.[A-Za-z]{2,}\b")
PHONE=re.compile(r"(?<!\w)(?:\+?62|0)8[1-9][0-9\s-]{6,13}(?!\w)")
LONGNUM=re.compile(r"\b\d{8,}\b")
REPEAT=re.compile(r"(.)\1{2,}",re.I)
TOKEN=re.compile(r"(?u)\b\w+\b")

SLANG={
 "gak":"tidak","ga":"tidak","gk":"tidak","nggak":"tidak","enggak":"tidak","tdk":"tidak",
 "udh":"sudah","udah":"sudah","blm":"belum","belom":"belum","bgt":"banget",
 "aja":"saja","yg":"yang","dgn":"dengan","krn":"karena","karna":"karena","dr":"dari",
 "utk":"untuk","apk":"aplikasi","app":"aplikasi","pls":"tolong","please":"tolong",
 "lemot":"lambat","ngelag":"lambat","eror":"error","trs":"terus","trus":"terus",
 "sy":"saya","aq":"saya","gw":"saya","gue":"saya","cs":"customer_service",
 "pasword":"password","pw":"password","nohp":"nomor_hp"
}
# Stopword dibatasi; negasi dan kata kontras/penekanan tetap dipertahankan.
STOP={
 "yang","dan","di","ke","dari","pada","untuk","dengan","ini","itu","saya","aku",
 "kami","kita","anda","kamu","adalah","sebagai","dalam","oleh","atau","juga",
 "saat","ketika","agar","nya","pun","para","tersebut","bagi"
}
NEG={"tidak","bukan","belum","kurang","jangan","tanpa"}

def preprocess(text):
    text=str(text or "")
    for pattern in (URL,EMAIL,PHONE,LONGNUM): text=pattern.sub(" ",text)
    text=unicodedata.normalize("NFKC",text).lower()
    text=REPEAT.sub(r"\1\1",text)
    text=re.sub(r"[^\w\s]"," ",text)
    toks=[SLANG.get(t,t) for t in TOKEN.findall(text)]
    toks=[t for t in toks if t not in STOP and len(t)>1]
    out=[]; i=0
    while i<len(toks):
        if toks[i] in NEG and i+1<len(toks):
            out.append(toks[i]+"_"+toks[i+1]); i+=2
        else:
            out.append(toks[i]); i+=1
    return " ".join(out)
