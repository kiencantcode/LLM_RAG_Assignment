"""Which Q&A pairs have their cited document in the corpus, and is the answer's text really there?"""
import json,pathlib,re
import numpy as np,pandas as pd
ROOT=pathlib.Path(__file__).resolve().parent.parent
def key(n):
    n=re.sub(r"\.txt$","",str(n).strip());return re.sub(r"_\d{1,2}$","",re.sub(r"[‑–]","-",n).replace("/","_")).strip("_ ").lower()
df=pd.read_excel(ROOT/'RES.xlsx',sheet_name=0).iloc[:,:3];df.columns=['q','a','gold']
files={key(p.name) for p in (ROOT/'Dataset/export_1').glob('*.txt')}
pat=re.compile(r"\d{1,5}/(?:\d{4}/)?[A-ZĐ][A-ZĐ0-9&\-‑–]+",re.I)
df['nums']=[sorted(set(key(m.rstrip('-')) for m in pat.findall(f"{g} {q} {a}"))) for q,a,g in zip(df.q,df.a,df.gold)]
df['gold_cov']=df.gold.map(key).isin(files)
df['any_cov']=[any(n in files for n in ns) for ns in df.nums]
print('gold',df.gold_cov.sum(),'any-mentioned',df.any_cov.sum(),'no number',(df.nums.str.len()==0).sum())
for lo,hi in((0,100),(100,2745)): print(lo,hi,df.gold_cov[lo:hi].sum(),df.any_cov[lo:hi].sum())
# containment: share of the answer's word 8-grams found verbatim anywhere in corpus
def norm(t): return re.sub(r"\s+"," ",re.sub(r"[^\w\s]","",str(t).lower().replace("\n"," "))).split()
N=8
need={}
for i,a in enumerate(df.a):
    w=norm(a)
    for j in range(len(w)-N+1): need.setdefault(hash(tuple(w[j:j+N])),None)
tgt=np.sort(np.fromiter(need,dtype=np.int64));found=set()
for p in (ROOT/'Dataset/export_1').glob('*.txt'):
    w=norm(p.read_text(encoding='utf8'))
    if len(w)<N: continue
    h=np.array([hash(tuple(w[j:j+N])) for j in range(len(w)-N+1)],dtype=np.int64)
    k=np.searchsorted(tgt,h);k[k==len(tgt)]=0
    found.update(h[tgt[k]==h].tolist())
cov=[]
for a in df.a:
    w=norm(a);g=[hash(tuple(w[j:j+N])) for j in range(len(w)-N+1)]
    cov.append(np.mean([x in found for x in g]) if g else 0)
df['ngram_cov']=cov
print(df.ngram_cov.describe())
for t in(.3,.5,.8):print(t,(df.ngram_cov>=t).sum(),'first100',(df.ngram_cov[:100]>=t).sum())
print(df.groupby(['gold_cov','any_cov']).ngram_cov.agg(['count','mean']))
df['nums']=df.nums.map(json.dumps)
df.drop(columns=['q','a']).to_csv(ROOT/'improved/coverage.csv',index_label='idx')
