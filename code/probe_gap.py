"""Does the embedding predictor reproduce the regional gap? Out-of-fold ridge predictions (as in the paper) from
name-only and contextual embeddings; LATAM gap in observed vs predicted entity-level scores. Output: E45_probe_gap_*.csv"""
import sys, re; sys.path.insert(0,'.')
import numpy as np, pandas as pd
from sklearn.linear_model import Ridge
from sklearn.model_selection import GroupKFold
from common import CACHE, RESULTS, load, complete_models, entity_scores, MODEL_NAMES
emb=CACHE/'embeddings'; meta=pd.read_csv(emb/'entities.csv')
meta['nk']=meta.entidad.map(lambda s: re.sub(r'[^\w]+',' ',str(s).lower()).strip())
m,_=complete_models(verbose=False); d=load(m); d['model']=d.model.map(lambda x: MODEL_NAMES.get(x,x))
T=entity_scores(d).pivot_table(index='entity_id',columns='model',values='score_gpt').reindex(meta.entity_id)
folds=list(GroupKFold(5).split(meta,groups=meta.nk))
for f in ['name','contextual']:
    F=np.load(emb/f'{f}.npy'); out=[]
    for mm in T.columns:
        y=T[mm].to_numpy(); ok=~np.isnan(y); pr=np.full(len(y),np.nan)
        for tr,te in folds:
            tr,te=tr[ok[tr]],te[ok[te]]; pr[te]=Ridge(alpha=10.0).fit(F[tr],y[tr]).predict(F[te])
        x=pd.DataFrame(dict(r=meta.region,y=y,p=pr)).dropna(); g=x.groupby('r')[['y','p']].mean()*100
        out.append(dict(model=mm,**{f'{k}_{ref}':g.loc['LATAM',k]-g.loc[ref,k] for k in ['y','p'] for ref in ['Europe','USA']}))
    pd.DataFrame(out).assign(input=f).to_csv(RESULTS/f"E45_probe_gap_{f}.csv", index=False); print(f); print(pd.DataFrame(out).round(1).to_string(index=False))
