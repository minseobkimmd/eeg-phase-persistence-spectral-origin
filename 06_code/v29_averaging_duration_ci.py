# -*- coding: utf-8 -*-
"""v29 per-duration bootstrap CIs for spectral averaging order effects."""
import os,sys
import numpy as np,pandas as pd
HERE=os.path.dirname(os.path.abspath(__file__)); ROOT=os.path.dirname(HERE); R=os.environ.get("EEG_RESULTS_DIR", os.path.join(ROOT, "results") if os.path.isdir(os.path.join(ROOT, "results")) else (os.path.join(os.path.dirname(ROOT), "results") if os.path.isdir(os.path.join(os.path.dirname(ROOT), "results")) else os.path.join(ROOT, "04_results")))
sys.path.insert(0,HERE); _CODE_DIR = os.path.join(ROOT, "code") if os.path.isdir(os.path.join(ROOT, "code")) else os.path.join(os.path.dirname(ROOT), "code"); sys.path.insert(0, _CODE_DIR)
from v27_spectral_averaging import pivot, eval_tr, gains

def main():
    raw=pd.read_csv(os.path.join(R,'ANALYTIC_DURATION_RAW.csv')); raw=raw[raw.valid_24].copy()
    conds={}
    for n in [1,2,4,8,12]:
        conds[n]=[]
        for tr_ds,te_ds in [('tdbrain','dortmund'),('dortmund','tdbrain')]:
            tr=pivot(raw,tr_ds,n); te=pivot(raw,te_ds,n); conds[n].append((tr_ds,te_ds,tr,te))
    rng=np.random.default_rng(20262900); B=5000
    arr={n:{k:[] for k in ['G_M','G_E','Delta_G','Delta_G_common','G_M_to_E']} for n in conds}
    for b in range(B):
        it=rng.integers(0,570,570); idd=rng.integers(0,606,606); im={'tdbrain':it,'dortmund':idd}
        for n,cs in conds.items():
            vals={k:[] for k in arr[n]}
            for tr_ds,te_ds,tr,te in cs:
                trb=tr.iloc[im[tr_ds]]; teb=te.iloc[im[te_ds]]; l=eval_tr(trb,teb,n); g=gains(l,n)
                for k in vals: vals[k].append(g[k])
            for k in arr[n]: arr[n][k].append(np.mean(vals[k]))
        if (b+1)%500==0: print('b',b+1,flush=True)
    df=pd.read_csv(os.path.join(R,'SPECTRAL_AVERAGING_RESULTS.csv'))
    out=[]
    for n in conds:
        for k in arr[n]:
            out.append(dict(n_epochs=n,duration_s=4*n,metric=k,point=df[df.n_epochs==n][k].mean(),
                ci_lo=np.percentile(arr[n][k],2.5),ci_hi=np.percentile(arr[n][k],97.5)))
    pd.DataFrame(out).to_csv(os.path.join(R,'SPECTRAL_AVERAGING_DURATION_CI.csv'),index=False)
    print(pd.DataFrame(out).assign(point=lambda x:100*x.point,ci_lo=lambda x:100*x.ci_lo,ci_hi=lambda x:100*x.ci_hi).round(4).to_string(index=False))
if __name__=='__main__': main()
