# -*- coding: utf-8 -*-
"""v21 transplantation CIs accounting for repeated recipient and donor roles (two-way cluster bootstrap)."""
import os,sys
import numpy as np,pandas as pd
HERE=os.path.dirname(os.path.abspath(__file__)); ROOT=os.path.dirname(HERE); R=os.environ.get("EEG_RESULTS_DIR", os.path.join(ROOT, "results") if os.path.isdir(os.path.join(ROOT, "results")) else (os.path.join(os.path.dirname(ROOT), "results") if os.path.isdir(os.path.join(os.path.dirname(ROOT), "results")) else os.path.join(ROOT, "04_results")))

def main():
    d=pd.read_csv(os.path.join(R,'SPECTRAL_TRANSPLANTATION_RESULTS.csv'))
    rows=[]; rng=np.random.default_rng(20262100); B=5000
    for (ds,ch),g in d.groupby(['dataset','channel']):
        rec=g.recipient.to_numpy(); don=g.phase_donor.to_numpy(); D=g.D.to_numpy(); ds_=g.d_spectral.to_numpy(); dp=g.d_phase.to_numpy()
        rmap={s:i for i,s in enumerate(np.unique(rec))}; dmap={s:i for i,s in enumerate(np.unique(don))}
        ri=np.array([rmap[s] for s in rec]); di=np.array([dmap[s] for s in don])
        nr=len(rmap); nd=len(dmap)
        point_dom=(D>0).mean(); point_D=D.mean(); point_red=1-ds_.mean()/dp.mean()
        bd=[];bdom=[];bred=[]
        for b in range(B):
            wr=np.bincount(rng.integers(0,nr,nr),minlength=nr).astype(float)
            wd=np.bincount(rng.integers(0,nd,nd),minlength=nd).astype(float)
            w=wr[ri]*wd[di]
            if w.sum()<=0: continue
            bD=np.sum(w*D)/w.sum(); bd_=np.sum(w*(D>0))/w.sum(); bred_=1-(np.sum(w*ds_)/w.sum())/(np.sum(w*dp)/w.sum())
            bd.append(bD);bdom.append(bd_);bred.append(bred_)
        rows.append(dict(dataset=ds,channel=ch,n_pairs=len(g),n_recipients=nr,n_donors=nd,
            D_mean=point_D,D_lo=np.percentile(bd,2.5),D_hi=np.percentile(bd,97.5),
            dominance=point_dom,dominance_lo=np.percentile(bdom,2.5),dominance_hi=np.percentile(bdom,97.5),
            distance_reduction=point_red,distance_reduction_lo=np.percentile(bred,2.5),distance_reduction_hi=np.percentile(bred,97.5)))
    out=pd.DataFrame(rows); out.to_csv(os.path.join(R,'TRANSPLANTATION_CI_AUDITED.csv'),index=False)
    print(out.round(4).to_string(index=False))
if __name__=='__main__': main()
