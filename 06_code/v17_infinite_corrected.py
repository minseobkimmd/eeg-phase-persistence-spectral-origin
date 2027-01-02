# -*- coding: utf-8 -*-
"""v17 corrected infinite-ensemble decomposition: subtract V/K from both B and C."""
import os,sys
import numpy as np,pandas as pd
HERE=os.path.dirname(os.path.abspath(__file__)); ROOT=os.path.dirname(HERE); R=os.environ.get("EEG_RESULTS_DIR", os.path.join(ROOT, "results") if os.path.isdir(os.path.join(ROOT, "results")) else (os.path.join(os.path.dirname(ROOT), "results") if os.path.isdir(os.path.join(os.path.dirname(ROOT), "results")) else os.path.join(ROOT, "04_results")))

def main():
    d=pd.read_csv(os.path.join(R,'PHASE_MARGINALIZATION_RESULTS.csv'))
    rows=[]
    for (ds,ch),g in d.groupby(['dataset','channel']):
        P=g.C_realA.to_numpy(); Y=g.C_realB.to_numpy(); Sall=np.array([[float(x) for x in v.split(';')] for v in g.sur_scalars],float)
        K=Sall.shape[1]; S=Sall.mean(1); V=np.var(Sall,axis=1,ddof=1)
        B_i=(P-S)**2 - V/K
        C_i=(Y-S)*(P-S) - V/K
        L_i=(Y-S)**2 - V/K
        B,C,Vm,L=B_i.mean(),C_i.mean(),V.mean(),L_i.mean()
        lam=C/B if B!=0 else np.nan
        G=(C*C)/(B*L) if B*L>0 else np.nan
        rng=np.random.default_rng(20261720); n=len(P); bs=[]; bB=[]; bV=[]; bC=[]; bL=[]; bG=[]
        for b in range(5000):
            idx=rng.integers(0,n,n)
            bb=B_i[idx].mean(); cc=C_i[idx].mean(); ll=L_i[idx].mean(); vv=V[idx].mean()
            bs.append(cc/bb); bB.append(bb); bV.append(vv); bC.append(cc); bL.append(ll); bG.append((cc*cc)/(bb*ll) if bb*ll>0 else np.nan)
        rows.append(dict(dataset=ds,channel=ch,n=n,K=K,B=B,C=C,V=Vm,B_over_V=B/Vm,C_over_B=C/B,lambda_inf=lam,lambda_ci_lo=np.percentile(bs,2.5),lambda_ci_hi=np.percentile(bs,97.5),
            B_over_V_ci_lo=np.percentile(np.array(bB)/np.array(bV),2.5),B_over_V_ci_hi=np.percentile(np.array(bB)/np.array(bV),97.5),
            C_over_B_ci_lo=np.percentile(np.array(bC)/np.array(bB),2.5),C_over_B_ci_hi=np.percentile(np.array(bC)/np.array(bB),97.5),
            L_inf=L,G_inf=G,G_ci_lo=np.percentile(bG,2.5),G_ci_hi=np.percentile(bG,97.5)))
    out=pd.DataFrame(rows); out.to_csv(os.path.join(R,'INFINITE_ENSEMBLE_ESTIMATE_CORRECTED.csv'),index=False); print(out.round(4).to_string(index=False))
if __name__=='__main__': main()
