# -*- coding: utf-8 -*-
"""v16 Fourier-phase exchangeability: optimal weight lambda_K, 1/(K+1), infinite limit."""
import os,sys,json
import numpy as np,pandas as pd
HERE=os.path.dirname(os.path.abspath(__file__)); ROOT=os.path.dirname(HERE); R=os.environ.get("EEG_RESULTS_DIR", os.path.join(ROOT, "results") if os.path.isdir(os.path.join(ROOT, "results")) else (os.path.join(os.path.dirname(ROOT), "results") if os.path.isdir(os.path.join(os.path.dirname(ROOT), "results")) else os.path.join(ROOT, "04_results")))

def load_curve():
    return pd.read_csv(os.path.join(R,'PHASE_RANDOMIZATION_RESULTS.csv'))

def load_scalar():
    return pd.read_csv(os.path.join(R,'PHASE_MARGINALIZATION_RESULTS.csv'))

def lam_from_mse(mYS,mPS,mYP):
    return (mYS+mPS-mYP)/(2*mPS)

def main():
    # 1. verify K=19 curve-level lambda from phase randomization summary
    c=load_curve(); ver=[]
    for (ds,ch),g in c.groupby(['dataset','channel']):
        mYS=g['predict_mse_surA_realB'].mean(); mPS=g['mse_real_surmean'].mean(); mYP=g['predict_mse_realsA_realB'].mean()
        lam=lam_from_mse(mYS,mPS,mYP)
        ver.append(dict(dataset=ds,channel=ch,K=19,lambda_empirical=lam,theory=1/20,mse_Y_S=mYS,mse_P_S=mPS,mse_Y_P=mYP,
             mse_lam0=mYS,mse_lam1=mYP,mse_lam_theory=(1-0.05)**2*mYS+0.05**2*mYP+2*0.05*(1-0.05)*(mYS+mPS-mYP-mYS-mYS+mYP)/2 if False else np.nan,
             mse_lam_opt=np.nan))
    ver=pd.DataFrame(ver)
    # 2. scalar K scaling using stored surrogate scalars
    s=load_scalar(); rows=[]; opt_rows=[]; inf_rows=[]
    for (ds,ch),g in s.groupby(['dataset','channel']):
        P=g.C_realA.to_numpy(); Y=g.C_realB.to_numpy(); S_all=np.array([[float(x) for x in v.split(';')] for v in g.sur_scalars],float)
        rng=np.random.default_rng(20261700); V=np.var(S_all,axis=1,ddof=1)
        inf_rows.append(dict(dataset=ds,channel=ch,n=len(g),B=np.mean((P-g.C_surmean.to_numpy())**2)-np.mean(V)/19,
            C=np.mean((Y-g.C_surmean.to_numpy())*(P-g.C_surmean.to_numpy())),V=np.mean(V),lambda_inf=np.nan))
        for K in [1,2,4,8,16,19]:
            lams=[]; m0=[]; m1=[]; mt=[]; mo=[]
            for b in range(200):
                if K<19:
                    idx=rng.choice(19,K,replace=False); SK=S_all[:,idx].mean(1)
                else: SK=S_all.mean(1)
                mYS=np.mean((Y-SK)**2); mPS=np.mean((P-SK)**2); mYP=np.mean((Y-P)**2)
                lam=lam_from_mse(mYS,mPS,mYP); lams.append(lam)
                m0.append(mYS); m1.append(mYP)
                lt=1/(K+1); pred=(1-lt)*SK+lt*P; mt.append(np.mean((Y-pred)**2))
                predo=(1-lam)*SK+lam*P; mo.append(np.mean((Y-predo)**2))
            rows.append(dict(dataset=ds,channel=ch,K=K,lambda_empirical=np.mean(lams),lambda_sd=np.std(lams),theory=1/(K+1),
                mse_lambda0=np.mean(m0),mse_lambda1=np.mean(m1),mse_lambda_theory=np.mean(mt),mse_lambda_opt=np.mean(mo)))
        # K=19 curve-level from ver for verification
    rows=pd.DataFrame(rows); rows.to_csv(os.path.join(R,'OPTIMAL_PHASE_WEIGHT.csv'),index=False)
    inf=pd.DataFrame(inf_rows); inf['lambda_inf']=inf.C/inf.B; inf.to_csv(os.path.join(R,'INFINITE_ENSEMBLE_ESTIMATE.csv'),index=False)
    ver.to_csv(os.path.join(R,'OPTIMAL_PHASE_WEIGHT_CURVE_LEVEL.csv'),index=False)
    print('CURVE K19\n',ver.round(4).to_string(index=False)); print('\nSCALAR K scaling\n',rows.round(4).to_string(index=False)); print('\nINF\n',inf.round(4).to_string(index=False))
if __name__=='__main__': main()
