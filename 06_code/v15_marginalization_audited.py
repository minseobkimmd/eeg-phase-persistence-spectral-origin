# -*- coding: utf-8 -*-
"""v15 phase marginalization: MSE(K) and direct vs spectral/covariance estimators (cleaned 4-s epochs)."""
import os,sys,argparse
import numpy as np,pandas as pd
from scipy.fft import rfft,irfft
from scipy.signal import welch
HERE=os.path.dirname(os.path.abspath(__file__)); ROOT=os.path.dirname(HERE); R=os.environ.get("EEG_RESULTS_DIR", os.path.join(ROOT, "results") if os.path.isdir(os.path.join(ROOT, "results")) else (os.path.join(os.path.dirname(ROOT), "results") if os.path.isdir(os.path.join(os.path.dirname(ROOT), "results")) else os.path.join(ROOT, "04_results")))
sys.path.insert(0,HERE); _CODE_DIR = os.path.join(ROOT, "code") if os.path.isdir(os.path.join(ROOT, "code")) else os.path.join(os.path.dirname(ROOT), "code"); sys.path.insert(0, _CODE_DIR)
from pacf_core_v7 import FS,CYCLES_COMMON,morlet_kernel,filter_valid_batch,unit_phasors,autocorr_sum,gaussian_C1,gaussian_r_curve
from v14_transplantation import c1_curve_from_signal,c1_scalar
from v14_phase_randomization import load_two_epochs,randomize_pair
F0=10.0; OMEGA=7.5; T=2000; CYC=CYCLES_COMMON

def spectral_analytic(x,h):
    # x (2,T); Welch one epoch; analytic Gaussian prediction scalar short-lag C1
    fr,p=welch(x,fs=FS,window='hann',nperseg=2000,noverlap=0,detrend='constant',scaling='density')
    if p.ndim==1:p=p[None,:]
    pred=[]
    for c in range(2):
        r=gaussian_r_curve(p[c],fr,h,CYC/F0); pred.append(np.mean(gaussian_C1(r)[(CYC>=.5)&(CYC<=5.0)]))
    return np.array(pred)

def direct_cov(x,h):
    # x (2,T); filtered complex signal; normalized covariance -> F1
    W=filter_valid_batch(x[None,:,:],h)[0]  # 2,Lv
    k=np.rint(CYC*FS/F0).astype(int); out=[]
    for c in range(2):
        Z=W[c]; L=len(Z)
        if k.max()>=L: out.append(np.nan); continue
        num=np.sum(Z[k]*np.conj(Z[:len(Z)-k])) if False else None
        vals=[]
        for kk in k:
            if kk==0: vals.append(1.0); continue
            a=Z[kk:]; b=Z[:len(Z)-kk]
            rho=np.abs(np.sum(a*np.conj(b)))/np.sqrt(np.sum(np.abs(a)**2)*np.sum(np.abs(b)**2))
            vals.append(gaussian_C1(rho))
        out.append(np.mean(np.asarray(vals)[(CYC>=.5)&(CYC<=5.0)]))
    return np.array(out)

def main():
    ap=argparse.ArgumentParser(); ap.add_argument('--nsur',type=int,default=19); ap.add_argument('--maxsubjects',type=int,default=0); args=ap.parse_args()
    h=morlet_kernel(FS,F0,omega0=OMEGA); rows=[]; sur_scalars=[]
    for ds in ['tdbrain','dortmund']:
        sub,eA,eB=load_two_epochs(ds); n=len(sub)
        if args.maxsubjects: n=min(n,args.maxsubjects); sub=sub[:n]; eA=eA[:n]; eB=eB[:n]
        rng=np.random.default_rng(20261680+(0 if ds=='tdbrain' else 1000))
        for i in range(n):
            realA=c1_curve_from_signal(eA[i],h); realB=c1_curve_from_signal(eB[i],h)
            ana=spectral_analytic(eA[i],h); cov=direct_cov(eA[i],h)
            sur=np.full((args.nsur,2),np.nan); surmean=np.full(2,np.nan)
            for b in range(args.nsur):
                curves=c1_curve_from_signal(randomize_pair(eA[i],rng),h)
                sur[b]=[c1_scalar(curves[c]) for c in range(2)]
            surmean=sur.mean(axis=0)
            for c in range(2):
                rows.append(dict(dataset=ds,channel=('O1','O2')[c],subject=sub[i],
                    C_realA=c1_scalar(realA[c]),C_realB=c1_scalar(realB[c]),C_ana=ana[c],C_cov=cov[c],C_surmean=surmean[c],
                    sur_scalars=';'.join(f'{v:.17g}' for v in sur[:,c])))
        print('done',ds,flush=True)
    out=pd.DataFrame(rows); out.to_csv(os.path.join(R,'AUDITED_PHASE_MARGINALIZATION_RESULTS.csv'),index=False)
    # summaries MSE(K): subsample random subsets of stored surrogates
    sumrows=[]
    for (ds,ch),g in out.groupby(['dataset','channel']):
        S=np.array([[float(x) for x in s.split(';')] for s in g.sur_scalars],float)
        y=g.C_realB.to_numpy(); direct=g.C_realA.to_numpy(); ana=g.C_ana.to_numpy(); cov=g.C_cov.to_numpy()
        rng=np.random.default_rng(20261690)
        for K in sorted({k for k in [1,2,4,8,16,19,S.shape[1]] if k<=S.shape[1]}):
            mses=[]
            for b in range(200):
                idx=rng.choice(S.shape[1],K,replace=False)
                pred=S[:,idx].mean(1); mses.append(np.nanmean((pred-y)**2))
            sumrows.append(dict(dataset=ds,channel=ch,K=K,mse=np.mean(mses),mse_lo=np.percentile(mses,2.5),mse_hi=np.percentile(mses,97.5)))
        sumrows.append(dict(dataset=ds,channel=ch,K='direct_phase',mse=np.nanmean((direct-y)**2),mse_lo=np.nan,mse_hi=np.nan))
        sumrows.append(dict(dataset=ds,channel=ch,K='analytic_PSD',mse=np.nanmean((ana-y)**2),mse_lo=np.nan,mse_hi=np.nan))
        sumrows.append(dict(dataset=ds,channel=ch,K='direct_covariance',mse=np.nanmean((cov-y)**2),mse_lo=np.nan,mse_hi=np.nan))
    sm=pd.DataFrame(sumrows); sm.to_csv(os.path.join(R,'AUDITED_PHASE_MARGINALIZATION_SUMMARY.csv'),index=False); print(sm.round(4).to_string(index=False))
if __name__=='__main__': main()
