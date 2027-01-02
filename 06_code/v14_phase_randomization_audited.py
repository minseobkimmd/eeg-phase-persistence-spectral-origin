# -*- coding: utf-8 -*-
"""v14 Fourier phase randomization preserving magnitude and cross-periodogram; cached 4-s epochs."""
import os,sys,argparse
import numpy as np,pandas as pd
from scipy.fft import rfft,irfft
HERE=os.path.dirname(os.path.abspath(__file__)); ROOT=os.path.dirname(HERE); R=os.environ.get("EEG_RESULTS_DIR", os.path.join(ROOT, "results") if os.path.isdir(os.path.join(ROOT, "results")) else (os.path.join(os.path.dirname(ROOT), "results") if os.path.isdir(os.path.join(os.path.dirname(ROOT), "results")) else os.path.join(ROOT, "04_results")))
sys.path.insert(0,HERE); _CODE_DIR = os.path.join(ROOT, "code") if os.path.isdir(os.path.join(ROOT, "code")) else os.path.join(os.path.dirname(ROOT), "code"); sys.path.insert(0, _CODE_DIR)
from pacf_core_v7 import FS,CYCLES_COMMON,morlet_kernel,filter_valid_batch,unit_phasors,autocorr_sum
from v14_transplantation import c1_curve_from_signal, c1_scalar

def load_two_epochs(ds):
    subj=[]; eA=[]; eB=[]
    for f in sorted(os.listdir(os.path.join(R,f'cache_{ds}'))):
        if not f.endswith('.npz'): continue
        z=np.load(os.path.join(R,f'cache_{ds}',f),allow_pickle=True); d=z['data'].astype(float)
        if d.ndim==3 and d.shape[-1]==T and d.shape[0]>=2:
            subj.append(str(z['subject'])); eA.append(d[0]); eB.append(d[-1])
    return subj,np.array(eA),np.array(eB)
F0=10.0; OMEGA=7.5; CYC=CYCLES_COMMON; T=2000

def randomize_pair(x, rng):
    # same random phase rotation applied to both channels (preserve cross-periodogram)
    X1=rfft(x[0]); X2=rfft(x[1]); n=len(X1)
    psi=rng.uniform(0,2*np.pi,n)
    # keep DC/Nyquist real and leave them unchanged for real inverse
    psi[0]=0; psi[-1]=0
    rot=np.exp(1j*psi)
    y1=irfft(X1*rot,n=T); y2=irfft(X2*rot,n=T)
    return np.vstack([y1,y2])

def main():
    ap=argparse.ArgumentParser(); ap.add_argument('--nsur',type=int,default=19); ap.add_argument('--maxsubjects',type=int,default=0); args=ap.parse_args()
    h=morlet_kernel(FS,F0,omega0=OMEGA); rows=[]
    for ds in ['tdbrain','dortmund']:
        sub,eA,eB=load_two_epochs(ds); n=len(sub)
        if args.maxsubjects: sub=sub[:args.maxsubjects]; eA=eA[:args.maxsubjects]; eB=eB[:args.maxsubjects]; n=len(sub)
        rng=np.random.default_rng(20261660+(0 if ds=='tdbrain' else 1000))
        m=(CYC>=0.5)&(CYC<=5.0)
        for i in range(n):
            A=c1_curve_from_signal(eA[i],h)
            B=c1_curve_from_signal(eB[i],h)
            bank=np.stack([c1_curve_from_signal(randomize_pair(eA[i],rng),h) for _ in range(args.nsur)])
            for c in [0,1]:
                realA=A[c,m]; realB=B[c,m]; surs=bank[:,c,:][:,m]
                if not (np.isfinite(realA).all() and np.isfinite(realB).all() and np.isfinite(surs).all()): raise ValueError('nonfinite data')
                ms=surs.mean(axis=0)
                # single level: realA vs surrogate mean; surrogate mean predicts realB
                rs=np.corrcoef(realA,surs[0])[0,1] if np.isfinite(realA).any() and np.isfinite(surs[0]).any() else np.nan
                print(ds,c,i,args.nsur,flush=True) if False else None
                rows.append(dict(dataset=ds,channel=('O1','O2')[c],subject=sub[i],n_sur=args.nsur,
                    C_real=np.mean(realA),C_sur_mean=np.mean(ms),C_sur_single=np.mean(surs[0]),
                    corr_real_sur0=rs, corr_real_surmean=np.corrcoef(realA,ms)[0,1],
                    mse_real_surmean=np.nanmean((realA-ms)**2), mse_real_sur0=np.nanmean((realA-surs[0])**2),
                    C_realB=np.mean(realB), predict_mse_realsA_realB=np.nanmean((realA-realB)**2),
                    predict_mse_surA_realB=np.nanmean((ms-realB)**2)))
        print('done',ds,flush=True)
    out=pd.DataFrame(rows); out.to_csv(os.path.join(R,'AUDITED_PHASE_RANDOMIZATION_RESULTS.csv'),index=False)
    agg=out.groupby(['dataset','channel']).agg(n=('subject','size'),C_real=('C_real','mean'),C_sur_mean=('C_sur_mean','mean'),C_sur_single=('C_sur_single','mean'),
        corr_real_surmean=('corr_real_surmean','mean'),corr_real_sur0=('corr_real_sur0','mean'),
        mse_real_surmean=('mse_real_surmean','mean'),mse_real_sur0=('mse_real_sur0','mean'),
        predict_mse_realsA_realB=('predict_mse_realsA_realB','mean'),predict_mse_surA_realB=('predict_mse_surA_realB','mean')).reset_index()
    agg.to_csv(os.path.join(R,'AUDITED_PHASE_RANDOMIZATION_AGGREGATE.csv'),index=False); print(agg.round(4).to_string(index=False))
if __name__=='__main__': main()
