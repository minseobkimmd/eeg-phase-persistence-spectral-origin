# -*- coding: utf-8 -*-
"""v22 analytic spectral estimator from Fourier magnitude without Monte Carlo surrogates."""
import os,sys
import numpy as np,pandas as pd
from scipy.fft import rfft
HERE=os.path.dirname(os.path.abspath(__file__)); ROOT=os.path.dirname(HERE); R=os.environ.get("EEG_RESULTS_DIR", os.path.join(ROOT, "results") if os.path.isdir(os.path.join(ROOT, "results")) else (os.path.join(os.path.dirname(ROOT), "results") if os.path.isdir(os.path.join(os.path.dirname(ROOT), "results")) else os.path.join(ROOT, "04_results")))
sys.path.insert(0,HERE); _CODE_DIR = os.path.join(ROOT, "code") if os.path.isdir(os.path.join(ROOT, "code")) else os.path.join(os.path.dirname(ROOT), "code"); sys.path.insert(0, _CODE_DIR)
from pacf_core_v7 import FS,CYCLES_COMMON,morlet_kernel,gaussian_C1
from v14_transplantation import c1_curve_from_signal,c1_scalar
T=2000; F0=10.0; OMEGA=7.5; CYC=CYCLES_COMMON; ML=(CYC>=0.5)&(CYC<=5.0)

def analytic_curve(x,h):
    # x (2,T); use raw Fourier magnitude (periodogram) times kernel magnitude squared
    X=rfft(x,axis=-1)  # 2,nfreq
    nf=X.shape[-1]; H=np.fft.fft(h,n=T)[:nf]
    W=np.abs(X)**2*np.abs(H)[None,:]**2
    # complex analytic autocorrelation from one-sided positive-frequency spectrum
    G=np.zeros((2,T),dtype=complex); G[:,:nf]=W
    ac=np.fft.ifft(G,axis=-1)
    out=[]
    k=np.rint(CYC*FS/F0).astype(int); k=k[k<T]
    for c in range(2):
        rho=np.abs(ac[c]/ac[c,0])
        out.append(gaussian_C1(rho[k]))
    return np.array(out)  # 2 x len(k) but CYC may all within T; assume 161

def main():
    sur=pd.read_csv(os.path.join(R,'PHASE_RANDOMIZATION_RESULTS.csv'))
    h=morlet_kernel(FS,F0,omega0=OMEGA); rows=[]
    for ds in ['tdbrain','dortmund']:
        for f in sorted(os.listdir(os.path.join(R,f'cache_{ds}'))):
            if not f.endswith('.npz'): continue
            z=np.load(os.path.join(R,f'cache_{ds}',f),allow_pickle=True); d=z['data'].astype(float)
            if d.ndim!=3 or d.shape[-1]!=T or d.shape[0]<2: continue
            sub=str(z['subject']); eA=d[0]; eB=d[-1]
            realA=c1_curve_from_signal(eA,h); realB=c1_curve_from_signal(eB,h); ana=analytic_curve(eA,h)
            for c in [0,1]:
                ch=('O1','O2')[c]
                srow=sur[(sur.dataset==ds)&(sur.channel==ch)&(sur.subject==sub)]
                if len(srow)==0: continue
                rows.append(dict(dataset=ds,channel=ch,subject=sub,C_realA=c1_scalar(realA[c]),C_realB=c1_scalar(realB[c]),
                    C_surmean=float(srow.C_sur_mean.iloc[0]),C_analytic=c1_scalar(ana[c])))
        print('done',ds,flush=True)
    out=pd.DataFrame(rows); out.to_csv(os.path.join(R,'ANALYTIC_ESTIMATOR_RESULTS.csv'),index=False)
    rows=[]; rng=np.random.default_rng(20262200)
    for (ds,ch),g in out.groupby(['dataset','channel']):
        a=g.C_analytic.to_numpy(); s=g.C_surmean.to_numpy(); y=g.C_realB.to_numpy(); p=g.C_realA.to_numpy()
        # paired bootstrap of MSEs and differences
        msA=np.mean((y-s)**2); msP=np.mean((y-p)**2); diff=(y-s)**2-(y-a)**2
        bs=[]; bd=[]; bc=[]
        for b in range(2000):
            idx=rng.integers(0,len(g),len(g)); bs.append(np.mean((y[idx]-s[idx])**2)); bd.append(np.mean(diff[idx])); bc.append(np.corrcoef(a[idx],s[idx])[0,1])
        rows.append(dict(dataset=ds,channel=ch,n=len(g),corr_analytic_surmean=np.corrcoef(a,s)[0,1],corr_analytic_realB=np.corrcoef(a,y)[0,1],
            mse_surmean=msA,mse_analytic=np.mean((y-a)**2),mse_direct=msP,delta_surminus_analytic=np.mean(diff),
            delta_lo=np.percentile(bd,2.5),delta_hi=np.percentile(bd,97.5),corr_lo=np.percentile(bc,2.5),corr_hi=np.percentile(bc,97.5)))
    sm=pd.DataFrame(rows); sm.to_csv(os.path.join(R,'ANALYTIC_ESTIMATOR_SUMMARY.csv'),index=False); print(sm.round(4).to_string(index=False))
if __name__=='__main__': main()
