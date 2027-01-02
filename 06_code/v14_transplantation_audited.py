# -*- coding: utf-8 -*-
"""v14 spectral transplantation on cleaned 4-s epochs (fixed common kernel)."""
from __future__ import annotations
import os,sys,json,time
import numpy as np,pandas as pd
from scipy.fft import rfft, irfft
HERE=os.path.dirname(os.path.abspath(__file__)); ROOT=os.path.dirname(HERE); R=os.environ.get("EEG_RESULTS_DIR", os.path.join(ROOT, "results") if os.path.isdir(os.path.join(ROOT, "results")) else (os.path.join(os.path.dirname(ROOT), "results") if os.path.isdir(os.path.join(os.path.dirname(ROOT), "results")) else os.path.join(ROOT, "04_results")))
sys.path.insert(0,HERE); _CODE_DIR = os.path.join(ROOT, "code") if os.path.isdir(os.path.join(ROOT, "code")) else os.path.join(os.path.dirname(ROOT), "code"); sys.path.insert(0, _CODE_DIR)
from pacf_core_v7 import FS,CYCLES_COMMON,morlet_kernel,filter_valid_batch,unit_phasors,autocorr_sum,gaussian_C1,spectral_centroid
F0=10.0; OMEGA=7.5; T=2000; CYC=CYCLES_COMMON; MLAG=(CYC>=0.5)&(CYC<=5.0)

def load_epochs(ds):
    subj=[]; e1=[]
    for f in sorted(os.listdir(os.path.join(R,f'cache_{ds}'))):
        if not f.endswith('.npz'): continue
        z=np.load(os.path.join(R,f'cache_{ds}',f),allow_pickle=True)
        d=z['data'].astype(float)
        if d.ndim==3 and d.shape[-1]==T:
            subj.append(str(z['subject'])); e1.append(d[0])
    return subj,np.array(e1)

def c1_curve_from_signal(x,h):
    # x (2,T); use first channel only for transplantation (or return both)
    W=filter_valid_batch(x[None,:,:],h); u,_=unit_phasors(W); S,N=autocorr_sum(u)
    k=np.rint(CYC*FS/F0).astype(int); Lv=W.shape[-1]
    out=[]
    for c in range(2):
        if k.max()<Lv: out.append(np.abs(S[c,k]/N[k]))
        else: out.append(np.full(len(CYC),np.nan))
    return np.array(out)

def c1_scalar(curve):
    return np.mean(curve[(CYC>=0.5)&(CYC<=5.0)])

def make_hybrid(xmag,xphase):
    # xmag, xphase (T,)
    Xm=rfft(xmag); Xp=rfft(xphase)
    H=np.abs(Xm)*np.exp(1j*np.angle(Xp))
    return irfft(H,n=T)

def main():
    import argparse; ap=argparse.ArgumentParser(); ap.add_argument('--maxsubjects',type=int,default=0); ap.add_argument('--npairs',type=int,default=5); ap.add_argument('--seed',type=int,default=20261640); args=ap.parse_args()
    h=morlet_kernel(FS,F0,omega0=OMEGA)
    allout=[]
    for ds in ['tdbrain','dortmund']:
        sub,e=load_epochs(ds); n=len(sub)
        if args.maxsubjects: n=min(n,args.maxsubjects)
        sub=sub[:n]; e=e[:n]
        print(ds,'n',n,flush=True)
        # original C1 for channel 0 and 1
        orig=np.full((n,2,len(CYC)),np.nan)
        for i in range(n): orig[i]=c1_curve_from_signal(e[i],h)
        orig_s=np.nanmean(orig,axis=2)  # scalar per channel
        # use channel 0 primary (single channel per directive), also channel1
        rng=np.random.default_rng(args.seed+(0 if ds=='tdbrain' else 1000))
        for c in [0,1]:
            base=orig[:,c,:]; bs=np.mean(base[:,MLAG],axis=1)
            for k in range(args.npairs):
                perm=rng.permutation(n)  # recipient i -> magnitude i, phase donor perm[i]
                for i in range(n):
                    j=perm[i]
                    if j==i: continue
                    hy=make_hybrid(e[i,c],e[j,c])
                    # preserve amplitude shape; but std may differ? hybrid magnitude exactly, std preserved from xmag
                    ch=c1_curve_from_signal(np.vstack([hy,hy]),h)[0]
                    cs=c1_scalar(ch)
                    dspec=np.mean((ch[MLAG]-base[i,MLAG])**2); dphase=np.mean((ch[MLAG]-base[j,MLAG])**2)
                    D=dphase-dspec
                    # curve correlations
                    if not np.isfinite(np.stack([base[i],base[j],ch])[:,MLAG]).all(): raise ValueError("nonfinite donor data")
                    if np.isfinite(ch[MLAG]).all():
                        r_spec=np.corrcoef(ch[MLAG],base[i,MLAG])[0,1]; r_phase=np.corrcoef(ch[MLAG],base[j,MLAG])[0,1]
                    else: r_spec=r_phase=np.nan
                    allout.append(dict(dataset=ds,channel=('O1','O2')[c],pair_rep=k,recipient=sub[i],phase_donor=sub[j],
                        C_hybrid=cs,C_spectral_donor=bs[i],C_phase_donor=bs[j],
                        d_spectral=dspec,d_phase=dphase,D=dphase-dspec,
                        r_spectral=r_spec,r_phase=r_phase))
            print(ds,'channel',c,'done',flush=True)
    out=pd.DataFrame(allout); out.to_csv(os.path.join(R,'AUDITED_SPECTRAL_TRANSPLANTATION_RESULTS.csv'),index=False)
    agg=out.groupby(['dataset','channel']).agg(n=('D','size'),d_spectral=('d_spectral','mean'),d_phase=('d_phase','mean'),D=('D','mean'),
        spectral_dominance=('D',lambda s:(s>0).mean()),r_spectral=('r_spectral','mean'),r_phase=('r_phase','mean'),
        C_hybrid=('C_hybrid','mean'),C_spec=('C_spectral_donor','mean'),C_phase=('C_phase_donor','mean')).reset_index()
    agg.to_csv(os.path.join(R,'AUDITED_SPECTRAL_TRANSPLANTATION_AGGREGATE.csv'),index=False)
    print(agg.round(4).to_string(index=False))
if __name__=='__main__': main()
