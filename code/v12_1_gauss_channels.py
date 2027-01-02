# -*- coding: utf-8 -*-
"""v12.1 P0: 50-cohort Gaussian control with per-channel O1/O2 measurements, estimated PSD features, and S88/S4 shared realizations."""
from __future__ import annotations
import os, sys, time, argparse
import numpy as np, pandas as pd
from scipy.signal import welch
from scipy.fft import rfft, irfft
HERE=os.path.dirname(os.path.abspath(__file__)); ROOT=os.path.dirname(HERE); R=os.path.join(ROOT,"results")
sys.path.insert(0,HERE)
from pacf_core_v7 import FS,CYCLES_COMMON,morlet_kernel,filter_valid_batch,unit_phasors,autocorr_sum,spectral_centroid,gaussian_C1,lifetime_from_curve
SEED=20261520; T=44000

def generate_gauss(psd,freqs,rng):
    fr=np.fft.rfftfreq(T,1.0/FS); p=np.maximum(np.interp(fr,freqs,psd),0.0)
    x=rng.standard_normal(T); X=rfft(x)*np.sqrt(p); xg=irfft(X,n=T); return xg/(np.std(xg)+1e-12)

def analytic_per_channel(psd,freqs,h,fref,cyc):
    m=(cyc>=.5)&(cyc<=5.0); n=2*(len(freqs)-1); H=np.fft.fft(h,n=n)[:len(freqs)]; pl=[]; sl=[]
    for c in range(psd.shape[0]):
        G=psd[c]*np.abs(H)**2; Gf=np.zeros(n,dtype=complex); Gf[:len(G)]=G; ac=np.fft.ifft(Gf); ac=ac/ac[0]
        k=np.rint(cyc*FS/fref[c]).astype(int); C=gaussian_C1(np.abs(ac[k]))
        pl.append(lifetime_from_curve(C,cyc,"myrov")[0]); sl.append(np.mean(C[m]))
    return np.array(pl),np.array(sl)

def stats_per_channel(x,h,fref,cyc):
    out={}
    W=filter_valid_batch(x[None,:,:],h); u,_=unit_phasors(W); S,N=autocorr_sum(u); Lv=W.shape[-1]
    pl=np.full(2,np.nan); sl=np.full(2,np.nan); m=(cyc>=.5)&(cyc<=5.0)
    for c in range(2):
        k=np.rint(cyc*FS/fref[c]).astype(int)
        if k.max()<Lv:
            C=np.abs(S[c,k]/N[k]); pl[c]=lifetime_from_curve(C,cyc,"myrov")[0]; sl[c]=np.mean(C[m])
    out["cont_pl"]=pl; out["cont_c1"]=sl
    nseg=22; L=2000; segs=x[:,:nseg*L].reshape(2,nseg,L).transpose(1,0,2)
    W4=filter_valid_batch(segs,h); u4,_=unit_phasors(W4); S4,N4=autocorr_sum(u4); Lv4=W4.shape[-1]
    pl4=np.full(2,np.nan); sl4=np.full(2,np.nan)
    for c in range(2):
        k=np.rint(cyc*FS/fref[c]).astype(int)
        if k.max()<Lv4:
            C=np.abs(S4[c,k]/N4[k]); pl4[c]=lifetime_from_curve(C,cyc,"myrov")[0]; sl4[c]=np.mean(C[m])
    out["seg4_pl"]=pl4; out["seg4_c1"]=sl4
    return out

def main():
    ap=argparse.ArgumentParser(); ap.add_argument("--reps",type=int,default=50); ap.add_argument("--maxsubjects",type=int,default=0); args=ap.parse_args()
    obs=np.load(os.path.join(R,"v8_cont_obs_all.npz"),allow_pickle=True); ok=obs["ok"].astype(bool); freqs=obs["freqs"].astype(float)
    idx=np.where(ok)[0]
    if args.maxsubjects: idx=idx[:args.maxsubjects]
    cyc=CYCLES_COMMON; mask=(freqs>=3.0)&(freqs<=40.0)
    for rep in range(args.reps):
        rng=np.random.default_rng(SEED+rep); recs=[]; t0=time.time()
        for j in idx:
            p_true=obs["psdA"][j].astype(float)
            xA=np.vstack([generate_gauss(p_true[c],freqs,rng) for c in range(2)])
            xB=np.vstack([generate_gauss(p_true[c],freqs,rng) for c in range(2)])
            fr,pA_est=welch(xA,fs=FS,window="hann",nperseg=2000,noverlap=0,detrend="constant",scaling="density")
            if pA_est.ndim==1: pA_est=pA_est[None,:]
            pA_est=np.maximum(pA_est,1e-30)
            pm=pA_est.mean(0); msk=(fr>=7.5)&(fr<=13.0); f0=float(fr[msk][int(np.argmax(pm[msk]))]) if pm[msk].max()>0 else 10.0
            h=morlet_kernel(FS,f0,omega0=7.5); fref=np.array([spectral_centroid(pA_est[c],fr,h) for c in range(2)])
            Gpl,Gc1=analytic_per_channel(pA_est,fr,h,fref,cyc)
            sA=stats_per_channel(xA,h,fref,cyc); sB=stats_per_channel(xB,h,fref,cyc)
            # PSD features on 3-40 Hz (149 bins per channel)
            fmask=(fr>=3.0)&(fr<=40.0); X=np.log10(np.maximum(pA_est[:,fmask],1e-12))
            recs.append(dict(subject=str(obs["subjects"][j]),f0=f0,
                TA_pl=sA["cont_pl"],TB_pl=sB["cont_pl"],TA_c1=sA["cont_c1"],TB_c1=sB["cont_c1"],
                TA4_pl=sA["seg4_pl"],TB4_pl=sB["seg4_pl"],TA4_c1=sA["seg4_c1"],TB4_c1=sB["seg4_c1"],
                Gest_pl=Gpl,Gest_c1=Gc1,X=X))
            if (j+1)%100==0: print(f"ch rep{rep} {j+1}/{len(idx)} elapsed {time.time()-t0:.1f}s",flush=True)
        subs=[r["subject"] for r in recs]; n=len(recs)
        def arr(key): return np.array([r[key] for r in recs],dtype=np.float32)
        np.savez_compressed(os.path.join(R,f"v12_1_gauss_ch_rep{rep}.npz"),subjects=np.array(subs),
            TA_pl=arr("TA_pl"),TB_pl=arr("TB_pl"),TA_c1=arr("TA_c1"),TB_c1=arr("TB_c1"),
            TA4_pl=arr("TA4_pl"),TB4_pl=arr("TB4_pl"),TA4_c1=arr("TA4_c1"),TB4_c1=arr("TB4_c1"),
            Gest_pl=arr("Gest_pl"),Gest_c1=arr("Gest_c1"),X=np.array([r["X"] for r in recs],dtype=np.float32),
            f0=np.array([r["f0"] for r in recs],dtype=np.float32))
        print("wrote rep",rep,"n",n,"seconds",round(time.time()-t0,1),flush=True)

if __name__=="__main__": main()
