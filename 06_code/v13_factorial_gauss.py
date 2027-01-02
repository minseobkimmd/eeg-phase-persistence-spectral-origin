# -*- coding: utf-8 -*-
"""v13 factorial Gaussian controls: G16-I, G4-C, G16-C (50 cohorts)."""
from __future__ import annotations
import os, sys, time, argparse
import numpy as np
from concurrent.futures import ProcessPoolExecutor
from scipy.signal import welch
from scipy.fft import rfft, irfft
HERE=os.path.dirname(os.path.abspath(__file__)); ROOT=os.path.dirname(HERE); R=os.environ.get("EEG_RESULTS_DIR", os.path.join(ROOT, "results") if os.path.isdir(os.path.join(ROOT, "results")) else (os.path.join(os.path.dirname(ROOT), "results") if os.path.isdir(os.path.join(os.path.dirname(ROOT), "results")) else os.path.join(ROOT, "04_results")))
sys.path.insert(0,HERE); _CODE_DIR = os.path.join(ROOT, "code") if os.path.isdir(os.path.join(ROOT, "code")) else os.path.join(os.path.dirname(ROOT), "code"); sys.path.insert(0, _CODE_DIR)
from pacf_core_v7 import FS,CYCLES_COMMON,morlet_kernel,spectral_centroid
from v12_1_gauss_channels import stats_per_channel, analytic_per_channel
SEED=20261600; T=44000

CROSS=None; FREQ=None; SUBJ=None; OKIDX=None; META=None

def load_cache():
    global CROSS,FREQ,SUBJ,OKIDX
    z=np.load(os.path.join(R,'v13_cont_cross_psd.npz'),allow_pickle=True)
    CROSS=z; SUBJ=[str(s) for s in z['subjects']]; FREQ={'4':z['freq_4'],'16':z['freq_16']}

def spec_at(freq_grid, fr, cond):
    fg=FREQ[cond]
    def rows(arr): return np.array([np.interp(fr, fg, row) for row in arr])
    p11=rows(CROSS[f'p11_{cond}']); p22=rows(CROSS[f'p22_{cond}'])
    re=rows(CROSS[f'p12r_{cond}']); im=rows(CROSS[f'p12i_{cond}'])
    return np.maximum(p11,1e-30),np.maximum(p22,1e-30),re,im

def gen_pair(p11,p22,re,im,mode,rng):
    n=len(p11); z1=(rng.standard_normal(n)+1j*rng.standard_normal(n))/np.sqrt(2)
    if mode=='I':
        x1=np.sqrt(p11)*z1
        z2n=(rng.standard_normal(n)+1j*rng.standard_normal(n))/np.sqrt(2)
        x2=np.sqrt(p22)*z2n
    else:
        z2=(rng.standard_normal(n)+1j*rng.standard_normal(n))/np.sqrt(2)
        L11=np.sqrt(p11)
        # ensure determinant non-negative
        det=p11*p22-(re*re+im*im)
        bad=det<=0
        if np.any(bad):
            scale=np.sqrt(np.maximum(p11[bad]*p22[bad],1e-30)/np.maximum(re[bad]**2+im[bad]**2,1e-30))
            re[bad]*=scale; im[bad]*=scale
        L21=(re+1j*im)/L11
        L22=np.sqrt(np.maximum(p22-np.abs(L21)**2,0.0))
        x1=L11*z1
        x2=L21*z1+L22*z2
    a=irfft(x1,n=T); b=irfft(x2,n=T)
    # common scale preserves relative channel power (do not normalize channels separately)
    sc=np.sqrt(0.5*(np.var(a)+np.var(b)))+1e-12
    a=a/sc; b=b/sc
    return np.vstack([a,b])

def one_rep(args):
    global CROSS,FREQ,SUBJ
    if CROSS is None: load_cache()
    cond_name,cond_grid,spatial,rep=args
    rng=np.random.default_rng(SEED+rep*7919+(0 if cond_grid=='4' else 1)*100003+(0 if spatial=='I' else 2)*1000003)
    fr=np.fft.rfftfreq(T,1.0/FS)
    p11_all,p22_all,re_all,im_all=spec_at(None,fr,cond_grid)
    assert p11_all.shape == (len(SUBJ), len(fr)), (p11_all.shape,len(SUBJ),len(fr))
    assert p22_all.shape == (len(SUBJ), len(fr))
    assert re_all.shape == (len(SUBJ), len(fr)) and im_all.shape == (len(SUBJ), len(fr))
    cyc=CYCLES_COMMON; recs=[]
    for j,sname in enumerate(SUBJ):
        p11=p11_all[j,:].copy(); p22=p22_all[j,:].copy(); re=re_all[j,:].copy(); im=im_all[j,:].copy()
        assert len(p11)==T//2+1 and len(p22)==T//2+1 and len(re)==T//2+1 and len(im)==T//2+1
        xA=gen_pair(p11,p22,re,im,spatial,rng)
        xB=gen_pair(p11,p22,re,im,spatial,rng)
        frp,pA=welch(xA,fs=FS,window='hann',nperseg=2000,noverlap=0,detrend='constant',scaling='density')
        if pA.ndim==1: pA=pA[None,:]
        pA=np.maximum(pA,1e-30)
        pm=pA.mean(0); msk=(frp>=7.5)&(frp<=13.0)
        f0=float(frp[msk][int(np.argmax(pm[msk]))]) if pm[msk].max()>0 else 10.0
        h=morlet_kernel(FS,f0,omega0=7.5)
        fref=np.array([spectral_centroid(pA[c],frp,h) for c in range(2)])
        Gpl,Gc1=analytic_per_channel(pA,frp,h,fref,cyc)
        sA=stats_per_channel(xA,h,fref,cyc); sB=stats_per_channel(xB,h,fref,cyc)
        fmask=(frp>=3.0)&(frp<=40.0); X=np.log10(np.maximum(pA[:,fmask],1e-12))
        recs.append(dict(subject=sname,f0=f0,TA_pl=sA['cont_pl'],TB_pl=sB['cont_pl'],TA_c1=sA['cont_c1'],TB_c1=sB['cont_c1'],
            TA4_pl=sA['seg4_pl'],TB4_pl=sB['seg4_pl'],TA4_c1=sA['seg4_c1'],TB4_c1=sB['seg4_c1'],
            Gest_pl=Gpl,Gest_c1=Gc1,X=X))
        if (j+1)%150==0: print(cond_name,rep,j+1,flush=True)
    def arr(k): return np.array([r[k] for r in recs],dtype=np.float32)
    out=os.path.join(R,f'v13_{cond_name}_rep{rep}.npz')
    np.savez_compressed(out,subjects=np.array([r['subject'] for r in recs]),TA_pl=arr('TA_pl'),TB_pl=arr('TB_pl'),
        TA_c1=arr('TA_c1'),TB_c1=arr('TB_c1'),TA4_pl=arr('TA4_pl'),TB4_pl=arr('TB4_pl'),
        TA4_c1=arr('TA4_c1'),TB4_c1=arr('TB4_c1'),Gest_pl=arr('Gest_pl'),Gest_c1=arr('Gest_c1'),X=arr('X'),f0=arr('f0'))
    return out

def main():
    ap=argparse.ArgumentParser(); ap.add_argument('--cond',default='G16-C'); ap.add_argument('--reps',type=int,default=50); ap.add_argument('--workers',type=int,default=8); args=ap.parse_args()
    load_cache()
    g,spatial=args.cond.split('-')
    grid=g[1:]
    tasks=[(args.cond,grid,spatial,r) for r in range(args.reps)]
    with ProcessPoolExecutor(max_workers=args.workers) as ex:
        for out in ex.map(one_rep,tasks,chunksize=1):
            print('saved',out,flush=True)

if __name__=='__main__': main()
