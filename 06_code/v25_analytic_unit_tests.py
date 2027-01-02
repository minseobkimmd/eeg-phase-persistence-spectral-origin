# -*- coding: utf-8 -*-
"""v25 analytic estimator unit tests on synthetic spectra and fixed participant magnitude."""
import os,sys
import numpy as np,pandas as pd
from scipy.fft import rfft,irfft
HERE=os.path.dirname(os.path.abspath(__file__)); ROOT=os.path.dirname(HERE)
CODE_DIR=os.path.join(ROOT,'code')
if os.path.isdir(CODE_DIR): sys.path.insert(0,CODE_DIR)
sys.path.insert(0,HERE)
_R_CAND=os.path.join(ROOT,'results')
R=_R_CAND if os.path.isdir(_R_CAND) else os.path.join(ROOT,'04_results')
from pacf_core_v7 import FS,CYCLES_COMMON,morlet_kernel,gaussian_C1
from v14_transplantation import c1_curve_from_signal,c1_scalar
F0=10.0; OMEGA=7.5; CYC=CYCLES_COMMON; ML=(CYC>=.5)&(CYC<=5.0)

def analytic_curve(x,h,T):
    X=rfft(x); nf=len(X); H=np.fft.fft(h,n=T)[:nf]; W=np.abs(X)**2*np.abs(H)**2
    G=np.zeros(T,dtype=complex); G[:nf]=W; ac=np.fft.ifft(G); rho=np.abs(ac/ac[0]); k=np.rint(CYC*FS/F0).astype(int); k=k[k<T]
    return gaussian_C1(rho[k])

def surrogate_mean(x,h,T,nsur=19,seed=1):
    rng=np.random.default_rng(seed); X=rfft(x); out=[]
    for b in range(nsur):
        psi=rng.uniform(0,2*np.pi,len(X)); psi[0]=0; psi[-1]=0
        y=irfft(X*np.exp(1j*psi),n=T); out.append(c1_scalar(c1_curve_from_signal(np.vstack([y,y]),h)[0]))
    return np.mean(out)

def gen_spectrum(T,psd_fn,rng):
    fr=np.fft.rfftfreq(T,1/FS); amp=np.sqrt(np.maximum(psd_fn(fr),1e-20)); psi=rng.uniform(0,2*np.pi,len(fr)); X=amp*np.exp(1j*psi); X[0]=amp[0]; X[-1]=amp[-1]
    x=irfft(X,n=T); return x/(np.std(x)+1e-12)

def main():
    h=morlet_kernel(FS,F0,omega0=OMEGA); rows=[]; rng=np.random.default_rng(20262500)
    tests=[]
    for T in [2000,8000]:
        t=np.arange(T)/FS
        tests.append(('single_sinusoid_10Hz',T,np.sin(2*np.pi*10*t)))
        tests.append(('white_noise',T,rng.standard_normal(T)))
        tests.append(('gaussian_narrowband',T,gen_spectrum(T,lambda f: np.exp(-0.5*((f-10)/1.5)**2),rng)))
        tests.append(('lorentzian',T,gen_spectrum(T,lambda f: 1/(1+((f-10)/2.0)**2),rng)))
        tests.append(('two_peaks_8_12',T,gen_spectrum(T,lambda f: np.exp(-0.5*((f-8)/1.0)**2)+np.exp(-0.5*((f-12)/1.0)**2),rng)))
    # optional real participant magnitude test T=2000 (requires local cache_tdbrain/)
    cache_td=os.path.join(R,'cache_tdbrain')
    if os.path.isdir(cache_td):
        x_real=None
        for f in sorted(os.listdir(cache_td)):
            if f.endswith('.npz'):
                z=np.load(os.path.join(cache_td,f),allow_pickle=True); d=z['data'].astype(float)
                if d.ndim==3 and d.shape[-1]==2000 and d.shape[0]>=2: x_real=d[0,0]; break
        if x_real is not None:
            tests.append(('real_participant_magnitude',2000,x_real))
    else:
        print('Skipping optional real_participant_magnitude test (local cache_tdbrain/ not bundled).',flush=True)
    for name,T,x in tests:
        k=np.rint(CYC*FS/F0).astype(int); k=k[k<T]; ml=(CYC[:len(k)]>=.5)&(CYC[:len(k)]<=5.0)
        A=analytic_curve(x,h,T); A_scalar=np.mean(A[ml]) if len(A)==len(CYC) else np.mean(A[ml])
        D=c1_scalar(c1_curve_from_signal(np.vstack([x,x]),h)[0])
        S=surrogate_mean(x,h,T,nsur=19,seed=20262501+T)
        rows.append(dict(test=name,T=T,analytic=A_scalar,direct=D,surrogate_mean=S,analytic_minus_surrogate=A_scalar-S))
        print(name,T,'A',round(A_scalar,4),'D',round(D,4),'S',round(S,4),flush=True)
    out=pd.DataFrame(rows); out.to_csv(os.path.join(R,'ANALYTIC_UNIT_TESTS.csv'),index=False)
if __name__=='__main__': main()
