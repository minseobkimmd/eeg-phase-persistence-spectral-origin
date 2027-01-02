# -*- coding: utf-8 -*-
"""v23 analytic spectral estimator across recording durations; complex-moment pooling and pooled-PSD sensitivity."""
import os,sys,argparse,time
import numpy as np,pandas as pd
from scipy.fft import rfft
HERE=os.path.dirname(os.path.abspath(__file__)); ROOT=os.path.dirname(HERE); R=os.environ.get("EEG_RESULTS_DIR", os.path.join(ROOT, "results") if os.path.isdir(os.path.join(ROOT, "results")) else (os.path.join(os.path.dirname(ROOT), "results") if os.path.isdir(os.path.join(os.path.dirname(ROOT), "results")) else os.path.join(ROOT, "04_results")))
sys.path.insert(0,HERE); _CODE_DIR = os.path.join(ROOT, "code") if os.path.isdir(os.path.join(ROOT, "code")) else os.path.join(os.path.dirname(ROOT), "code"); sys.path.insert(0, _CODE_DIR)
from pacf_core_v7 import FS,CYCLES_COMMON,morlet_kernel,gaussian_C1,filter_valid_batch
T=2000; F0=10.0; OMEGA=7.5; CYC=CYCLES_COMMON; ML=(CYC>=0.5)&(CYC<=5.0)
NVALS=[1,2,4,8,12]

def analytic_epoch(x,h,H):
    # x (2,T); returns complex moment curve M(2, k) and |rho| (2,k)
    X=rfft(x,axis=-1); nf=X.shape[-1]; W=np.abs(X)**2*np.abs(H)[None,:nf]**2
    G=np.zeros((2,T),dtype=complex); G[:,:nf]=W
    ac=np.fft.ifft(G,axis=-1); rho=ac/ac[:,0:1]; ab=np.abs(rho)
    F=gaussian_C1(ab)
    phase=np.where(ab>1e-15,rho/np.maximum(ab,1e-15),0.0)
    M=phase*F
    kk=np.rint(CYC*FS/F0).astype(int); kk=kk[kk<T]
    return M[:,kk],ab[:,kk]

def main():
    ap=argparse.ArgumentParser(); ap.add_argument('--maxsubjects',type=int,default=0); args=ap.parse_args()
    h=morlet_kernel(FS,F0,omega0=OMEGA); H=np.fft.fft(h,n=T); k=np.rint(CYC*FS/F0).astype(int); k=k[k<T]; MLk=(CYC[:len(k)]>=0.5)&(CYC[:len(k)]<=5.0)
    Lv=T-len(h)+1; Nvalid=np.maximum(Lv-k,1)
    rows=[]; t0=time.time(); cnt=0
    for ds in ['tdbrain','dortmund']:
        for f in sorted(os.listdir(os.path.join(R,f'cache_{ds}'))):
            if not f.endswith('.npz'): continue
            z=np.load(os.path.join(R,f'cache_{ds}',f),allow_pickle=True); d=z['data'].astype(float)
            if d.ndim!=3 or d.shape[-1]!=T or d.shape[0]<12: continue
            sub=str(z['subject']); cnt+=1
            A=d[:12]
            M=np.zeros((12,2,len(k)),dtype=complex); RHO=np.zeros((12,2,len(k)))
            for e in range(12):
                M[e],rho=analytic_epoch(A[e],h,H); RHO[e]=rho
            for n in NVALS:
                # primary: weighted complex-moment pooling then abs
                csum=M[:n].sum(axis=0); # equal Nvalid weights since same length
                curve=np.abs(csum/n)
                # sensitivity: pooled PSD (average periodograms) then formula
                Xall=rfft(A[:n],axis=-1); nf=Xall.shape[-1]
                G=np.zeros((2,T),dtype=complex); G[:,:nf]=(np.abs(Xall)**2*np.abs(H)[None,:nf]**2).mean(axis=0)
                ac=np.fft.ifft(G,axis=-1); rho2=np.abs(ac/ac[:,0:1])[:,k]; curve2=gaussian_C1(rho2)
                for c in [0,1]:
                    rows.append(dict(dataset=ds,subject=sub,channel=('O1','O2')[c],n_epochs=n,
                        A_complex=float(np.mean(curve[c,MLk])),A_psdpool=float(np.mean(curve2[c,MLk]))))
            if cnt%100==0: print(ds,cnt,round(time.time()-t0,1),flush=True)
        print('done',ds,cnt,round(time.time()-t0,1),flush=True)
    out=pd.DataFrame(rows); out.to_csv(os.path.join(R,'ANALYTIC_DURATION_RAW.csv'),index=False)
    # merge with v19 raw and save enriched raw
    base=pd.read_csv(os.path.join(R,'V19_DURATION_FILTERED_RAW.csv'))
    m=base.merge(out,on=['dataset','subject','channel','n_epochs'],how='left')
    m.to_csv(os.path.join(R,'ANALYTIC_DURATION_RAW.csv'),index=False)
    print(m.groupby(['dataset','channel','n_epochs'])[['A_complex','A_psdpool','P_n','S_n']].mean().round(3).to_string())
if __name__=='__main__': main()
