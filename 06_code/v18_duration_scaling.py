# -*- coding: utf-8 -*-
"""v18 recording-duration scaling with pooled complex pACF (first/last n cleaned 4-s epochs)."""
import os,sys,argparse,time
import numpy as np,pandas as pd
from scipy.fft import rfft,irfft,fft,ifft
from scipy.fft import next_fast_len
HERE=os.path.dirname(os.path.abspath(__file__)); ROOT=os.path.dirname(HERE); R=os.environ.get("EEG_RESULTS_DIR", os.path.join(ROOT, "results") if os.path.isdir(os.path.join(ROOT, "results")) else (os.path.join(os.path.dirname(ROOT), "results") if os.path.isdir(os.path.join(os.path.dirname(ROOT), "results")) else os.path.join(ROOT, "04_results")))
sys.path.insert(0,HERE); _CODE_DIR = os.path.join(ROOT, "code") if os.path.isdir(os.path.join(ROOT, "code")) else os.path.join(os.path.dirname(ROOT), "code"); sys.path.insert(0, _CODE_DIR)
from pacf_core_v7 import FS,CYCLES_COMMON,morlet_kernel,filter_valid_batch,unit_phasors
F0=10.0; OMEGA=7.5; T=2000; CYC=CYCLES_COMMON; MLAG=(CYC>=0.5)&(CYC<=5.0)
KAPPA=19

def curve_from_S(S,N,k):
    return np.abs(S[:,k]/N[None,k])

def real_pooled(d,h,k):
    W=filter_valid_batch(d,h); u,_=unit_phasors(W)
    nfft=next_fast_len(2*u.shape[-1]); F=fft(u,n=nfft,axis=-1); ac=ifft(F*np.conj(F),axis=-1)[:,:,:u.shape[-1]]
    S=ac.sum(axis=0); N=float(d.shape[0])*(u.shape[-1]-np.arange(u.shape[-1]))
    return np.abs(S[:,k]/N[k][None,:])

def main():
    ap=argparse.ArgumentParser(); ap.add_argument('--maxsubjects',type=int,default=0); args=ap.parse_args()
    h=morlet_kernel(FS,F0,omega0=OMEGA); Lv=T-len(h)+1; k=np.rint(CYC*FS/F0).astype(int); k=k[k<Lv]; ML=(CYC[:len(k)]>=0.5)&(CYC[:len(k)]<=5.0)
    rows=[]
    for ds in ['tdbrain','dortmund']:
        files=sorted([f for f in os.listdir(os.path.join(R,f'cache_{ds}')) if f.endswith('.npz')])
        rng=np.random.default_rng(20261730+(0 if ds=='tdbrain' else 1000))
        cnt=0; t0=time.time()
        for f in files:
            z=np.load(os.path.join(R,f'cache_{ds}',f),allow_pickle=True); d=z['data'].astype(float)
            if d.ndim!=3 or d.shape[-1]!=T or d.shape[0]<12: continue
            sub=str(z['subject']); cnt+=1
            A=d[:12]; B=d[-12:]
            # real pooled curves
            P={n:real_pooled(A[:n],h,k) for n in [1,2,4,8,12]}
            Y={n:real_pooled(B[-n:],h,k) for n in [1,2,4,8,12]}
            # surrogate A epochs: K x 12 x 2 x T
            XA=rfft(A,axis=-1)  # (12,2,nfreq)
            nf=XA.shape[-1]; rot=np.exp(1j*rng.uniform(0,2*np.pi,(KAPPA,12,nf))); rot[:,:,0]=1; rot[:,:,-1]=1
            Yr=irfft(XA[None,:,:,:]*rot[:,:,None,:],n=T,axis=-1)  # (K,12,2,T)
            W=filter_valid_batch(Yr.reshape(KAPPA*12,2,T),h); u,_=unit_phasors(W)
            nfft=next_fast_len(2*u.shape[-1]); F=fft(u,n=nfft,axis=-1); ac=ifft(F*np.conj(F),axis=-1)[:,:,:u.shape[-1]]
            ac=ac.reshape(KAPPA,12,2,-1).cumsum(axis=1)
            nvals=[1,2,4,8,12]
            for n in nvals:
                Ssur=ac[:,n-1]/(float(n)*(u.shape[-1]-np.arange(u.shape[-1])))[None,None,:]
                csur=np.abs(Ssur[:,:,k])[:,:,ML].mean(axis=2)  # K x 2 scalar
                Smean=csur.mean(axis=0); V=csur.var(axis=0,ddof=1)
                for c in [0,1]:
                    rows.append(dict(dataset=ds,subject=sub,channel=('O1','O2')[c],n_epochs=n,duration_s=4*n,
                        P_n=float(P[n][c,ML].mean()),Y_n=float(Y[n][c,ML].mean()),
                        Y_fixed=float(Y[1][c,ML].mean()),S_n=float(Smean[c]),V_n=float(V[c]),K=KAPPA))
            if args.maxsubjects and cnt>=args.maxsubjects: break
            if cnt%25==0: print(ds,cnt,round(time.time()-t0,1),flush=True)
        print('done',ds,cnt,round(time.time()-t0,1),flush=True)
    out=pd.DataFrame(rows); out.to_csv(os.path.join(R,'DURATION_SCALING_RAW.csv'),index=False)
    # aggregate and corrected moments for Analysis A fixed target and Analysis B matched target
    res=[]
    for analysis,Ycol in [('A_fixed_target','Y_fixed'),('B_matched','Y_n')]:
        for (ds,ch,n),g in out.groupby(['dataset','channel','n_epochs']):
            P=g.P_n.to_numpy(); Y=g[Ycol].to_numpy(); S=g.S_n.to_numpy(); V=g.V_n.to_numpy(); K=g.K.iloc[0]
            B=np.mean((P-S)**2 - V/K); C=np.mean((Y-S)*(P-S) - V/K); Vm=np.mean(V); L=np.mean((Y-S)**2 - V/K)
            lam=C/B if B>0 else np.nan; G=C*C/(B*L) if B*L>0 else np.nan
            direct=np.mean((Y-P)**2); m_l0=np.mean((Y-S)**2 - V/K)
            res.append(dict(analysis=analysis,dataset=ds,channel=ch,n_epochs=n,duration_s=4*n,n_participants=len(g),
                K=K,B=B,C=C,V=Vm,lambda_inf=lam,G_inf=G,L_inf=L,direct_phase_mse=direct,
                surrogate0_mse=m_l0,delta_orig_mse=direct-m_l0,delta_orig_gain=(direct-m_l0)/direct if direct>0 else np.nan))
    df=pd.DataFrame(res); df.to_csv(os.path.join(R,'DURATION_SCALING_RESULTS.csv'),index=False)
    print(df.round(4).to_string(index=False))
if __name__=='__main__': main()
