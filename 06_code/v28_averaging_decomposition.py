# -*- coding: utf-8 -*-
"""v28 intermediate A_N = F1(|mean epochwise rho|) and decomposition M->N->E."""
import os,sys
import numpy as np,pandas as pd
from scipy.fft import rfft
HERE=os.path.dirname(os.path.abspath(__file__)); ROOT=os.path.dirname(HERE); RDIR=os.environ.get("EEG_RESULTS_DIR", os.path.join(ROOT, "results") if os.path.isdir(os.path.join(ROOT, "results")) else (os.path.join(os.path.dirname(ROOT), "results") if os.path.isdir(os.path.join(os.path.dirname(ROOT), "results")) else os.path.join(ROOT, "04_results")))
sys.path.insert(0,HERE); _CODE_DIR = os.path.join(ROOT, "code") if os.path.isdir(os.path.join(ROOT, "code")) else os.path.join(os.path.dirname(ROOT), "code"); sys.path.insert(0, _CODE_DIR)
from pacf_core_v7 import FS,CYCLES_COMMON,morlet_kernel,gaussian_C1
T=2000; F0=10.0; OMEGA=7.5; CYC=CYCLES_COMMON; ML=(CYC>=0.5)&(CYC<=5.0); NVALS=[1,2,4,8,12]

def rho_epoch(x,H):
    X=rfft(x,axis=-1); nf=X.shape[-1]; W=np.abs(X)**2*np.abs(H)[None,:nf]**2
    G=np.zeros((2,T),dtype=complex); G[:,:nf]=W; ac=np.fft.ifft(G,axis=-1)
    rho=ac/ac[:,0:1]; kk=np.rint(CYC*FS/F0).astype(int); kk=kk[kk<T]
    return rho[:,kk]

def main():
    h=morlet_kernel(FS,F0,omega0=OMEGA); H=np.fft.fft(h,n=T); kk=np.rint(CYC*FS/F0).astype(int); kk=kk[kk<T]
    rows=[]
    for ds in ['tdbrain','dortmund']:
        for f in sorted(os.listdir(os.path.join(RDIR,f'cache_{ds}'))):
            if not f.endswith('.npz'): continue
            z=np.load(os.path.join(RDIR,f'cache_{ds}',f),allow_pickle=True); d=z['data'].astype(float)
            if d.ndim!=3 or d.shape[-1]!=T or d.shape[0]<12: continue
            sub=str(z['subject']); A=d[:12]; R=np.zeros((12,2,len(kk)),dtype=complex)
            for e in range(12): R[e]=rho_epoch(A[e],H)
            for n in NVALS:
                rbar=R[:n].mean(axis=0); AN=np.abs(gaussian_C1(np.abs(rbar)))
                for c in [0,1]:
                    rows.append(dict(dataset=ds,subject=sub,channel=('O1','O2')[c],n_epochs=n,A_N=float(np.mean(AN[c,ML]))))
        print('done',ds,flush=True)
    out=pd.DataFrame(rows); base=pd.read_csv(os.path.join(RDIR,'ANALYTIC_DURATION_RAW.csv'))
    m=base.merge(out,on=['dataset','subject','channel','n_epochs'],how='left'); m.to_csv(os.path.join(RDIR,'AVERAGING_INTERMEDIATE_RAW.csv'),index=False)
    # external point models for M,N,E and phase increments
    rows=[]
    for tr_ds,te_ds in [('tdbrain','dortmund'),('dortmund','tdbrain')]:
        for n in NVALS:
            # pivot
            def pv(ds):
                g=m[(m.dataset==ds)&(m.n_epochs==n)]
                hs={}
                for ch in ['O1','O2']:
                    hh=g[g.channel==ch].set_index('subject')[['P_n','Y_n','A_psdpool','A_N','A_complex']].rename(columns={'P_n':'P_'+ch,'Y_n':'Y_'+ch,'A_psdpool':'M_'+ch,'A_N':'N_'+ch,'A_complex':'E_'+ch})
                    hs[ch]=hh
                return hs['O1'].join(hs['O2'],how='inner').reset_index()
            tr=pv(tr_ds); te=pv(te_ds); Yte=te[['Y_O1','Y_O2']].to_numpy()
            losses={};
            for model in ['M','N','E','MP','NP','EP']:
                pr=np.zeros((len(te),2)); 
                for j,c in enumerate(['O1','O2']):
                    ytr=tr['Y_'+c].to_numpy(); Xtr=[np.ones(len(tr))]+[tr[v+'_'+c].to_numpy() for v in model]; A=np.column_stack(Xtr)
                    coef=np.linalg.lstsq(A,ytr,rcond=None)[0]
                    Xte=[np.ones(len(te))]+[te[v+'_'+c].to_numpy() for v in model]; pr[:,j]=np.column_stack(Xte)@coef
                losses[model]=np.mean((Yte-pr)**2,axis=1)
            row=dict(train=tr_ds,test=te_ds,n_epochs=n,duration_s=4*n,n_train=len(tr),n_test=len(te))
            for v in ['M','N','E']:
                row['R_'+v]=losses[v].mean(); row['gain_phase_on_'+v]=1-losses[v+'P'].mean()/losses[v].mean() if v+'P' in losses else np.nan
            row['G_M_to_N']=1-losses['N'].mean()/losses['M'].mean(); row['G_N_to_E']=1-losses['E'].mean()/losses['N'].mean(); row['G_M_to_E']=1-losses['E'].mean()/losses['M'].mean()
            rows.append(row)
    d=pd.DataFrame(rows); d.to_csv(os.path.join(RDIR,'AVERAGING_DECOMP_RESULTS.csv'),index=False)
    print(d.groupby('n_epochs')[['gain_phase_on_M','gain_phase_on_N','gain_phase_on_E','G_M_to_N','G_N_to_E','G_M_to_E']].mean().round(4).to_string())
    print(d[['gain_phase_on_M','gain_phase_on_N','gain_phase_on_E','G_M_to_N','G_N_to_E','G_M_to_E']].mean().round(4).to_string())
if __name__=='__main__': main()
