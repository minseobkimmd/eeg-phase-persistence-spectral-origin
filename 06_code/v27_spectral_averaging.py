# -*- coding: utf-8 -*-
"""v27 spectral averaging order: mean-PSD vs epoch-wise analytic, phase increment, delta G."""
import os,sys,argparse,time
import numpy as np,pandas as pd
HERE=os.path.dirname(os.path.abspath(__file__)); ROOT=os.path.dirname(HERE); R=os.environ.get("EEG_RESULTS_DIR", os.path.join(ROOT, "results") if os.path.isdir(os.path.join(ROOT, "results")) else (os.path.join(os.path.dirname(ROOT), "results") if os.path.isdir(os.path.join(os.path.dirname(ROOT), "results")) else os.path.join(ROOT, "04_results")))

def pivot(df,ds,n,Ycol='Y_n'):
    g=df[(df.dataset==ds)&(df.n_epochs==n)]
    out={}
    for ch in ['O1','O2']:
        h=g[g.channel==ch].set_index('subject')[['P_n',Ycol,'S_n','A_complex','A_psdpool']].rename(columns={'P_n':'P_'+ch,Ycol:'Y_'+ch,'S_n':'S_'+ch,'A_complex':'A_'+ch,'A_psdpool':'Am_'+ch})
        out[ch]=h
    return out['O1'].join(out['O2'],how='inner').reset_index()

def design(df,c,m,n):
    Am=df['Am_'+c].to_numpy(); Ae=df['A_'+c].to_numpy(); P=df['P_'+c].to_numpy()
    one=np.ones(len(df))
    if m=='P': return np.column_stack([one,P])
    if m=='M': return np.column_stack([one,Am])
    if m=='E': return np.column_stack([one,Ae])
    if m=='MP': return np.column_stack([one,Am,P])
    if m=='EP': return np.column_stack([one,Ae,P])
    if m=='ME': return np.column_stack([one,Am,Ae])
    if m=='MEP': return np.column_stack([one,Am,Ae,P])
    raise ValueError(m)

def eval_tr(tr,te,n):
    models=['P','M','E','MP','EP','ME','MEP']
    if n==1: models=['P','M','E','MP','EP']  # M == E at 4 s; avoid collinearity in ME/MEP
    pr={m:np.zeros((len(te),2)) for m in models}; base=np.zeros((len(te),2))
    for j,c in enumerate(['O1','O2']):
        ytr=tr['Y_'+c].to_numpy(); base[:,j]=ytr.mean(); 
        for m in models:
            Xtr=design(tr,c,m,n); coef=np.linalg.lstsq(Xtr,ytr,rcond=None)[0]; pr[m][:,j]=design(te,c,m,n)@coef
    Y=te[['Y_O1','Y_O2']].to_numpy()
    l={m:np.mean((Y-pr[m])**2,axis=1) for m in models}
    return l

def gains(l,n):
    Rm=l['M'].mean(); Re=l['E'].mean(); Rp=l['P'].mean(); Rmp=l['MP'].mean(); Rep=l['EP'].mean()
    if n==1:
        # A_M=A_E at 4s; use M for both
        gm=1-Rmp/Rm; ge=1-Rep/Re
    else:
        gm=1-Rmp/Rm; ge=1-Rep/Re
    dg=gm-ge
    dg_common=((Rm-Rmp)-(Re-Rep))/Rp
    gme=1-Re/Rm
    return dict(R_P=Rp,R_M=Rm,R_E=Re,R_MP=Rmp,R_EP=Rep,G_M=gm,G_E=ge,Delta_G=dg,Delta_G_common=dg_common,G_M_to_E=gme)

def main():
    ap=argparse.ArgumentParser(); ap.add_argument('--B',type=int,default=5000); args=ap.parse_args()
    raw=pd.read_csv(os.path.join(R,'ANALYTIC_DURATION_RAW.csv')); raw=raw[raw.valid_24].copy()
    conds=[]; rows=[]
    for tr_ds,te_ds in [('tdbrain','dortmund'),('dortmund','tdbrain')]:
        for n in [1,2,4,8,12]:
            tr=pivot(raw,tr_ds,n); te=pivot(raw,te_ds,n); l=eval_tr(tr,te,n); g=gains(l,n)
            conds.append(dict(train=tr_ds,test=te_ds,n=n,tr=tr,te=te))
            rows.append(dict(analysis='external_matched',train=tr_ds,test=te_ds,n_epochs=n,duration_s=4*n,n_train=len(tr),n_test=len(te),**g))
    df=pd.DataFrame(rows); df.to_csv(os.path.join(R,'SPECTRAL_AVERAGING_RESULTS.csv'),index=False)
    print('POINT by duration (avg directions):')
    print(df.groupby('n_epochs')[['G_M','G_E','Delta_G','Delta_G_common','G_M_to_E']].mean().round(4).to_string())
    print('POINT pooled all: G_M %.4f G_E %.4f Delta %.4f common %.4f MtoE %.4f'%(100*df.G_M.mean(),100*df.G_E.mean(),100*df.Delta_G.mean(),100*df.Delta_G_common.mean(),100*df.G_M_to_E.mean()))
    # bootstrap both cohorts jointly, same indices across durations
    rng=np.random.default_rng(20262700); BA=[];BE=[];BD=[];BDC=[];BME=[];B16=[];BD16=[]
    t0=time.time()
    for b in range(args.B):
        it=rng.integers(0,570,570); idd=rng.integers(0,606,606); im={'tdbrain':it,'dortmund':idd}
        GM=[];GE=[];DG=[];DGC=[];GME=[];GM16=[];GE16=[];DG16=[];DGC16=[];GME16=[]
        for c in conds:
            trb=c['tr'].iloc[im[c['train']]]; teb=c['te'].iloc[im[c['test']]]; l=eval_tr(trb,teb,c['n']); g=gains(l,c['n'])
            GM.append(g['G_M']);GE.append(g['G_E']);DG.append(g['Delta_G']);DGC.append(g['Delta_G_common']);GME.append(g['G_M_to_E'])
            if c['n']>=4: GM16.append(g['G_M']);GE16.append(g['G_E']);DG16.append(g['Delta_G']);DGC16.append(g['Delta_G_common']);GME16.append(g['G_M_to_E'])
        BA.append(np.mean(GM));BE.append(np.mean(GE));BD.append(np.mean(DG));BDC.append(np.mean(DGC));BME.append(np.mean(GME))
        B16.append((np.mean(GM16),np.mean(GE16),np.mean(DG16),np.mean(DGC16),np.mean(GME16)))
        if (b+1)%500==0: print('b',b+1,round(time.time()-t0,1),flush=True)
    B16=np.array(B16)
    out=pd.DataFrame([
        dict(metric='G_M_all',point=df.G_M.mean(),ci_lo=np.percentile(BA,2.5),ci_hi=np.percentile(BA,97.5)),
        dict(metric='G_E_all',point=df.G_E.mean(),ci_lo=np.percentile(BE,2.5),ci_hi=np.percentile(BE,97.5)),
        dict(metric='Delta_G_all',point=df.Delta_G.mean(),ci_lo=np.percentile(BD,2.5),ci_hi=np.percentile(BD,97.5)),
        dict(metric='Delta_G_common_all',point=df.Delta_G_common.mean(),ci_lo=np.percentile(BDC,2.5),ci_hi=np.percentile(BDC,97.5)),
        dict(metric='G_M_to_E_all',point=df.G_M_to_E.mean(),ci_lo=np.percentile(BME,2.5),ci_hi=np.percentile(BME,97.5)),
        dict(metric='G_M_ge16',point=df[df.n_epochs>=4].G_M.mean(),ci_lo=np.percentile(B16[:,0],2.5),ci_hi=np.percentile(B16[:,0],97.5)),
        dict(metric='G_E_ge16',point=df[df.n_epochs>=4].G_E.mean(),ci_lo=np.percentile(B16[:,1],2.5),ci_hi=np.percentile(B16[:,1],97.5)),
        dict(metric='Delta_G_ge16',point=df[df.n_epochs>=4].Delta_G.mean(),ci_lo=np.percentile(B16[:,2],2.5),ci_hi=np.percentile(B16[:,2],97.5)),
        dict(metric='G_M_to_E_ge16',point=df[df.n_epochs>=4].G_M_to_E.mean(),ci_lo=np.percentile(B16[:,4],2.5),ci_hi=np.percentile(B16[:,4],97.5))])
    out.to_csv(os.path.join(R,'SPECTRAL_AVERAGING_POOLED.csv'),index=False)
    print(out.assign(point=100*out.point,ci_lo=100*out.ci_lo,ci_hi=100*out.ci_hi).round(4).to_string(index=False))
if __name__=='__main__': main()
