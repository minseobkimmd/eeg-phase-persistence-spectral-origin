# -*- coding: utf-8 -*-
"""v24 analytic replacement: external transfer, models P/S/A/AP/AS, pooled effects and joint bootstrap."""
import os,sys,argparse,time
import numpy as np,pandas as pd
HERE=os.path.dirname(os.path.abspath(__file__)); ROOT=os.path.dirname(HERE); R=os.environ.get("EEG_RESULTS_DIR", os.path.join(ROOT, "results") if os.path.isdir(os.path.join(ROOT, "results")) else (os.path.join(os.path.dirname(ROOT), "results") if os.path.isdir(os.path.join(os.path.dirname(ROOT), "results")) else os.path.join(ROOT, "04_results")))

def pivot(df,ds,n,Ycol='Y_n'):
    g=df[(df.dataset==ds)&(df.n_epochs==n)]
    out={}
    for ch in ['O1','O2']:
        h=g[g.channel==ch].set_index('subject')[['P_n',Ycol,'S_n','A_complex','A_psdpool']].rename(columns={'P_n':'P_'+ch,Ycol:'Y_'+ch,'S_n':'S_'+ch,'A_complex':'A_'+ch,'A_psdpool':'Ap_'+ch})
        out[ch]=h
    return out['O1'].join(out['O2'],how='inner').reset_index()

def design(df,c,model):
    A=df['A_'+c].to_numpy(); S=df['S_'+c].to_numpy(); P=df['P_'+c].to_numpy()
    if model=='P': return np.column_stack([np.ones(len(df)),P])
    if model=='S': return np.column_stack([np.ones(len(df)),S])
    if model=='A': return np.column_stack([np.ones(len(df)),A])
    if model=='Ap': return np.column_stack([np.ones(len(df)),df['Ap_'+c].to_numpy()])
    if model=='AP': return np.column_stack([np.ones(len(df)),A,P])
    if model=='AS': return np.column_stack([np.ones(len(df)),A,S])
    raise ValueError(model)

def eval_transfer(tr,te,models=('P','S','A','Ap','AP','AS')):
    pr={m:np.zeros((len(te),2)) for m in models}; base=np.zeros((len(te),2))
    for j,c in enumerate(['O1','O2']):
        ytr=tr['Y_'+c].to_numpy(); base[:,j]=float(np.mean(ytr)); yte=te['Y_'+c].to_numpy()
        for m in models:
            Xtr=design(tr,c,m); coef=np.linalg.lstsq(Xtr,ytr,rcond=None)[0]; pr[m][:,j]=design(te,c,m)@coef
    Y=te[['Y_O1','Y_O2']].to_numpy()
    l={m:np.mean((Y-pr[m])**2,axis=1) for m in models}
    def q2(m): return 1-np.mean(l[m])/np.mean(np.mean((Y-base)**2,axis=1))
    return l,{m:q2(m) for m in models},pr

def main():
    ap=argparse.ArgumentParser(); ap.add_argument('--B',type=int,default=5000); args=ap.parse_args()
    raw=pd.read_csv(os.path.join(R,'ANALYTIC_DURATION_RAW.csv')); raw=raw[raw.valid_24].copy()
    # deterministic point external transfer all conditions
    conds=[]; rows=[]
    for tr_ds,te_ds in [('tdbrain','dortmund'),('dortmund','tdbrain')]:
        for n in [1,2,4,8,12]:
            tr=pivot(raw,tr_ds,n); te=pivot(raw,te_ds,n)
            l,q,pr=eval_transfer(tr,te); conds.append(dict(train=tr_ds,test=te_ds,n=n,tr=tr,te=te))
            rows.append(dict(analysis='B_matched',train=tr_ds,test=te_ds,n_epochs=n,duration_s=4*n,n_train=len(tr),n_test=len(te),
                Q2_P=q['P'],Q2_S=q['S'],Q2_A=q['A'],Q2_Ap=q['Ap'],Q2_AP=q['AP'],Q2_AS=q['AS'],
                gain_P_to_A=1-l['A'].mean()/l['P'].mean(),gain_P_to_S=1-l['S'].mean()/l['P'].mean(),
                gain_S_to_A=1-l['A'].mean()/l['S'].mean(),gain_A_to_AP=1-l['AP'].mean()/l['A'].mean(),
                gain_A_to_AS=1-l['AS'].mean()/l['A'].mean(),gain_Ap_to_A=1-l['A'].mean()/l['Ap'].mean(),
                mse_P=l['P'].mean(),mse_S=l['S'].mean(),mse_A=l['A'].mean(),mse_Ap=l['Ap'].mean(),mse_AP=l['AP'].mean(),mse_AS=l['AS'].mean()))
    df=pd.DataFrame(rows); df.to_csv(os.path.join(R,'ANALYTIC_EXTERNAL_TRANSFER_POINT.csv'),index=False)
    print('point pooled P->A %.4f%% S->A %.4f%% A->AP %.4f%% A->AS %.4f%%'%(100*df.gain_P_to_A.mean(),100*df.gain_S_to_A.mean(),100*df.gain_A_to_AP.mean(),100*df.gain_A_to_AS.mean()))
    # joint both-cohort bootstrap, same index across durations, refit each draw
    rng=np.random.default_rng(20262400); BA=[];BSA=[];BS=[];BAP=[];BAS=[];B16A=[];B16SA=[];B16S=[];B16AP=[];B16AS=[]
    t0=time.time()
    for b in range(args.B):
        idxT=rng.integers(0,570,570); idxD=rng.integers(0,606,606); im={'tdbrain':idxT,'dortmund':idxD}
        ga=[];gsa=[];gs=[];gap=[];gas=[];ga16=[];gsa16=[];gs16=[];gap16=[];gas16=[]
        for c in conds:
            trb=c['tr'].iloc[im[c['train']]]; teb=c['te'].iloc[im[c['test']]]
            l,q,pr=eval_transfer(trb,teb,models=('P','S','A','AP','AS'))
            ga.append(1-l['A'].mean()/l['P'].mean()); gsa.append(1-l['A'].mean()/l['S'].mean()); gs.append(1-l['S'].mean()/l['P'].mean())
            gap.append(1-l['AP'].mean()/l['A'].mean()); gas.append(1-l['AS'].mean()/l['A'].mean())
            if c['n']>=4: ga16.append(ga[-1]); gsa16.append(gsa[-1]); gs16.append(gs[-1]); gap16.append(gap[-1]); gas16.append(gas[-1])
        BA.append(np.mean(ga));BSA.append(np.mean(gsa));BS.append(np.mean(gs));BAP.append(np.mean(gap));BAS.append(np.mean(gas))
        B16A.append(np.mean(ga16));B16SA.append(np.mean(gsa16));B16S.append(np.mean(gs16));B16AP.append(np.mean(gap16));B16AS.append(np.mean(gas16))
        if (b+1)%500==0: print('b',b+1,round(time.time()-t0,1),flush=True)
    out=pd.DataFrame([dict(metric='P_to_A',point=df.gain_P_to_A.mean(),ci_lo=np.percentile(BA,2.5),ci_hi=np.percentile(BA,97.5),B=args.B),
        dict(metric='S_to_A',point=df.gain_S_to_A.mean(),ci_lo=np.percentile(BSA,2.5),ci_hi=np.percentile(BSA,97.5),B=args.B),
        dict(metric='P_to_S',point=df.gain_P_to_S.mean(),ci_lo=np.percentile(BS,2.5),ci_hi=np.percentile(BS,97.5),B=args.B),
        dict(metric='A_to_AP',point=df.gain_A_to_AP.mean(),ci_lo=np.percentile(BAP,2.5),ci_hi=np.percentile(BAP,97.5),B=args.B),
        dict(metric='A_to_AS',point=df.gain_A_to_AS.mean(),ci_lo=np.percentile(BAS,2.5),ci_hi=np.percentile(BAS,97.5),B=args.B),
        dict(metric='P_to_A_ge16',point=df[df.n_epochs>=4].gain_P_to_A.mean(),ci_lo=np.percentile(B16A,2.5),ci_hi=np.percentile(B16A,97.5),B=args.B),
        dict(metric='S_to_A_ge16',point=df[df.n_epochs>=4].gain_S_to_A.mean(),ci_lo=np.percentile(B16SA,2.5),ci_hi=np.percentile(B16SA,97.5),B=args.B),
        dict(metric='P_to_S_ge16',point=df[df.n_epochs>=4].gain_P_to_S.mean(),ci_lo=np.percentile(B16S,2.5),ci_hi=np.percentile(B16S,97.5),B=args.B),
        dict(metric='A_to_AP_ge16',point=df[df.n_epochs>=4].gain_A_to_AP.mean(),ci_lo=np.percentile(B16AP,2.5),ci_hi=np.percentile(B16AP,97.5),B=args.B),
        dict(metric='A_to_AS_ge16',point=df[df.n_epochs>=4].gain_A_to_AS.mean(),ci_lo=np.percentile(B16AS,2.5),ci_hi=np.percentile(B16AS,97.5),B=args.B)])
    out.to_csv(os.path.join(R,'ANALYTIC_POOLED_EFFECTS.csv'),index=False)
    print(out.assign(point=100*out.point,ci_lo=100*out.ci_lo,ci_hi=100*out.ci_hi).round(4).to_string(index=False))
if __name__=='__main__': main()
