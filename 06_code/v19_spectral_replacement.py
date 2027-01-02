# -*- coding: utf-8 -*-
"""v19 spectral replacement: overlap-corrected duration, 10-fold matched calibration, external transfer, residual sufficiency."""
import os,sys,json
import numpy as np,pandas as pd
from sklearn.model_selection import KFold
HERE=os.path.dirname(os.path.abspath(__file__)); ROOT=os.path.dirname(HERE); R=os.environ.get("EEG_RESULTS_DIR", os.path.join(ROOT, "results") if os.path.isdir(os.path.join(ROOT, "results")) else (os.path.join(os.path.dirname(ROOT), "results") if os.path.isdir(os.path.join(os.path.dirname(ROOT), "results")) else os.path.join(ROOT, "04_results")))

def epoch_counts():
    out=[]
    for ds in ['tdbrain','dortmund']:
        for f in sorted(os.listdir(os.path.join(R,f'cache_{ds}'))):
            if f.endswith('.npz'):
                z=np.load(os.path.join(R,f'cache_{ds}',f),allow_pickle=True)
                if z['data'].ndim==3: out.append((ds,str(z['subject']),int(z['data'].shape[0])))
    return pd.DataFrame(out,columns=['dataset','subject','n_available'])

def fit_linear(X,y):
    X=np.asarray(X,float); y=np.asarray(y,float)
    A=np.column_stack([np.ones(len(X)),X]); return np.linalg.lstsq(A,y,rcond=None)[0]

def pred(coef,X):
    A=np.column_stack([np.ones(len(X)),X]); return A@coef

def pivot_duration(raw,ds,n,Ycol):
    g=raw[(raw.dataset==ds)&(raw.n_epochs==n)].copy()
    # pivot per subject to both channels; retain complete pairs
    out={}
    for ch in ['O1','O2']:
        h=g[g.channel==ch].set_index('subject')[['P_n',Ycol,'S_n']].rename(columns={'P_n':'P_'+ch,Ycol:'Y_'+ch,'S_n':'S_'+ch})
        out[ch]=h
    m=out['O1'].join(out['O2'],how='inner').reset_index()
    return m

def loss_vec(df,Ycol):
    # participant-level mean squared loss across O1/O2
    lp=np.mean([(df['Y_'+c]-df['P_'+c])**2 for c in ['O1','O2']],axis=0)
    ls=np.mean([(df['Y_'+c]-df['S_'+c])**2 for c in ['O1','O2']],axis=0)
    return lp,ls

def cv_eval(df,Ycol,seed=20261900):
    n=len(df); folds=list(KFold(10,shuffle=True,random_state=seed).split(df))
    preds={'P':np.zeros((n,2)),'S':np.zeros((n,2)),'SP':np.zeros((n,2))}; base=np.zeros((n,2))
    for tr,te in folds:
        for c_idx,c in enumerate(['O1','O2']):
            y=df['Y_'+c].to_numpy(); P=df['P_'+c].to_numpy(); S=df['S_'+c].to_numpy()
            ytr=y[tr]; m=float(ytr.mean()); base[te,c_idx]=m
            coefP=fit_linear(P[tr],ytr); coefS=fit_linear(S[tr],ytr)
            X=[S[tr],P[tr]]; ASP=np.column_stack([np.ones(len(tr)),S[tr],P[tr]]); coefSP=np.linalg.lstsq(ASP,ytr,rcond=None)[0]
            preds['P'][te,c_idx]=pred(coefP,P[te]); preds['S'][te,c_idx]=pred(coefS,S[te])
            preds['SP'][te,c_idx]=np.column_stack([np.ones(len(te)),S[te],P[te]])@coefSP
    def q2(pr):
        sse=np.mean(np.mean((df[['Y_O1','Y_O2']].to_numpy()-pr)**2,axis=1)*n)
        ssb=np.mean(np.mean((df[['Y_O1','Y_O2']].to_numpy()-base)**2,axis=1)*n)
        return 1-sse/ssb
    lp,ls=loss_vec(df,Ycol); lsp=np.mean(np.mean((df[['Y_O1','Y_O2']].to_numpy()-preds['SP'])**2,axis=1))
    return {k:q2(v) for k,v in preds.items()}, preds, base

def transfer(train_df,test_df,Ycol):
    # fit per channel on all training; evaluate on test; return Q2, losses, predictions
    coef={}
    for c in ['O1','O2']:
        ytr=train_df['Y_'+c].to_numpy(); P=train_df['P_'+c].to_numpy(); S=train_df['S_'+c].to_numpy()
        coef[('P',c)]=fit_linear(P,ytr); coef[('S',c)]=fit_linear(S,ytr)
        coef[('SP',c)]=np.linalg.lstsq(np.column_stack([np.ones(len(S)),S,P]),ytr,rcond=None)[0]
    pr={'P':np.zeros((len(test_df),2)),'S':np.zeros((len(test_df),2)),'SP':np.zeros((len(test_df),2))}; base=np.zeros((len(test_df),2))
    for j,c in enumerate(['O1','O2']):
        y=test_df['Y_'+c].to_numpy(); P=test_df['P_'+c].to_numpy(); S=test_df['S_'+c].to_numpy(); base[:,j]=y.mean()
        pr['P'][:,j]=pred(coef[('P',c)],P); pr['S'][:,j]=pred(coef[('S',c)],S)
        pr['SP'][:,j]=np.column_stack([np.ones(len(S)),S,P])@coef[('SP',c)]
    Y=test_df[['Y_O1','Y_O2']].to_numpy()
    def q2(p): return 1-np.mean(np.mean((Y-p)**2,axis=1))/np.mean(np.mean((Y-base)**2,axis=1))
    lp=np.mean((Y-pr['P'])**2,axis=1); ls=np.mean((Y-pr['S'])**2,axis=1); lsp=np.mean((Y-pr['SP'])**2,axis=1)
    return coef,pr,{'P':q2(pr['P']),'S':q2(pr['S']),'SP':q2(pr['SP'])},lp,ls,lsp

def main():
    counts=epoch_counts(); counts.to_csv(os.path.join(R,'V19_EPOCH_COUNTS.csv'),index=False)
    raw=pd.read_csv(os.path.join(R,'DURATION_SCALING_RAW.csv')).merge(counts,on=['dataset','subject'],how='left')
    audit=[]
    for ds in ['tdbrain','dortmund']:
        for n in [1,2,4,8,12]:
            g=raw[(raw.dataset==ds)&(raw.n_epochs==n)&(raw.channel=='O1')]
            audit.append(dict(dataset=ds,n_epochs=n,n_total=len(g),n_ge_2n=int((g.n_available>=2*n).sum()),n_ge_24=int((g.n_available>=24).sum()),
                min_available=int(g.n_available.min()),max_available=int(g.n_available.max()),overlap_if_all=(g.n_available<2*n).sum()))
    pd.DataFrame(audit).to_csv(os.path.join(R,'V19_EPOCH_OVERLAP_AUDIT.csv'),index=False)
    # filtered raw with valid_2n and common24 flags
    raw['valid_2n']=raw.n_available>=2*raw.n_epochs; raw['valid_24']=raw.n_available>=24
    raw.to_csv(os.path.join(R,'V19_DURATION_FILTERED_RAW.csv'),index=False)
    cv_rows=[]; ext_rows=[]; res_rows=[]
    for scope,flag in [('condition_specific','valid_2n'),('common_24','valid_24')]:
        for ds in ['tdbrain','dortmund']:
            for n in [1,2,4,8,12]:
                Ycol='Y_n'
                m=pivot_duration(raw[raw[flag]],ds,n,Ycol)
                if len(m)<20: continue
                qs,preds,base=cv_eval(m,Ycol)
                Y=m[['Y_O1','Y_O2']].to_numpy()
                lp=np.mean((Y-preds['P'])**2,axis=1)
                ls=np.mean((Y-preds['S'])**2,axis=1)
                lsp=np.mean((Y-preds['SP'])**2,axis=1)
                raw_lp=np.mean((Y-m[['P_O1','P_O2']].to_numpy())**2,axis=1)
                raw_ls=np.mean((Y-m[['S_O1','S_O2']].to_numpy())**2,axis=1)
                # paired bootstrap for gains P->S and S->SP
                rng=np.random.default_rng(20261910); nsub=len(m); gps=[]; gsp=[]; graw=[]
                for b in range(2000):
                    idx=rng.integers(0,nsub,nsub); gps.append(1-ls[idx].mean()/lp[idx].mean()); gsp.append(1-lsp[idx].mean()/ls[idx].mean()); graw.append(1-raw_ls[idx].mean()/raw_lp[idx].mean())
                cv_rows.append(dict(scope=scope,dataset=ds,n_epochs=n,duration_s=4*n,n_participants=nsub,
                    Q2_P=qs['P'],Q2_S=qs['S'],Q2_SP=qs['SP'],gain_P_to_S=1-ls.mean()/lp.mean(),gain_P_to_S_lo=np.percentile(gps,2.5),gain_P_to_S_hi=np.percentile(gps,97.5),
                    gain_S_to_SP=1-lsp.mean()/ls.mean(),gain_S_to_SP_lo=np.percentile(gsp,2.5),gain_S_to_SP_hi=np.percentile(gsp,97.5),
                    raw_gain_P_to_S=1-raw_ls.mean()/raw_lp.mean(),raw_gain_P_to_S_lo=np.percentile(graw,2.5),raw_gain_P_to_S_hi=np.percentile(graw,97.5)))
    cv=pd.DataFrame(cv_rows); cv.to_csv(os.path.join(R,'V19_MATCHED_CALIBRATION.csv'),index=False)
    # external cohort transfer, primary matched; fixed target too
    for analysis,Ycol in [('B_matched','Y_n'),('A_fixed_target','Y_fixed')]:
        for tr_ds,te_ds in [('tdbrain','dortmund'),('dortmund','tdbrain')]:
            for n in [1,2,4,8,12]:
                # use common_24 subset for both; for n<=8 still common_24 to make duration comparable across all n; also condition-specific separately maybe
                for scope,flag in [('common_24','valid_24'),('condition_specific','valid_2n')]:
                    tr=pivot_duration(raw[raw[flag]],tr_ds,n,Ycol); te=pivot_duration(raw[raw[flag]],te_ds,n,Ycol)
                    if len(tr)<20 or len(te)<20: continue
                    coef,pr,qs,lp,ls,lsp=transfer(tr,te,Ycol)
                    rng=np.random.default_rng(20261920); gps=[]; gsp=[]
                    nsub=len(te)
                    for b in range(5000):
                        idx=rng.integers(0,nsub,nsub); gps.append(1-ls[idx].mean()/lp[idx].mean()); gsp.append(1-lsp[idx].mean()/ls[idx].mean())
                    # training-resampled CIs (200 fits) for primary 16s common? do for all maybe 50 for economy
                    gps_tr=[]; gsp_tr=[]
                    for b in range(50):
                        bi=rng.integers(0,len(tr),len(tr)); trb=tr.iloc[bi]
                        _,_,qs_r,lp_r,ls_r,lsp_r=transfer(trb,te,Ycol)
                        gps_tr.append(1-ls_r.mean()/lp_r.mean()); gsp_tr.append(1-lsp_r.mean()/ls_r.mean())
                    ext_rows.append(dict(analysis=analysis,scope=scope,train=tr_ds,test=te_ds,n_epochs=n,duration_s=4*n,n_train=len(tr),n_test=len(te),
                        Q2_P=qs['P'],Q2_S=qs['S'],Q2_SP=qs['SP'],gain_P_to_S=1-ls.mean()/lp.mean(),gain_P_to_S_lo=np.percentile(gps,2.5),gain_P_to_S_hi=np.percentile(gps,97.5),
                        gain_P_to_S_train_lo=np.percentile(gps_tr,2.5),gain_P_to_S_train_hi=np.percentile(gps_tr,97.5),
                        gain_S_to_SP=1-lsp.mean()/ls.mean(),gain_S_to_SP_lo=np.percentile(gsp,2.5),gain_S_to_SP_hi=np.percentile(gsp,97.5),
                        gain_S_to_SP_train_lo=np.percentile(gsp_tr,2.5),gain_S_to_SP_train_hi=np.percentile(gsp_tr,97.5)))
    ext=pd.DataFrame(ext_rows); ext.to_csv(os.path.join(R,'V19_EXTERNAL_TRANSFER.csv'),index=False)
    # residual sufficiency task 5: train P~S and Y~S on training, test residual covariance on independent cohort
    for Ycol in ['Y_n','Y_fixed']:
        for tr_ds,te_ds in [('tdbrain','dortmund'),('dortmund','tdbrain')]:
            for n in [1,4,8,12]:
                tr=pivot_duration(raw[raw.valid_2n],tr_ds,n,Ycol); te=pivot_duration(raw[raw.valid_2n],te_ds,n,Ycol)
                if len(tr)<20 or len(te)<20: continue
                for c in ['O1','O2']:
                    Ptr=tr['P_'+c].to_numpy(); Str=tr['S_'+c].to_numpy(); Ytr=tr['Y_'+c].to_numpy()
                    bPS=fit_linear(Str,Ptr); bYS=fit_linear(Str,Ytr)
                    Pte=te['P_'+c].to_numpy(); Ste=te['S_'+c].to_numpy(); Yte=te['Y_'+c].to_numpy()
                    rP=Pte-pred(bPS,Ste); rY=Yte-pred(bYS,Ste)
                    cov=np.cov(rY,rP,ddof=1)[0,1]; corr=np.corrcoef(rY,rP)[0,1]
                    # partial correlation Y,P given S on test: residual correlation equals partial corr
                    res_rows.append(dict(analysis=('matched' if Ycol=='Y_n' else 'fixed'),train=tr_ds,test=te_ds,n_epochs=n,duration_s=4*n,channel=c,n_test=len(te),
                        cov_resid=cov,corr_resid=corr,R2_residP=1-np.var(rP)/np.var(Pte) if np.var(Pte)>0 else np.nan))
    pd.DataFrame(res_rows).to_csv(os.path.join(R,'V19_RESIDUAL_SUFFICIENCY.csv'),index=False)
    print('CV\n',cv.round(4).to_string(index=False)); print('\nEXT matched 16s\n',ext[(ext.analysis=='B_matched')&(ext.n_epochs==4)&(ext.scope=='common_24')].round(4).to_string(index=False))
if __name__=='__main__': main()
