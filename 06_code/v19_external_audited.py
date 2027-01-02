# -*- coding: utf-8 -*-
"""v19 external transfer audited: training-mean Q2 baseline and both-cohort bootstrap."""
import os,sys
import numpy as np,pandas as pd
HERE=os.path.dirname(os.path.abspath(__file__)); ROOT=os.path.dirname(HERE); R=os.environ.get("EEG_RESULTS_DIR", os.path.join(ROOT, "results") if os.path.isdir(os.path.join(ROOT, "results")) else (os.path.join(os.path.dirname(ROOT), "results") if os.path.isdir(os.path.join(os.path.dirname(ROOT), "results")) else os.path.join(ROOT, "04_results")))

def pivot(df,ds,n,Ycol):
    g=df[(df.dataset==ds)&(df.n_epochs==n)]
    out={}
    for ch in ['O1','O2']:
        h=g[g.channel==ch].set_index('subject')[['P_n',Ycol,'S_n']].rename(columns={'P_n':'P_'+ch,Ycol:'Y_'+ch,'S_n':'S_'+ch})
        out[ch]=h
    return out['O1'].join(out['O2'],how='inner').reset_index()

def fit(X,y):
    X=np.asarray(X,float); y=np.asarray(y,float)
    return np.linalg.lstsq(np.column_stack([np.ones(len(X)),X]),y,rcond=None)[0]

def eval_transfer(tr,te,Ycol):
    coef={}
    trbase={}
    for c in ['O1','O2']:
        ytr=tr['Y_'+c].to_numpy(); P=tr['P_'+c].to_numpy(); S=tr['S_'+c].to_numpy()
        coef[('P',c)]=fit(P,ytr); coef[('S',c)]=fit(S,ytr)
        coef[('SP',c)]=np.linalg.lstsq(np.column_stack([np.ones(len(S)),S,P]),ytr,rcond=None)[0]
        trbase[c]=float(np.mean(ytr))
    pr={k:np.zeros((len(te),2)) for k in ['P','S','SP']}; base=np.zeros((len(te),2))
    for j,c in enumerate(['O1','O2']):
        y=te['Y_'+c].to_numpy(); P=te['P_'+c].to_numpy(); S=te['S_'+c].to_numpy()
        base[:,j]=trbase[c]
        pr['P'][:,j]=np.column_stack([np.ones(len(P)),P])@coef[('P',c)]
        pr['S'][:,j]=np.column_stack([np.ones(len(S)),S])@coef[('S',c)]
        pr['SP'][:,j]=np.column_stack([np.ones(len(S)),S,P])@coef[('SP',c)]
    Y=te[['Y_O1','Y_O2']].to_numpy()
    def q2(p): return 1-np.mean(np.mean((Y-p)**2,axis=1))/np.mean(np.mean((Y-base)**2,axis=1))
    lp=np.mean((Y-pr['P'])**2,axis=1); ls=np.mean((Y-pr['S'])**2,axis=1); lsp=np.mean((Y-pr['SP'])**2,axis=1)
    return pr,base,{'P':q2(pr['P']),'S':q2(pr['S']),'SP':q2(pr['SP'])},lp,ls,lsp

def main():
    raw=pd.read_csv(os.path.join(R,'V19_DURATION_FILTERED_RAW.csv'))
    rows=[]; rng=np.random.default_rng(20261930)
    for analysis,Ycol in [('B_matched','Y_n'),('A_fixed_target','Y_fixed')]:
        for tr_ds,te_ds in [('tdbrain','dortmund'),('dortmund','tdbrain')]:
            for n in [1,2,4,8,12]:
                tr=pivot(raw[raw.valid_24],tr_ds,n,Ycol); te=pivot(raw[raw.valid_24],te_ds,n,Ycol)
                pr,base,qs,lp,ls,lsp=eval_transfer(tr,te,Ycol)
                # both-cohort bootstrap: resample train and test, refit each draw
                gps=[];gsp=[]
                for b in range(5000):
                    tri=rng.integers(0,len(tr),len(tr)); tei=rng.integers(0,len(te),len(te))
                    trb=tr.iloc[tri]; teb=te.iloc[tei]
                    _,_,_,lpb,lsb,lspb=eval_transfer(trb,teb,Ycol)
                    gps.append(1-lsb.mean()/lpb.mean()); gsp.append(1-lspb.mean()/lsb.mean())
                rows.append(dict(analysis=analysis,train=tr_ds,test=te_ds,n_epochs=n,duration_s=4*n,n_train=len(tr),n_test=len(te),
                    Q2_P_trainbase=qs['P'],Q2_S_trainbase=qs['S'],Q2_SP_trainbase=qs['SP'],
                    gain_P_to_S=1-ls.mean()/lp.mean(),gain_P_to_S_lo=np.percentile(gps,2.5),gain_P_to_S_hi=np.percentile(gps,97.5),
                    gain_S_to_SP=1-lsp.mean()/ls.mean(),gain_S_to_SP_lo=np.percentile(gsp,2.5),gain_S_to_SP_hi=np.percentile(gsp,97.5)))
    out=pd.DataFrame(rows); out.to_csv(os.path.join(R,'V19_EXTERNAL_TRANSFER_AUDITED.csv'),index=False)
    print(out[(out.analysis=='B_matched')&(out.n_epochs==4)].round(4).to_string(index=False))
if __name__=='__main__': main()
