# -*- coding: utf-8 -*-
"""v20 pooled external-transfer effects across durations/cohorts, participant bootstrap preserving within-cohort repeated-measure pairing."""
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

def fitmat(X,y):
    X=np.asarray(X,float); y=np.asarray(y,float)
    return np.linalg.lstsq(np.column_stack([np.ones(len(X)),X]),y,rcond=None)[0]

def losses_transfer(tr,te,Ycol):
    prP=np.zeros((len(te),2)); prS=np.zeros((len(te),2)); prSP=np.zeros((len(te),2)); base=np.zeros((len(te),2))
    for j,c in enumerate(['O1','O2']):
        ytr=tr['Y_'+c].to_numpy(); P=tr['P_'+c].to_numpy(); S=tr['S_'+c].to_numpy(); b=ytr.mean()
        cp=fitmat(P,ytr); cs=fitmat(S,ytr); csp=np.linalg.lstsq(np.column_stack([np.ones(len(S)),S,P]),ytr,rcond=None)[0]
        y=te['Y_'+c].to_numpy(); Pt=te['P_'+c].to_numpy(); St=te['S_'+c].to_numpy()
        prP[:,j]=np.column_stack([np.ones(len(Pt)),Pt])@cp
        prS[:,j]=np.column_stack([np.ones(len(St)),St])@cs
        prSP[:,j]=np.column_stack([np.ones(len(St)),St,Pt])@csp
        base[:,j]=b
    Y=te[['Y_O1','Y_O2']].to_numpy()
    lp=np.mean((Y-prP)**2,axis=1); ls=np.mean((Y-prS)**2,axis=1); lsp=np.mean((Y-prSP)**2,axis=1)
    return lp,ls,lsp,te['subject'].to_numpy()

def main():
    raw=pd.read_csv(os.path.join(R,'V19_DURATION_FILTERED_RAW.csv'))
    conds=[]; point=[]
    for tr_ds,te_ds in [('tdbrain','dortmund'),('dortmund','tdbrain')]:
        for n in [1,2,4,8,12]:
            tr=pivot(raw[raw.valid_24],tr_ds,n,'Y_n'); te=pivot(raw[raw.valid_24],te_ds,n,'Y_n')
            lp,ls,lsp,subs=losses_transfer(tr,te,'Y_n')
            conds.append(dict(train=tr_ds,test=te_ds,n=n,duration_s=4*n,lp=lp,ls=ls,lsp=lsp,subs=subs))
            point.append((1-ls.mean()/lp.mean(),1-lsp.mean()/ls.mean()))
    point=np.array(point)
    print('per-cond gains P->S:',point[:,0].round(5)); print('per-cond S->SP:',point[:,1].round(5))
    print('mean all P->S %.6f%% S->SP %.6f%%'%(100*point[:,0].mean(),100*point[:,1].mean()))
    m16=np.array([c['n']>=4 for c in conds])
    print('mean >=16s P->S %.6f%% S->SP %.6f%%'%(100*point[m16,0].mean(),100*point[m16,1].mean()))
    # paired bootstrap: same participant indices across durations within each test cohort
    # compute >=16 separately correctly preserving same indices: redo with duration mask per condition
    rng=np.random.default_rng(20262001); B=5000; bootsA=[]; bootsS=[]; boots16A=[]; boots16S=[]
    for b in range(B):
        gA=[]; gS=[]; g16A=[]; g16S=[]
        for te_ds in ['tdbrain','dortmund']:
            cs=[c for c in conds if c['test']==te_ds]
            first=cs[0]; idx=rng.integers(0,len(first['lp']),len(first['lp']))
            for c in cs:
                ga=1-c['ls'][idx].mean()/c['lp'][idx].mean(); gs=1-c['lsp'][idx].mean()/c['ls'][idx].mean()
                gA.append(ga); gS.append(gs)
                if c['n']>=4: g16A.append(ga); g16S.append(gs)
        bootsA.append(np.mean(gA)); bootsS.append(np.mean(gS)); boots16A.append(np.mean(g16A)); boots16S.append(np.mean(g16S))
    for name,arr in [('all P->S',bootsA),('all S->SP',bootsS),('>=16 P->S',boots16A),('>=16 S->SP',boots16S)]:
        print(name, 'mean %.4f%% CI [%.4f, %.4f]'%(100*np.mean(arr),100*np.percentile(arr,2.5),100*np.percentile(arr,97.5)))
if __name__=='__main__': main()
