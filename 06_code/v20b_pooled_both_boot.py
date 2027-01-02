# -*- coding: utf-8 -*-
"""v20b pooled effects: bootstrap resamples both cohorts jointly (same indices across durations) and refits models."""
import os,sys,argparse
import numpy as np,pandas as pd
HERE=os.path.dirname(os.path.abspath(__file__)); ROOT=os.path.dirname(HERE); R=os.environ.get("EEG_RESULTS_DIR", os.path.join(ROOT, "results") if os.path.isdir(os.path.join(ROOT, "results")) else (os.path.join(os.path.dirname(ROOT), "results") if os.path.isdir(os.path.join(os.path.dirname(ROOT), "results")) else os.path.join(ROOT, "04_results")))

def pivot(df,ds,n,Ycol):
    g=df[(df.dataset==ds)&(df.n_epochs==n)]
    out={}
    for ch in ['O1','O2']:
        h=g[g.channel==ch].set_index('subject')[['P_n',Ycol,'S_n']].rename(columns={'P_n':'P_'+ch,Ycol:'Y_'+ch,'S_n':'S_'+ch})
        out[ch]=h
    return out['O1'].join(out['O2'],how='inner').reset_index()

def losses_transfer(tr,te,Ycol):
    prP=np.zeros((len(te),2)); prS=np.zeros((len(te),2)); prSP=np.zeros((len(te),2))
    for j,c in enumerate(['O1','O2']):
        ytr=tr['Y_'+c].to_numpy(); P=tr['P_'+c].to_numpy(); S=tr['S_'+c].to_numpy()
        cp=np.linalg.lstsq(np.column_stack([np.ones(len(P)),P]),ytr,rcond=None)[0]
        cs=np.linalg.lstsq(np.column_stack([np.ones(len(S)),S]),ytr,rcond=None)[0]
        csp=np.linalg.lstsq(np.column_stack([np.ones(len(S)),S,P]),ytr,rcond=None)[0]
        Pt=te['P_'+c].to_numpy(); St=te['S_'+c].to_numpy()
        prP[:,j]=np.column_stack([np.ones(len(Pt)),Pt])@cp
        prS[:,j]=np.column_stack([np.ones(len(St)),St])@cs
        prSP[:,j]=np.column_stack([np.ones(len(St)),St,Pt])@csp
    Y=te[['Y_O1','Y_O2']].to_numpy()
    return np.mean((Y-prP)**2,axis=1),np.mean((Y-prS)**2,axis=1),np.mean((Y-prSP)**2,axis=1)

def main():
    ap=argparse.ArgumentParser(); ap.add_argument('--B',type=int,default=5000); args=ap.parse_args()
    raw=pd.read_csv(os.path.join(R,'V19_DURATION_FILTERED_RAW.csv'))
    conds=[]
    for tr_ds,te_ds in [('tdbrain','dortmund'),('dortmund','tdbrain')]:
        for n in [1,2,4,8,12]:
            tr=pivot(raw[raw.valid_24],tr_ds,n,'Y_n'); te=pivot(raw[raw.valid_24],te_ds,n,'Y_n')
            conds.append(dict(train=tr_ds,test=te_ds,n=n,tr=tr,te=te))
    rng=np.random.default_rng(20262010); BA=[];BS=[];B16A=[];B16S=[]
    for b in range(args.B):
        idxT=rng.integers(0,570,570); idxD=rng.integers(0,606,606); idxmap={'tdbrain':idxT,'dortmund':idxD}
        gA=[];gS=[];g16A=[];g16S=[]
        for c in conds:
            trb=c['tr'].iloc[idxmap[c['train']]]; teb=c['te'].iloc[idxmap[c['test']]]
            lp,ls,lsp=losses_transfer(trb,teb,'Y_n')
            ga=1-ls.mean()/lp.mean(); gs=1-lsp.mean()/ls.mean()
            gA.append(ga); gS.append(gs)
            if c['n']>=4: g16A.append(ga); g16S.append(gs)
        BA.append(np.mean(gA)); BS.append(np.mean(gS)); B16A.append(np.mean(g16A)); B16S.append(np.mean(g16S))
        if (b+1)%500==0: print('b',b+1,flush=True)
    out=pd.DataFrame([dict(metric='all_P_to_S',mean=np.mean(BA),ci_lo=np.percentile(BA,2.5),ci_hi=np.percentile(BA,97.5),B=args.B),
        dict(metric='all_S_to_SP',mean=np.mean(BS),ci_lo=np.percentile(BS,2.5),ci_hi=np.percentile(BS,97.5),B=args.B),
        dict(metric='ge16_P_to_S',mean=np.mean(B16A),ci_lo=np.percentile(B16A,2.5),ci_hi=np.percentile(B16A,97.5),B=args.B),
        dict(metric='ge16_S_to_SP',mean=np.mean(B16S),ci_lo=np.percentile(B16S,2.5),ci_hi=np.percentile(B16S,97.5),B=args.B)])
    out.to_csv(os.path.join(R,'V20_POOLED_EFFECTS_BOTHBOOT.csv'),index=False)
    print(out.assign(mean=100*out['mean'],ci_lo=100*out['ci_lo'],ci_hi=100*out['ci_hi']).round(4).to_string(index=False))
if __name__=='__main__': main()
