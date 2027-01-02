# -*- coding: utf-8 -*-
"""v13 formal spectral scaling collapse + bandwidth-only M2 audit (TDBRAIN, Dortmund)."""
import os,sys,json
import numpy as np,pandas as pd
HERE=os.path.dirname(os.path.abspath(__file__)); ROOT=os.path.dirname(HERE); R=os.environ.get("EEG_RESULTS_DIR", os.path.join(ROOT, "results") if os.path.isdir(os.path.join(ROOT, "results")) else (os.path.join(os.path.dirname(ROOT), "results") if os.path.isdir(os.path.join(os.path.dirname(ROOT), "results")) else os.path.join(ROOT, "04_results")))
sys.path.insert(0,HERE); _CODE_DIR = os.path.join(ROOT, "code") if os.path.isdir(os.path.join(ROOT, "code")) else os.path.join(os.path.dirname(ROOT), "code"); sys.path.insert(0, _CODE_DIR)
from pacf_core_v7 import morlet_kernel,FS,CYCLES_COMMON,gaussian_C1

def load_ds(ds):
    z=np.load(os.path.join(R,f'v7_observed_{ds}.npz'),allow_pickle=True)
    sub=[str(s) for s in z['subjects']]; C=z['Cobs'].astype(float)
    if ds=='tdbrain':
        ps=np.load(os.path.join(R,'tdbrain_psd_full.npz'),allow_pickle=True); P=ps['psd'].astype(float)
        meta=pd.read_csv(os.path.join(R,'tdbrain_subjects.csv')).set_index('subject')
    else:
        ps=np.load(os.path.join(R,'dortmund_psd_v2.npz'),allow_pickle=True); P=ps['psd_A'].astype(float)
        meta=pd.read_csv(os.path.join(R,'dortmund_subjects.csv')).set_index('subject')
    freqs=z['freqs'].astype(float); cyc=CYCLES_COMMON; L=len(cyc)
    n=len(sub); sig=np.full((n,2),np.nan); mu=np.full((n,2),np.nan); f0=np.full(n,np.nan)
    for i,s in enumerate(sub):
        f0[i]=float(meta.loc[s,'iaf_hz']) if s in meta.index and np.isfinite(meta.loc[s,'iaf_hz']) else np.nan
        if not np.isfinite(f0[i]): f0[i]=10.0
        h=morlet_kernel(FS,float(f0[i]),omega0=7.5); H=np.fft.fft(h,n=2*(len(freqs)-1))[:len(freqs)]
        for c in range(2):
            w=np.maximum(P[i,c]*np.abs(H)**2,0); tot=w.sum()
            if tot<=0: continue
            w=w/tot; muf=(w*freqs).sum(); sig[i,c]=np.sqrt((w*(freqs-muf)**2).sum()); mu[i,c]=muf
    curve=C[:,:,1,:L]  # split-B C1 common-grid
    return dict(ds=ds,sub=sub,curve=curve,sig=sig,mu=mu,f0=f0,cyc=cyc)

def err_coord(D,U,tr,te,bins=61):
    cyc=D['cyc']; m=(cyc>=0.5)&(cyc<=5.0); vals=D['curve'][:,:,m]
    u=U[:,:,m]; mask=D['valid'][:,:,m]
    ut=u[mask]; vals=vals[mask]
    subj=np.repeat(np.arange(len(D['sub'])),np.sum(mask,axis=(1,2))) if False else None
    # map each element to subject
    subj=np.repeat(np.arange(len(D['sub'])), np.sum(mask,axis=(1,2)))
    trm=tr[subj]; tem=te[subj]
    if not trm.any() or not tem.any(): return np.nan
    lo,hi=np.nanmin(ut),np.nanmax(ut)
    edges=np.linspace(lo,hi,bins+1); centers=(edges[:-1]+edges[1:])/2
    means=np.array([np.nanmean(vals[(ut>=edges[b])&(ut<edges[b+1])&trm]) if ((ut>=edges[b])&(ut<edges[b+1])&trm).any() else np.nan for b in range(bins)])
    good=np.isfinite(means)
    pred=np.interp(ut,centers[good],means[good],left=means[good][0],right=means[good][-1])
    return float(np.nanmean((vals[tem]-pred[tem])**2))

def eval_pair(D,tr,te,perm=False,rng=None):
    cyc=D['cyc']; mu=D['mu']; sig=D['sig']
    if perm:
        s2=sig.copy()
        for c in range(2):
            valid=np.where(np.isfinite(s2[:,c]))[0]
            s2[valid,c]=s2[rng.permutation(valid),c]
        sig=s2
    U={'cycles':np.broadcast_to(cyc,(len(D['sub']),2,len(cyc))),
       'seconds':cyc[None,None,:]/mu[:,:,None],
       'x':2*np.pi*sig[:,:,None]*cyc[None,None,:]/mu[:,:,None]}
    out={k:err_coord(D,U[k],tr,te) for k in U}
    out['gain']=1-out['x']/out['cycles'] if out['cycles'] else np.nan
    return out

def main():
    rows=[]
    for ds in ['tdbrain','dortmund']:
        D=load_ds(ds)
        ok=np.isfinite(D['curve']).any(axis=(1,2)) & np.isfinite(D['sig']).all(1) & np.isfinite(D['mu']).all(1)
        D['valid']=np.isfinite(D['curve']) & np.isfinite(D['mu'])[:,:,None]
        idx=np.where(ok)[0]
        rng=np.random.default_rng(20261602); tr=np.zeros(len(idx),bool); tr[:len(idx)//2]=True; rng.shuffle(tr); te=~tr
        out=eval_pair(D,tr,te)
        for k in ['cycles','seconds','x','gain']: rows.append(dict(analysis='within_half_split',train=ds,test=ds,coordinate=k,value=out[k],n=int(te.sum())))
        # bootstrap gain on test participants
        gains=[]; rngb=np.random.default_rng(20261603)
        for b in range(300):
            boot=rngb.choice(np.arange(len(idx)),len(idx),replace=True); tb=np.zeros(len(idx),bool); tb[boot]=True
            # use fixed train split; evaluate gain via existing per-element? use subset training? approximate recompute on test subjects selected
            # simpler bootstrap subjects from test set
            te_idx=np.where(te)[0]; sel=rngb.choice(te_idx,len(te_idx),replace=True)
            # compute pair error recomputation with subset test mask
            tem=np.zeros(len(idx),bool); tem[sel]=True
            # use train; evaluate on selected test (duplicates ignored -> approximate)
            oo=eval_pair(D,tr,tem)
            gains.append(oo['gain'])
        rows.append(dict(analysis='within_half_split_bootstrap_CI',train=ds,test=ds,coordinate='gain',value=float(np.nanpercentile(gains,2.5)),n=300,note='CI low'))
        rows.append(dict(analysis='within_half_split_bootstrap_CI',train=ds,test=ds,coordinate='gain',value=float(np.nanpercentile(gains,97.5)),n=300,note='CI high'))
        # permutation control (sigma permutation) 100
        pg=[]; rngp=np.random.default_rng(20261604)
        for b in range(100):
            oo=eval_pair(D,tr,te,perm=True,rng=rngp); pg.append(oo['gain'])
        rows.append(dict(analysis='sigma_permutation',train=ds,test=ds,coordinate='gain_mean',value=float(np.nanmean(pg)),n=100,note='descriptive permutation mean'))
        D['ok']=ok; 
        # save for cross transfer
        globals()[ds]=D
    # cross-cohort transfer using same definitions
    for trn,ten in [('tdbrain','dortmund'),('dortmund','tdbrain')]:
        Dtr=globals()[trn]; Dte=globals()[ten]; cyc=Dtr['cyc']
        # need train/test masks arrays; build train all Dtr, test all Dte via manual function modified: use err_coord with tr all true and te all true but masks correspond different D!
        # implement direct train mean from Dtr and evaluate Dte
        res={}
        for k in ['cycles','seconds','x']:
            def get(D):
                cyc=D['cyc']; mu=D['mu']; sig=D['sig']
                if k=='cycles': return np.broadcast_to(cyc,(len(D['sub']),2,len(cyc)))
                if k=='seconds': return cyc[None,None,:]/mu[:,:,None]
                return 2*np.pi*sig[:,:,None]*cyc[None,None,:]/mu[:,:,None]
            Utr=get(Dtr); Ute=get(Dte); m=(cyc>=.5)&(cyc<=5.0)
            vals_tr=Dtr['curve'][:,:,m]; valid_tr=np.isfinite(Dtr['curve'])[:,:,m]; ut=Utr[:,:,m][valid_tr]; vt=vals_tr[valid_tr]
            vals_te=Dte['curve'][:,:,m]; valid_te=np.isfinite(Dte['curve'])[:,:,m]; ue=Ute[:,:,m][valid_te]; ve=vals_te[valid_te]
            edges=np.linspace(np.nanmin(ut),np.nanmax(ut),61); centers=(edges[:-1]+edges[1:])/2
            means=np.array([np.nanmean(vt[(ut>=edges[b])&(ut<edges[b+1])]) if ((ut>=edges[b])&(ut<edges[b+1])).any() else np.nan for b in range(len(centers))])
            good=np.isfinite(means); pred=np.interp(ue,centers[good],means[good],left=means[good][0],right=means[good][-1])
            res[k]=float(np.nanmean((ve-pred)**2))
        res['gain']=1-res['x']/res['cycles']
        for k in ['cycles','seconds','x','gain']: rows.append(dict(analysis='cross_cohort_transfer',train=trn,test=ten,coordinate=k,value=res[k],n=len(Dte['sub'])))
    df=pd.DataFrame(rows); df.to_csv(os.path.join(R,'v13_scaling_formal.csv'),index=False)
    print(df.round(4).to_string(index=False))

if __name__=='__main__': main()
