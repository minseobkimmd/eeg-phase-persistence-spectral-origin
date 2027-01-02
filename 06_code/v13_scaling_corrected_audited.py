# -*- coding: utf-8 -*-
"""v13 corrected spectral scaling: participant-wise interpolation, paired bootstrap, stratified sigma permutation."""
import os,sys,json
import numpy as np,pandas as pd
HERE=os.path.dirname(os.path.abspath(__file__)); ROOT=os.path.dirname(HERE); R=os.environ.get("EEG_RESULTS_DIR", os.path.join(ROOT, "results") if os.path.isdir(os.path.join(ROOT, "results")) else (os.path.join(os.path.dirname(ROOT), "results") if os.path.isdir(os.path.join(os.path.dirname(ROOT), "results")) else os.path.join(ROOT, "04_results")))
sys.path.insert(0,HERE); _CODE_DIR = os.path.join(ROOT, "code") if os.path.isdir(os.path.join(ROOT, "code")) else os.path.join(os.path.dirname(ROOT), "code"); sys.path.insert(0, _CODE_DIR)
from v13_scaling_formal import load_ds

def get_coord(D,name,sig=None,mu=None):
    cyc=D['cyc']; mu=D['mu'] if mu is None else mu; sig=D['sig'] if sig is None else sig
    if name=='cycles': return np.broadcast_to(cyc,(len(D['sub']),2,len(cyc)))
    if name=='seconds': return cyc[None,None,:]/mu[:,:,None]
    return 2*np.pi*sig[:,:,None]*cyc[None,None,:]/mu[:,:,None]

def train_mean_curve(D,tr,name,bins=200):
    U=get_coord(D,name); m=(D['cyc']>=.5)&(D['cyc']<=5.0)
    u=U[:,:,m]; y3=D['curve'][:,:,m]; valid=np.isfinite(y3)
    u=u[valid]; y=y3[valid]; subject=np.repeat(np.arange(len(D['sub'])),np.sum(valid,axis=(1,2)))
    utr=u[tr[subject]] if tr is not None else u
    ytr=y[tr[subject]] if tr is not None else y
    lo,hi=np.nanmin(utr),np.nanmax(utr); grid=np.linspace(lo,hi,bins)
    interp=np.full((len(D['sub']),2,len(grid)),np.nan)
    Ufull=U[:,:,m]
    for i in range(len(D['sub'])):
        for c in range(2):
            v=np.isfinite(y3[i,c]); 
            if v.sum()>=2: interp[i,c]=np.interp(grid,Ufull[i,c,v],y3[i,c,v],left=np.nan,right=np.nan)
    # participant-wise equal-weight mean over training participants (mean across channels after interpolation)
    trmean=np.nanmean(interp[tr],axis=(0,1)) if tr is not None else np.nanmean(interp,axis=(0,1))
    return grid,trmean

def losses(D,tr,name,sig=None,mu=None):
    grid,mean=train_mean_curve(D,tr,name,bins=200)
    U=get_coord(D,name,sig,mu); m=(D['cyc']>=.5)&(D['cyc']<=5.0)
    loss=np.full((len(D['sub']),2),np.nan)
    for i in range(len(D['sub'])):
        for c in range(2):
            v=np.isfinite(D['curve'][i,c,m]) & np.isfinite(U[i,c,m])
            if v.sum()==0: continue
            pred=np.interp(U[i,c,m][v],grid,mean,left=np.nan,right=np.nan)
            q=np.isfinite(pred)
            if q.any(): loss[i,c]=np.nanmean((D['curve'][i,c,m][v][q]-pred[q])**2)
    return loss

def boot_ci(loss_x,loss_cyc,B=5000,seed=20261620):
    # average channels within subject; require both finite
    lx=np.nanmean(loss_x,axis=1); lc=np.nanmean(loss_cyc,axis=1)
    ok=np.isfinite(lx)&np.isfinite(lc); lx=lx[ok]; lc=lc[ok]; n=len(lx)
    rng=np.random.default_rng(seed); gains=np.empty(B)
    for b in range(B):
        idx=rng.integers(0,n,n); gains[b]=1-np.mean(lx[idx])/np.mean(lc[idx])
    return float(1-np.mean(lx)/np.mean(lc)), [float(np.percentile(gains,2.5)),float(np.percentile(gains,97.5))]

def perm_losses(D,tr,name,seed=20261621,strata=None):
    # permute participant sigma pairs within IAF strata (preserve O1/O2); mu stays
    sig=D['sig'].copy(); mu=D['mu'].copy(); rng=np.random.default_rng(seed)
    if strata is None: strata=np.zeros(len(D['sub']),int)
    for s in np.unique(strata):
        idx=np.where(strata==s)[0]
        if len(idx)<2: continue
        sig[idx]=sig[rng.permutation(idx)]
    return losses(D,tr,name,sig,mu)

def main():
    rows=[]; boot_rows=[]
    for ds in ['tdbrain','dortmund']:
        D=load_ds(ds); ok=np.isfinite(D['curve']).any(axis=(1,2)) & np.isfinite(D['sig']).all(1) & np.isfinite(D['mu']).all(1)
        idx=np.where(ok)[0]; rng=np.random.default_rng(20261602); tr=np.zeros(len(D['sub']),bool); tr[idx[:len(idx)//2]]=True; rng.shuffle(tr)
        # restrict to ok by loss nan; permutation strata from f0 quartiles
        f0=D['f0']; qs=np.nanquantile(f0[np.isfinite(f0)],[0,.25,.5,.75,1]); strata=np.digitize(np.nan_to_num(f0,nan=10.0),qs[1:-1])
        loss={k:losses(D,tr,k) for k in ['cycles','seconds','x']}
        test=~tr
        ntest=int(np.sum(test & ok))
        for k in ['cycles','seconds','x']:
            rows.append(dict(analysis='corrected_within_half_split',train=ds,test=ds,coordinate=k,value=float(np.nanmean(loss[k][test])),n=ntest))
        g,ci=boot_ci(loss['x'][test],loss['cycles'][test])
        rows.append(dict(analysis='corrected_within_half_split',train=ds,test=ds,coordinate='gain',value=g,n=ntest))
        boot_rows.append(dict(dataset=ds,metric='collapse_gain',point=g,ci_lo=ci[0],ci_hi=ci[1],B=5000))
        # stratified permutation mean 300 (fast)
        pg=[]
        for b in range(300):
            lx=perm_losses(D,tr,'x',seed=20261630+b,strata=strata); lc=loss['cycles']
            lxm=np.nanmean(lx[test],axis=1); lcm=np.nanmean(lc[test],axis=1); okk=np.isfinite(lxm)&np.isfinite(lcm)
            pg.append(1-np.mean(lxm[okk])/np.mean(lcm[okk]))
        rows.append(dict(analysis='stratified_sigma_permutation',train=ds,test=ds,coordinate='gain_mean',value=float(np.nanmean(pg)),n=300))
    # cross transfer: train mean from Dtr; evaluate Dte using training coordinate grid
    for trn,ten in [('tdbrain','dortmund'),('dortmund','tdbrain')]:
        Dtr=load_ds(trn); Dte=load_ds(ten)
        for k in ['cycles','seconds','x']:
            # train mean curve from all Dtr, eval Dte
            grid,mean=train_mean_curve(Dtr,None,k,bins=200); U=get_coord(Dte,k); m=(Dte['cyc']>=.5)&(Dte['cyc']<=5.0)
            l=np.full((len(Dte['sub']),2),np.nan)
            for i in range(len(Dte['sub'])):
                for c in range(2):
                    v=np.isfinite(Dte['curve'][i,c,m])&np.isfinite(U[i,c,m])
                    pred=np.interp(U[i,c,m][v],grid,mean,left=np.nan,right=np.nan); q=np.isfinite(pred)
                    if q.any(): l[i,c]=np.nanmean((Dte['curve'][i,c,m][v][q]-pred[q])**2)
            rows.append(dict(analysis='corrected_cross_cohort',train=trn,test=ten,coordinate=k,value=float(np.nanmean(l)),n=len(Dte['sub'])))
        # not storing loss cross for bootstrap; point only
    pd.DataFrame(rows).to_csv(os.path.join(R,'SCALING_RESULTS_CORRECTED_AUDITED.csv'),index=False)
    pd.DataFrame(boot_rows).to_csv(os.path.join(R,'BOOTSTRAP_CORRECTED_AUDITED.csv'),index=False)
    print(pd.DataFrame(rows).round(4).to_string(index=False)); print(pd.DataFrame(boot_rows).round(4).to_string(index=False))

if __name__=='__main__': main()
