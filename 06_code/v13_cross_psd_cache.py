# -*- coding: utf-8 -*-
"""v13: cache 4-s and 16-s Hann Welch auto/cross spectra from Dortmund split-A continuous EEG."""
import os, sys, numpy as np
from scipy.signal import detrend, resample_poly, butter, sosfiltfilt, welch, csd
from concurrent.futures import ProcessPoolExecutor
HERE=os.path.dirname(os.path.abspath(__file__)); ROOT=os.path.dirname(HERE); R=os.environ.get("EEG_RESULTS_DIR", os.path.join(ROOT, "results") if os.path.isdir(os.path.join(ROOT, "results")) else (os.path.join(os.path.dirname(ROOT), "results") if os.path.isdir(os.path.join(os.path.dirname(ROOT), "results")) else os.path.join(ROOT, "04_results")))

def one(s):
    import mne
    do_bids=os.environ.get("DORTMUND_BIDS_DIR", os.path.join(ROOT,"data","dortmund_bids")); p=os.path.join(do_bids, s, "ses-1", "eeg", f"{s}_ses-1_task-EyesClosed_acq-pre_eeg.edf")
    raw=mne.io.read_raw_edf(p, preload=False, verbose='ERROR')
    raw.pick(['O1','O2'])
    x=raw.get_data()  # 2, n
    x=detrend(x, axis=1)
    x=resample_poly(x, 500, 1000, axis=1)
    sos=butter(4,[49.5,50.5],btype='bandstop',fs=500,output='sos'); x=sosfiltfilt(sos,x,axis=1)
    sos=butter(4,[0.5,45],btype='bandpass',fs=500,output='sos'); x=sosfiltfilt(sos,x,axis=1)
    x=x[:,1000:1000+44000]  # 2 s trim then 88 s A
    out=[]
    for nperseg,noverlap in [(2000,0),(8000,4000)]:
        f,p11=welch(x[0],fs=500,window='hann',nperseg=nperseg,noverlap=noverlap,detrend='constant',scaling='density')
        _,p22=welch(x[1],fs=500,window='hann',nperseg=nperseg,noverlap=noverlap,detrend='constant',scaling='density')
        _,p12=csd(x[0],x[1],fs=500,window='hann',nperseg=nperseg,noverlap=noverlap,detrend='constant',scaling='density')
        out += [p11.astype('float32'),p22.astype('float32'),p12.real.astype('float32'),p12.imag.astype('float32'),f.astype('float32')]
    return s,out

def main():
    z=np.load(os.path.join(R,'v8_cont_obs_all.npz'),allow_pickle=True); ok=z['ok'].astype(bool)
    subs=[str(x) for x in z['subjects']]; idx=np.where(ok)[0]
    todo=[subs[i] for i in idx]
    # simple resume: check existing partial
    out_path=os.path.join(R,'v13_cont_cross_psd.npz')
    res=[]
    with ProcessPoolExecutor(max_workers=8) as ex:
        for k,r in enumerate(ex.map(one,todo,chunksize=4)):
            res.append(r)
            if (k+1)%50==0: print('done',k+1,flush=True)
    res=[r for r in res if r[1] is not None]
    subs2=[r[0] for r in res]
    # infer lengths
    f4=res[0][1][4]; f16=res[0][1][9]
    arr={}
    for name,off in [('4',0),('16',5)]:
        arr[f'p11_{name}']=np.stack([r[1][off] for r in res]).astype('float32')
        arr[f'p22_{name}']=np.stack([r[1][off+1] for r in res]).astype('float32')
        arr[f'p12r_{name}']=np.stack([r[1][off+2] for r in res]).astype('float32')
        arr[f'p12i_{name}']=np.stack([r[1][off+3] for r in res]).astype('float32')
        arr[f'freq_{name}']=np.array(res[0][1][off+4])
    np.savez_compressed(out_path, subjects=np.array(subs2), **arr)
    print('saved',out_path,len(subs2))

if __name__=='__main__': main()
