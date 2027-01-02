# -*- coding: utf-8 -*-
"""Unit tests for corrected v13 factorial Gaussian generator."""
import os,sys,json
import numpy as np
from scipy.signal import welch,csd
HERE=os.path.dirname(os.path.abspath(__file__)); ROOT=os.path.dirname(HERE); R=os.environ.get("EEG_RESULTS_DIR", os.path.join(ROOT, "results") if os.path.isdir(os.path.join(ROOT, "results")) else (os.path.join(os.path.dirname(ROOT), "results") if os.path.isdir(os.path.join(os.path.dirname(ROOT), "results")) else os.path.join(ROOT, "04_results")))
sys.path.insert(0,HERE); _CODE_DIR = os.path.join(ROOT, "code") if os.path.isdir(os.path.join(ROOT, "code")) else os.path.join(os.path.dirname(ROOT), "code"); sys.path.insert(0, _CODE_DIR)
from v13_factorial_gauss import gen_pair,FS,T
sys.path.insert(0,os.path.join(ROOT,'..')) if False else None
from pacf_core_v7 import FS as FS2
fr=np.fft.rfftfreq(T,1.0/FS)

def gaussian_psd(f0,bw,amp=1.0,floor=1e-5):
    return floor+amp*np.exp(-0.5*((fr-f0)/bw)**2)

def peak_measures(x):
    f,p=welch(x,fs=FS,window='hann',nperseg=2000,noverlap=0,detrend='constant',scaling='density')
    m=(f>=7.5)&(f<=13.0); pk=float(f[m][np.argmax(p[m])])
    frac=float(p[m].sum()/p[(f>=0.5)&(f<=45)].sum())
    return pk,frac

def run():
    res={}
    # 1. 10 Hz single peak
    p=gaussian_psd(10.0,0.5); zeros=np.zeros_like(p)
    x=gen_pair(p,p.copy(),zeros,zeros.copy(),'I',np.random.default_rng(1))
    pk,frac=peak_measures(x[0]); res['single_10Hz_peak']=float(pk); res['single_10Hz_alpha_fraction']=float(frac)
    # 2. two peaks 8/12
    p2=gaussian_psd(8.0,0.35)+gaussian_psd(12.0,0.35)
    x=gen_pair(p2,p2.copy(),zeros,zeros.copy(),'I',np.random.default_rng(2))
    f,pp=welch(x[0],fs=FS,window='hann',nperseg=2000,noverlap=0,scaling='density')
    m=(f>=7.5)&(f<=13); cand=f[m][np.argsort(pp[m])[-5:]]; res['two_peaks_detected_near']={'8':float(np.min(np.abs(cand-8))),'12':float(np.min(np.abs(cand-12)))}
    # 3. per-subject different peaks
    pks=[]
    for k,f0 in enumerate([8.0,10.0,12.0]):
        p=gaussian_psd(f0,0.5); x=gen_pair(p,p.copy(),zeros,zeros.copy(),'I',np.random.default_rng(10+k)); pks.append(peak_measures(x[0])[0])
    res['per_subject_peaks']=pks
    # 4. independent channel coherence
    cohs=[]
    for b in range(20):
        p=gaussian_psd(10.0,0.5); x=gen_pair(p,p.copy(),zeros,zeros.copy(),'I',np.random.default_rng(100+b))
        f,c=csd(x[0],x[1],fs=FS,window='hann',nperseg=2000,noverlap=0,scaling='density'); _,p11=welch(x[0],fs=FS,window='hann',nperseg=2000,noverlap=0); _,p22=welch(x[1],fs=FS,window='hann',nperseg=2000,noverlap=0)
        m=(f>=7.5)&(f<=13); cohs.append(float(np.mean(np.abs(c[m])**2/(p11[m]*p22[m]))))
    res['independent_mean_alpha_coherence']=float(np.mean(cohs))
    # 5. known coherence 0.5
    cohs2=[]
    for b in range(20):
        p=gaussian_psd(10.0,0.5); p11=p; p22=p; re=0.5*p; im=0.0*p
        x=gen_pair(p11,p22,re.copy(),im.copy(),'C',np.random.default_rng(200+b))
        f,c=csd(x[0],x[1],fs=FS,window='hann',nperseg=2000,noverlap=0,scaling='density'); _,p1=welch(x[0],fs=FS,window='hann',nperseg=2000,noverlap=0); _,p2=welch(x[1],fs=FS,window='hann',nperseg=2000,noverlap=0)
        m=(f>=7.5)&(f<=13); cohs2.append(float(np.mean(np.abs(c[m])**2/(p1[m]*p2[m]))))
    res['cross_known_coherence_0.5_observed_squared']=float(np.mean(cohs2))
    # checks
    ok=(abs(res['single_10Hz_peak']-10)<=0.5 and res['single_10Hz_alpha_fraction']>0.8 and max(pks)-min(pks)>2 and res['independent_mean_alpha_coherence']<0.25 and abs(res['cross_known_coherence_0.5_observed_squared']-0.25)<0.2)
    res['all_unit_tests_pass']=bool(ok)
    print(json.dumps(res,indent=2))
    json.dump(res,open(os.path.join(R,'v13_gaussian_unit_tests.json'),'w'),indent=2)
    return res
if __name__=='__main__': run()
