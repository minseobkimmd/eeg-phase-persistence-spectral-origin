# -*- coding: utf-8 -*-
"""v26 all-subject 4-s external transfer for analytic replacement (575+608=1183)."""
import os,sys
import numpy as np,pandas as pd
HERE=os.path.dirname(os.path.abspath(__file__)); ROOT=os.path.dirname(HERE); R=os.environ.get("EEG_RESULTS_DIR", os.path.join(ROOT, "results") if os.path.isdir(os.path.join(ROOT, "results")) else (os.path.join(os.path.dirname(ROOT), "results") if os.path.isdir(os.path.join(os.path.dirname(ROOT), "results")) else os.path.join(ROOT, "04_results")))
sys.path.insert(0,HERE); _CODE_DIR = os.path.join(ROOT, "code") if os.path.isdir(os.path.join(ROOT, "code")) else os.path.join(os.path.dirname(ROOT), "code"); sys.path.insert(0, _CODE_DIR)
from v24_analytic_replacement import pivot, eval_transfer

def main():
    raw=pd.read_csv(os.path.join(R,'ANALYTIC_DURATION_RAW.csv')); raw=raw[raw.valid_2n].copy()
    conds=[]; rows=[]
    for tr_ds,te_ds in [('tdbrain','dortmund'),('dortmund','tdbrain')]:
        tr=pivot(raw,tr_ds,1); te=pivot(raw,te_ds,1); l,q,pr=eval_transfer(tr,te,models=('P','S','A','AP','AS')); conds.append((tr,te))
        rows.append(dict(train=tr_ds,test=te_ds,n_train=len(tr),n_test=len(te),Q2_P=q['P'],Q2_S=q['S'],Q2_A=q['A'],Q2_AP=q['AP'],Q2_AS=q['AS'],
            gain_P_to_S=1-l['S'].mean()/l['P'].mean(),gain_P_to_A=1-l['A'].mean()/l['P'].mean(),gain_S_to_A=1-l['A'].mean()/l['S'].mean(),
            gain_A_to_AP=1-l['AP'].mean()/l['A'].mean(),gain_A_to_AS=1-l['AS'].mean()/l['A'].mean()))
    df=pd.DataFrame(rows); rng=np.random.default_rng(20262600); B=5000; bs=[];ba=[];bsa=[];bap=[];bas=[]
    for b in range(B):
        # cohorts: tdbrain 575, dortmund 608
        it=rng.integers(0,575,575); idd=rng.integers(0,608,608); im={'tdbrain':it,'dortmund':idd}
        gs=[];ga=[];gsa=[];gap=[];gas=[]
        for (tr_ds,te_ds) in [('tdbrain','dortmund'),('dortmund','tdbrain')]:
            tr=pivot(raw[raw.valid_2n],tr_ds,1).iloc[im[tr_ds]]; te=pivot(raw[raw.valid_2n],te_ds,1).iloc[im[te_ds]]
            l,q,pr=eval_transfer(tr,te,models=('P','S','A','AP','AS'))
            gs.append(1-l['S'].mean()/l['P'].mean()); ga.append(1-l['A'].mean()/l['P'].mean()); gsa.append(1-l['A'].mean()/l['S'].mean()); gap.append(1-l['AP'].mean()/l['A'].mean()); gas.append(1-l['AS'].mean()/l['A'].mean())
        bs.append(np.mean(gs)); ba.append(np.mean(ga)); bsa.append(np.mean(gsa)); bap.append(np.mean(gap)); bas.append(np.mean(gas))
    summ=pd.DataFrame([dict(metric='P_to_S',point=df.gain_P_to_S.mean(),ci_lo=np.percentile(bs,2.5),ci_hi=np.percentile(bs,97.5)),
        dict(metric='P_to_A',point=df.gain_P_to_A.mean(),ci_lo=np.percentile(ba,2.5),ci_hi=np.percentile(ba,97.5)),
        dict(metric='S_to_A',point=df.gain_S_to_A.mean(),ci_lo=np.percentile(bsa,2.5),ci_hi=np.percentile(bsa,97.5)),
        dict(metric='A_to_AP',point=df.gain_A_to_AP.mean(),ci_lo=np.percentile(bap,2.5),ci_hi=np.percentile(bap,97.5)),
        dict(metric='A_to_AS',point=df.gain_A_to_AS.mean(),ci_lo=np.percentile(bas,2.5),ci_hi=np.percentile(bas,97.5))])
    df.to_csv(os.path.join(R,'ANALYTIC_4S_ALL_SUBJECTS.csv'),index=False)
    summ.to_csv(os.path.join(R,'ANALYTIC_4S_ALL_SUMMARY.csv'),index=False)
    print(df.round(4).to_string(index=False)); print(summ.assign(point=100*summ.point,ci_lo=100*summ.ci_lo,ci_hi=100*summ.ci_hi).round(4).to_string(index=False))
if __name__=='__main__': main()
