# -*- coding: utf-8 -*-
"""v18b audited: overlap-filtered (n_available>=2n) duration bootstrap; corrected relative gain 1-MSE_S/MSE_P."""
import os,sys
import numpy as np,pandas as pd
HERE=os.path.dirname(os.path.abspath(__file__)); ROOT=os.path.dirname(HERE); R=os.environ.get("EEG_RESULTS_DIR", os.path.join(ROOT, "results") if os.path.isdir(os.path.join(ROOT, "results")) else (os.path.join(os.path.dirname(ROOT), "results") if os.path.isdir(os.path.join(os.path.dirname(ROOT), "results")) else os.path.join(ROOT, "04_results")))

def main():
    raw=pd.read_csv(os.path.join(R,'V19_DURATION_FILTERED_RAW.csv'))
    raw=raw[raw.valid_2n].copy(); rows=[]
    rng=np.random.default_rng(20261740)
    for analysis,Ycol in [('A_fixed_target','Y_fixed'),('B_matched','Y_n')]:
        for (ds,ch,n),g in raw.groupby(['dataset','channel','n_epochs']):
            P=g.P_n.to_numpy(); Y=g[Ycol].to_numpy(); S=g.S_n.to_numpy(); V=g.V_n.to_numpy(); K=g.K.iloc[0]
            Bi=(P-S)**2-V/K; Ci=(Y-S)*(P-S)-V/K; Li=(Y-S)**2-V/K; Di=(Y-P)**2
            B,C,L,D=Bi.mean(),Ci.mean(),Li.mean(),Di.mean(); lam=C/B if B>0 else np.nan
            G=(C*C)/(B*L) if B*L>0 else np.nan
            nsub=len(g); bs=[]; bg=[]; bd=[]; bsv=[]; bts=[]
            for b in range(1000):
                idx=rng.integers(0,nsub,nsub)
                bb=Bi[idx].mean(); cc=Ci[idx].mean(); ll=Li[idx].mean(); dd=Di[idx].mean()
                bs.append(cc/bb if bb>0 else np.nan); bg.append(cc*cc/(bb*ll) if bb*ll>0 else np.nan)
                bsv.append(1-ll/dd if dd>0 else np.nan); bts.append(1-dd/ll if ll>0 else np.nan)
            rows.append(dict(analysis=analysis,dataset=ds,channel=ch,n_epochs=int(n),duration_s=4*int(n),n_participants=nsub,K=K,
                B=B,C=C,V=V.mean(),lambda_inf=lam,lambda_ci_lo=np.nanpercentile(bs,2.5),lambda_ci_hi=np.nanpercentile(bs,97.5),
                G_inf=G,G_ci_lo=np.nanpercentile(bg,2.5),G_ci_hi=np.nanpercentile(bg,97.5),
                L_inf=L,direct_phase_mse=D,surrogate_mse=L,
                spectral_vs_direct_gain=1-L/D if D>0 else np.nan,spectral_vs_direct_gain_lo=np.nanpercentile(bsv,2.5),spectral_vs_direct_gain_hi=np.nanpercentile(bsv,97.5),
                restoring_original_gain=1-D/L if L>0 else np.nan,restoring_original_gain_lo=np.nanpercentile(bts,2.5),restoring_original_gain_hi=np.nanpercentile(bts,97.5)))
    out=pd.DataFrame(rows); out.to_csv(os.path.join(R,'DURATION_SCALING_RESULTS.csv'),index=False)
    g=out[['analysis','dataset','channel','n_epochs','duration_s','n_participants','lambda_inf','lambda_ci_lo','lambda_ci_hi','G_inf','G_ci_lo','G_ci_hi','spectral_vs_direct_gain','spectral_vs_direct_gain_lo','spectral_vs_direct_gain_hi']]
    g.to_csv(os.path.join(R,'PHASE_SPECIFIC_GAIN_BY_DURATION.csv'),index=False)
    print(out[['analysis','dataset','channel','n_epochs','lambda_inf','G_inf','spectral_vs_direct_gain']].round(3).to_string(index=False))
if __name__=='__main__': main()
