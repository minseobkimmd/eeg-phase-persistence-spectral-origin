# -*- coding: utf-8 -*-
"""v13 replacement hypothesis: direct phase vs spectral prediction (existing canonical OOF)."""
import os,sys,json
import numpy as np,pandas as pd
HERE=os.path.dirname(os.path.abspath(__file__)); ROOT=os.path.dirname(HERE); R=os.environ.get("EEG_RESULTS_DIR", os.path.join(ROOT, "results") if os.path.isdir(os.path.join(ROOT, "results")) else (os.path.join(os.path.dirname(ROOT), "results") if os.path.isdir(os.path.join(os.path.dirname(ROOT), "results")) else os.path.join(ROOT, "04_results")))

def ccc(x,y):
    mx,my=x.mean(),y.mean(); vx,vy=x.var(),y.var(); cov=np.mean((x-mx)*(y-my))
    return 2*cov/(vx+vy+(mx-my)**2)

def q2(y,yh,y0):
    return float(1-np.sum((y-yh)**2)/np.sum((y-y0)**2))

def boot_metrics(df, predS, predP, B=2000, seed=20261610):
    y=df.TB.to_numpy(); s=df[predS].to_numpy(); p=df[predP].to_numpy(); y0=df.pred_R0.to_numpy()
    qs=q2(y,s,y0); qp=q2(y,p,y0); d=qs-qp
    rng=np.random.default_rng(seed); boots=[]; ratios=[]
    n=len(y)
    for b in range(B):
        idx=rng.integers(0,n,n); yb=y[idx]; sb=s[idx]; pb=p[idx]; y0b=y0[idx]
        boots.append(q2(yb,sb,y0b)-q2(yb,pb,y0b)); ratios.append(np.mean((yb-sb)**2)/np.mean((yb-pb)**2))
    return dict(delta_Q2_S_minus_P=d, delta_ci_lo=float(np.percentile(boots,2.5)), delta_ci_hi=float(np.percentile(boots,97.5)),
        mse_S=float(np.mean((y-s)**2)), mse_P=float(np.mean((y-p)**2)), mae_S=float(np.mean(np.abs(y-s))), mae_P=float(np.mean(np.abs(y-p))),
        ratio_mse_S_over_P=float(np.mean((y-s)**2)/np.mean((y-p)**2)), ratio_ci_lo=float(np.percentile(ratios,2.5)), ratio_ci_hi=float(np.percentile(ratios,97.5)),
        ccc_S=float(ccc(y,s)), ccc_P=float(ccc(y,p)), Q2_S=qs, Q2_P=qp, delta_min=max(0.0,-float(np.percentile(boots,2.5))))

def main():
    o=pd.read_csv(os.path.join(R,'v12_1_oof_predictions.csv'))
    rows=[]; ni=[]
    for cond in ['tdbrain_4s','dortmund_4s','continuous_S88','continuous_S4']:
        d=o[(o.condition==cond)&(o.target=='C1')].copy()
        # analytic spectral prediction is GA (parameter-free); calibrated spectral is pred_RS; direct phase raw is TA; calibrated direct is pred_R2
        specs=[('analytic_PSD','GA','TA'),('calibrated_PSD','pred_RS','TA'),('calibrated_PSD_vs_calibrated_phase','pred_RS','pred_R2'),('analytic_PSD_vs_calibrated_phase','GA','pred_R2')]
        for name,S,P in specs:
            m=boot_metrics(d,S,P)
            rows.append(dict(condition=cond,target='C1',comparison=name,S_model=S,P_model=P,n=len(d),**m))
            ni.append(dict(condition=cond,target='C1',comparison=name,n=len(d),delta_Q2_S_minus_P=m['delta_Q2_S_minus_P'],delta_ci=[m['delta_ci_lo'],m['delta_ci_hi']],delta_min=m['delta_min'],delta_0_01_ok=m['delta_ci_lo']>-0.01,delta_0_025_ok=m['delta_ci_lo']>-0.025,delta_0_05_ok=m['delta_ci_lo']>-0.05,ratio_mse=m['ratio_mse_S_over_P']))
        # individual model Q2 summaries
        for label,col in [('analytic_PSD','GA'),('calibrated_PSD','pred_RS'),('direct_phase_raw','TA'),('direct_phase_calibrated','pred_R2'),('combined_spectral_phase','pred_RSP')]:
            yh=d[col].to_numpy(); y=d.TB.to_numpy(); y0=d.pred_R0.to_numpy()
            rows.append(dict(condition=cond,target='C1',comparison='single_model:'+label,S_model=col,P_model='',n=len(d),
                Q2_S=q2(y,yh,y0),Q2_P=np.nan,delta_Q2_S_minus_P=np.nan,delta_ci_lo=np.nan,delta_ci_hi=np.nan,
                mse_S=float(np.mean((y-yh)**2)),mae_S=float(np.mean(np.abs(y-yh))),ccc_S=float(ccc(y,yh)),
                mse_P=np.nan,mae_P=np.nan,ccc_P=np.nan,ratio_mse_S_over_P=np.nan,ratio_ci_lo=np.nan,ratio_ci_hi=np.nan,delta_min=np.nan))
    out=pd.DataFrame(rows); out.to_csv(os.path.join(R,'DIRECT_VS_SPECTRAL_RESULTS.csv'),index=False)
    nn=pd.DataFrame(ni); nn.to_csv(os.path.join(R,'NONINFERIORITY_RESULTS.csv'),index=False)
    print(out[out.comparison.str.startswith('single_model')].round(3).to_string(index=False))
    print('\n',nn.round(3).to_string(index=False))

if __name__=='__main__': main()
