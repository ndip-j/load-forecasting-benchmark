import numpy as np,pandas as pd
from pathlib import Path
ROOT=Path(__file__).resolve().parent
P=ROOT.parent/'paper1_final_results'; O=ROOT/'outputs'; O.mkdir(exist_ok=True)
runs=pd.read_csv(P/'neural_runs.csv'); bench=pd.read_csv(P/'benchmark_results.csv');peak=pd.read_csv(P/'peak_metrics.csv');ramp=pd.read_csv(P/'ramp_metrics.csv')
metrics=['MAE','RMSE','MAPE_pct','sMAPE_pct','Bias_kW','R2']
sumry=runs.groupby('Model')[metrics].agg(['mean','std']);sumry.columns=['_'.join(x) for x in sumry.columns];sumry=sumry.reset_index();sumry.to_csv(O/'neural_seed_summary.csv',index=False)
bench.to_csv(O/'benchmark_summary.csv',index=False)
# One row per model, metric and test subset: mean and sample SD across three seeds.
for name,source in [('peak',peak),('ramp',ramp)]:
 d=source.copy();d['Model']=d.Run.str.replace(r'_seed(?:42|123|456|fixed)$','',regex=True)
 g=d.groupby(['Model','Subset'],as_index=False).agg(N=('N','first'),**{m+'_mean':(m,'mean') for m in metrics},**{m+'_sd':(m,'std') for m in metrics})
 g.to_csv(O/(name+'_summary.csv'),index=False)
# Verify common rows, timestamps, and actual load.
files=sorted((P/'predictions').glob('*.csv')); pred={f.stem:pd.read_csv(f) for f in files}
ref=next(iter(pred.values())); assert len(ref)==4383
for name,d in pred.items():
 assert np.array_equal(ref['row'],d['row']) and np.array_equal(ref['timestamp'],d['timestamp']) and np.allclose(ref.actual_kw,d.actual_kw),name
print('Alignment checked:',len(files),'prediction files,',len(ref),'common test hours')
# Pre-specified comparisons. For neural models use mean of 3 seed predictions;
# this is an explicit ensemble diagnostic, not a single-seed or mean-seed RMSE.
series={}
for name in ['E','H24','H24W','HC','F','GRU_F']:
 series[name]=np.mean([pred[f'{name}_seed{s}'].predicted_kw.to_numpy() for s in [42,123,456]],axis=0)
for name in ['LightGBM','Ridge','Persistence','Seasonal_24h','Seasonal_168h']:
 series[name]=pred[name+'_seedfixed'].predicted_kw.to_numpy()
y=ref.actual_kw.to_numpy();n=len(y)
pairs=[('E','F'),('H24','H24W'),('H24W','HC'),('HC','F'),('F','GRU_F'),('GRU_F','LightGBM'),('E','LightGBM')]
# Circular moving-block bootstrap. Common resampled indices preserve paired differences.
rng=np.random.default_rng(20260928);B=2000;block=24;nb=int(np.ceil(n/block)); offsets=np.arange(block)
indices=np.empty((B,n),dtype=np.int32)
for j in range(B):
 starts=rng.integers(0,n,size=nb);indices[j]=((starts[:,None]+offsets[None,:])%n).reshape(-1)[:n]
rows=[]
for a,b in pairs:
 ea=series[a]-y;eb=series[b]-y
 for metric in ['MAE','RMSE']:
  if metric=='MAE':
   observed=np.mean(np.abs(ea))-np.mean(np.abs(eb))
   bootstrap=np.mean(np.abs(ea)[indices],axis=1)-np.mean(np.abs(eb)[indices],axis=1)
  else:
   observed=np.sqrt(np.mean(ea**2))-np.sqrt(np.mean(eb**2))
   bootstrap=np.sqrt(np.mean(ea[indices]**2,axis=1))-np.sqrt(np.mean(eb[indices]**2,axis=1))
  low,high=np.percentile(bootstrap,[2.5,97.5]);rows.append(dict(A=a,B=b,metric=metric,A_minus_B_kW=observed,CI_low_kW=low,CI_high_kW=high,block_hours=block,bootstrap_replicates=B,comparison_type='three-seed mean-prediction ensemble' if a in ['E','H24','H24W','HC','F','GRU_F'] or b in ['E','H24','H24W','HC','F','GRU_F'] else 'fixed model'))
bs=pd.DataFrame(rows);bs.to_csv(O/'paired_block_bootstrap_exploratory.csv',index=False)
# Separate seed-level paired errors to prevent ensemble interpretation as typical run.
rows=[]
for a,b in pairs:
 for seed in [42,123,456]:
  pa=pred[f'{a}_seed{seed}'].predicted_kw.to_numpy() if a in ['E','H24','H24W','HC','F','GRU_F'] else series[a]
  pb=pred[f'{b}_seed{seed}'].predicted_kw.to_numpy() if b in ['E','H24','H24W','HC','F','GRU_F'] else series[b]
  rows.append(dict(A=a,B=b,seed=seed,delta_MAE_kW=np.mean(abs(pa-y))-np.mean(abs(pb-y)),delta_RMSE_kW=np.sqrt(np.mean((pa-y)**2))-np.sqrt(np.mean((pb-y)**2))))
pd.DataFrame(rows).to_csv(O/'paired_seed_differences.csv',index=False)
# Underprediction on training-defined peaks (using same masks as supplied peak_metrics by N).
# Threshold values taken from notebook printed output, avoid re-deriving from test distribution.
# Identify test peak masks via quantile cut? exact thresholds from notebook print; use printed training values.
for q,cut in [('p90',122185.92491307654),('p95',130023.26163078021)]:
 mask=y>=cut;rs=[]
 for name,pr in series.items():
  err=pr[mask]-y[mask]
  rs.append(dict(model=name,threshold=q,n=int(mask.sum()),underforecast_fraction=float(np.mean(err<0)),mean_underforecast_kW=float(np.mean(-err[err<0])) if (err<0).any() else 0,bias_kW=float(np.mean(err)),MAE_kW=float(np.mean(abs(err)))))
 pd.DataFrame(rs).to_csv(O/f'{q}_underforecast_ensemble_diagnostic.csv',index=False)
print('Summary:')
print(sumry[['Model','RMSE_mean','RMSE_std','MAE_mean']].round(1).to_string(index=False))
print('Peak p95 selected:')
p95=pd.read_csv(O/'peak_summary.csv');print(p95[(p95.Subset.str.contains('p95')) & p95.Model.isin(['E','F','GRU_F','LightGBM'])][['Model','N','MAE_mean','RMSE_mean','Bias_kW_mean']].round(1).to_string(index=False))
print('Bootstrap exploratory:');print(bs[bs.metric=='RMSE'][['A','B','A_minus_B_kW','CI_low_kW','CI_high_kW']].round(1).to_string(index=False))
print('Outputs:',len(list(O.glob('*.csv'))))
