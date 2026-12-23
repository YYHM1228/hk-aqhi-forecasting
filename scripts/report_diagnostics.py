"""Recalculate report diagnostics from the original panel and prediction files."""
import pandas as pd
import numpy as np
from pathlib import Path
from sklearn.metrics import average_precision_score, roc_auc_score
from bootstrap_spatial_gain import bootstrap_blocks, day_block_statistics, confidence_interval, RANDOM_SEED

ROOT=Path(__file__).resolve().parents[1]
OUT=ROOT/'report'/'checks'
OUT.mkdir(exist_ok=True,parents=True)
DATA=ROOT/'data'/'processed'
PREDS=ROOT/'results'/'predictions'
panel=pd.read_csv(DATA/'aqhi_hourly_long.csv.gz',parse_dates=['timestamp'])
wide=panel.pivot(index='timestamp',columns='station',values='aqhi')
present=panel.dropna(subset=['aqhi'])
present=present.assign(high=present.aqhi>=7)
print('Observed and high',len(present),present.high.sum())
print('Densities',present.aqhi.value_counts().sort_index())
print('Levels',present.groupby('station_type').aqhi.mean())
st=present.groupby(['station','station_type']).agg(freq=('high','mean'),avg=('aqhi','mean')).sort_values('freq')
print(st)
st.to_csv(OUT/'station_observed.csv')
corr=wide.corr().to_numpy()[np.triu_indices(18,k=1)]
print('correlations',corr.min(),corr.mean(),corr.max())
dh=present.groupby(['hour','station_type']).aqhi.mean().unstack()
dh.to_csv(OUT/'hours.csv')
print('hour extrema',present.groupby('hour').aqhi.mean().agg(['idxmin','min','idxmax','max']))
print('station hour counts',panel.groupby(panel.timestamp.dt.year).aqhi.agg(['count','size']))
print('missing',panel.loc[panel.source_file.isna(),'timestamp'].agg(['min','max']))
occ=panel.groupby('station',sort=False).aqhi
summary=[]
for h in [1,3,6,12,24]:
    y=occ.shift(-h)
    ok=panel.aqhi.notna()&y.notna()&(panel.timestamp.dt.year<2024)&((panel.timestamp+pd.Timedelta(hours=h)).dt.year<2024)
    summary.append([h,ok.sum(),(panel.aqhi[ok]==y[ok]).mean(),(panel.aqhi[ok]-y[ok]).abs().mean()])
print('train data',summary)
pd.DataFrame(summary,columns=['h','n','unchanged','mae']).to_csv(OUT/'transitions.csv',index=False)
pr=pd.read_csv(PREDS/'final_selected_test_predictions.csv.gz',parse_dates=['timestamp','target_timestamp'],low_memory=False)
pr=pr.merge(panel[['timestamp','station','aqhi']],on=['timestamp','station'],how='left',validate='many_to_one')
pr['perr']=(pr.aqhi-pr.actual_aqhi).abs()
pr['err']=(pr.predicted_aqhi-pr.actual_aqhi).abs()
pr['bias']=pr.predicted_aqhi-pr.actual_aqhi
pr['season']=((pr.target_timestamp.dt.month%12)//3).map({0:'Winter',1:'Spring',2:'Summer',3:'Autumn'})
pr['high']=pr.actual_aqhi.ge(7)
match=pr.dropna(subset=['perr','err'])
maes=match.groupby('horizon_hours').agg(n=('station','size'),mae=('err','mean'),baseline=('perr','mean'))
maes['gain']=1-maes.mae/maes.baseline
maes.to_csv(OUT/'paired.csv')
print(maes)
boot=[]
rng=np.random.default_rng(RANDOM_SEED)
for h,sub in match.groupby('horizon_hours'):
    pairs=pd.DataFrame(dict(target_date=sub.target_timestamp.dt.date,
                           absolute_error_target_only=sub.perr,absolute_error_spatial=sub.err))
    for d in [1,3]:
        blocks=day_block_statistics(pairs,d)
        samples=bootstrap_blocks(blocks,rng)
        lo,hi=confidence_interval(samples['relative_reduction'])
        boot.append([h,d,maes.loc[h,'gain'],lo,hi])
boot=pd.DataFrame(boot,columns=['h','days','gain','lower','upper'])
boot.to_csv(OUT/'paired_bootstrap.csv',index=False)
print(boot)
high=pr.query('horizon_hours==24')
print('tail share of absolute error',high.loc[high.high,'err'].sum()/high.err.sum())
g=match.groupby(['horizon_hours','season']).agg(n=('station','size'),mae=('err','mean'),baseline=('perr','mean'))
g.to_csv(OUT/'season.csv')
print(g)
m=pr.groupby(['horizon_hours','high']).agg(n=('station','size'),mae=('err','mean'),bias=('bias','mean'))
m.to_csv(OUT/'tail.csv')
print(m)
ep=pr.loc[pr.target_timestamp.between('2025-04-12','2025-04-17') & pr.horizon_hours.isin([6,12,24])]
ep=ep.groupby(['target_timestamp','horizon_hours']).agg(actual=('actual_aqhi','mean'),pred=('predicted_aqhi','mean'),n=('station','size')).reset_index()
ep.to_csv(OUT/'episode.csv',index=False)
print(ep.nlargest(4,'actual'))
cls=pd.read_csv(PREDS/'test_high_risk_probabilities.csv.gz',parse_dates=['timestamp'])
cls=cls.merge(panel[['timestamp','station','aqhi']],on=['station','timestamp'],how='left',validate='one_to_one')
cls=cls.dropna(subset=['aqhi'])
rows=[]
for m,score in [('binary',(cls.aqhi>=7).astype(int)),('ordinal',cls.aqhi),('HGB',cls.high_risk_probability)]:
    target=cls.high_risk_label
    rows.append([m,len(cls),target.sum(),roc_auc_score(target,score),average_precision_score(target,score)])
print(rows)
pd.DataFrame(rows,columns=['score','n','events','auroc','ap']).to_csv(OUT/'rank.csv',index=False)
alert=pd.crosstab([cls.aqhi.ge(7),cls.high_risk_label],cls.predicted_high_risk)
alert.to_csv(OUT/'alerts_by_origin.csv')
print(alert)

