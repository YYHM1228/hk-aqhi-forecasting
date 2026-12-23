"""Independent checks for the report. Keep original models and tables intact.
Run after train_models.py, train_gru.py, train_sequence_models.py and compare_all_models.py.
"""
from pathlib import Path
import numpy as np
import pandas as pd
from train_models import (load_features, chronological_splits, add_simple_baselines,
    historical_mean_predictions, HORIZONS, make_gradient_boosting, make_ridge, make_logistic,
    make_gradient_boosting_classifier, CATEGORICAL_FEATURES, FEATURE_SETS, regression_metrics,
    best_f1_threshold, classification_metrics)
from bootstrap_spatial_gain import (bootstrap_blocks, day_block_statistics,
    confidence_interval, RANDOM_SEED, BLOCK_LENGTHS)

ROOT = Path(__file__).resolve().parents[1]
OUT = ROOT / "report" / "checks"
TABLE = ROOT / "results" / "tables"
PRED = ROOT / "results" / "predictions"

def check():
    OUT.mkdir(parents=True, exist_ok=True)
    rng = np.random.default_rng(RANDOM_SEED)
    panel = add_simple_baselines(load_features())
    train, val, test = chronological_splits(panel)
    bounds, regression, boot, thresholds = [], [], [], []
    for h in HORIZONS:
        y = f"target_{h}"
        blocks = []
        for name, data in zip(["train","validation","test"], [train,val,test]):
            valid = data[y].notna()
            beyond = data.timestamp + pd.Timedelta(hours=h) > data.timestamp.max()
            # A common last origin for all horizons matches the sequence model window.
            use = valid & (data.timestamp + pd.Timedelta(hours=24) <= data.timestamp.max())
            if name == "train":
                use &= data.timestamp >= data.timestamp.min() + pd.Timedelta(hours=23)
            bounds.append(dict(period=name,h=h,n_original=valid.sum(),
                               across_boundary=(valid & beyond).sum(),n_strict=use.sum()))
            b = data.loc[use]
            assert (b.timestamp+pd.Timedelta(hours=h)).max() <= data.timestamp.max()
            blocks.append(b)
        tr, va, te = blocks
        pd.DataFrame(bounds).to_csv(OUT/"boundary_counts.csv",index=False)
        print(bounds[-3:], flush=True)
        predictions = {}
        for label, data in [('validation',va),('test',te)]:
            for name, pred in [('Persistence',data.aqhi),('Seasonal',data[f'seasonal_naive_{h}']),
                               ('History',historical_mean_predictions(tr,data,h))]:
                regression.append(dict(h=h,period=label,method=name,**regression_metrics(data[y],pred)))
            for name in ['GRU','LSTM','TCN']:
                row = pd.read_csv(TABLE/f'{name.lower()}_{label}_metrics.csv').query('horizon_hours==@h').iloc[0]
                assert row.observations == len(data)
                regression.append(dict(h=h,period=label,method=name,observations=len(data),mae=row.mae,rmse=row.rmse))
        for kind, nums in FEATURE_SETS.items():
            x = nums + CATEGORICAL_FEATURES
            for name, make in [('Ridge',make_ridge),('HGB',make_gradient_boosting)]:
                model = make(nums).fit(tr[x],tr[y])
                for label, data in [('validation',va),('test',te)]:
                    pred = pd.Series(model.predict(data[x]),index=data.index)
                    regression.append(dict(h=h,period=label,method=name+'_'+kind,
                                           **regression_metrics(data[y],pred)))
                    if name == 'HGB' and label=='test':
                        predictions[kind] = (pred-data[y]).abs()
                print(h,kind,name,regression[-1]['mae'],flush=True)
            if h == 24:
                for name, make in [('Logistic',make_logistic),('HGB',make_gradient_boosting_classifier)]:
                    model = make(nums).fit(tr[x],tr[y].ge(7).astype(int))
                    vp = model.predict_proba(va[x])[:,1]
                    cutoff = best_f1_threshold(va[y],vp)
                    for label, data, p in [('validation', va, vp),('test',te, model.predict_proba(te[x])[:,1])]:
                        thresholds.append(dict(period=label,method=name+'_'+kind,
                                               **classification_metrics(data[y],p,cutoff)))
        if h==24:
            for label, data in [('validation',va),('test',te)]:
                thresholds.append(dict(period=label,method='Persistence',
                                  **classification_metrics(data[y],data.aqhi.ge(7).astype(float).to_numpy())))
            pd.DataFrame(thresholds).to_csv(OUT/'strict_classification.csv',index=False)
        paired=pd.DataFrame(dict(target_date=(te.timestamp+pd.Timedelta(hours=h)).dt.date,
                                 absolute_error_target_only=predictions['target_only'],
                                 absolute_error_spatial=predictions['spatial']))
        for d in BLOCK_LENGTHS:
            samples = bootstrap_blocks(day_block_statistics(paired,d),rng)
            lo,hi=confidence_interval(samples['relative_reduction'])
            boot.append(dict(h=h,days=d,reduction=1-predictions['spatial'].mean()/predictions['target_only'].mean(),
                             lower=lo,upper=hi))
        pd.DataFrame(boot).to_csv(OUT/'strict_bootstrap.csv',index=False)
        pd.DataFrame(regression).to_csv(OUT/'strict_regression.csv',index=False)

if __name__ == '__main__':
    check()

