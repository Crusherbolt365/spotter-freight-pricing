"""Fixed follow-up experiment. The original baseline files remain unchanged."""
from pathlib import Path
import sys,json,hashlib,time,importlib.metadata,os
from concurrent.futures import ThreadPoolExecutor,as_completed
import numpy as np
import pandas as pd
from catboost import CatBoostRegressor
from lightgbm import LGBMRegressor
import joblib

ROOT=Path(__file__).resolve().parent
ML=ROOT.parent
sys.path.insert(0,str(ML))
from src.model import FreightModel,CATEGORICAL
from src.train import validate_input,complete_december

PARAMS=dict(iterations=650,depth=6,learning_rate=.055,loss_function='MAE',l2_leaf_reg=8,
            random_seed=2026,thread_count=4,verbose=False,allow_writing_files=False)
BASE=['baseline','cat_recency_tau120','cat_equipment','cat_enriched','cat_quote_dollar_weight',
      'cat_dollar_target','lightgbm_l1','robust_spline']
BLENDS={'cat_lgbm_log50':('baseline','lightgbm_l1',.5),
        'lgbm_spline_log50':('lightgbm_l1','robust_spline',.5),
        'lgbm_spline_log75':('lightgbm_l1','robust_spline',.75),
        'cat_spline_log75':('baseline','robust_spline',.75)}

def metrics(y,p):
    assert len(y)==len(p) and np.isfinite(p).all() and (p>0).all()
    return dict(mae=float(np.mean(np.abs(p-y))),mape_pct=float(np.mean(np.abs((p-y)/y))*100),
                rmse=float(np.sqrt(np.mean((p-y)**2))),bias_pct=float(np.mean((p-y)/y)*100))

class Candidate:
    def __init__(self,name):self.name=name
    def prepare(self,frame):
        x=self.context.prepare(frame)
        if self.name in ('cat_enriched','lightgbm_l1','cat_dollar_target'):
            x['distance']=frame.distance.to_numpy()
            x['delta_lat']=(frame.delivery_lat-frame.pickup_lat).to_numpy()
            x['delta_lon']=(frame.delivery_lon-frame.pickup_lon).to_numpy()
            x['log_weight']=np.log(np.maximum(x.weight.to_numpy()*40000,1))
            x['quote_dollars']=(frame.distance*frame.quote_signal).to_numpy()
        if self.name=='lightgbm_l1':
            for col in CATEGORICAL:x[col]=x[col].astype(pd.CategoricalDtype(self.categories[col]))
        return x
    def fit(self,frame):
        self.context=FreightModel('quote_baseline').fit(frame)
        self.categories={col:sorted(self.context.prepare(frame)[col].unique()) for col in CATEGORICAL}
        if self.name=='baseline':self.model=FreightModel('catboost').fit(frame);return self
        if self.name=='robust_spline':self.model=FreightModel('robust_spline').fit(frame);return self
        x=self.prepare(frame);y=np.log(frame.posted_rate.to_numpy()/frame.distance.to_numpy())
        weights=None
        if self.name=='cat_recency_tau120':
            dates=pd.to_datetime(frame.date);weights=np.exp(-(dates.max()-dates).dt.days.to_numpy()/120)
        elif self.name=='cat_quote_dollar_weight':weights=(frame.distance*frame.quote_signal).to_numpy()
        if weights is not None:weights=weights/weights.mean()
        if self.name=='cat_equipment':
            self.models={}
            for equipment in sorted(frame.equipment.unique()):
                mask=(frame.equipment==equipment).to_numpy()
                self.models[equipment]=CatBoostRegressor(**PARAMS).fit(x.loc[mask],y[mask],cat_features=CATEGORICAL)
            return self
        if self.name=='lightgbm_l1':
            self.model=LGBMRegressor(objective='regression_l1',n_estimators=900,learning_rate=.04,
                 num_leaves=31,min_child_samples=50,reg_lambda=8,random_state=2026,n_jobs=4,
                 verbosity=-1,deterministic=True,force_col_wise=True)
            self.model.fit(x,y,categorical_feature=CATEGORICAL)
        else:
            if self.name=='cat_dollar_target':y=frame.posted_rate.to_numpy()/1000
            self.model=CatBoostRegressor(**PARAMS).fit(x,y,cat_features=CATEGORICAL,sample_weight=weights)
        return self
    def predict(self,frame):
        if self.name in ('baseline','robust_spline'):return self.model.predict(frame)
        x=self.prepare(frame)
        if self.name=='cat_equipment':
            p=np.empty(len(frame))
            for e in frame.equipment.unique():
                mask=(frame.equipment==e).to_numpy()
                if e not in self.models:raise ValueError('Unseen equipment: no silent fallback in research')
                p[mask]=self.models[e].predict(x.loc[mask])
        else:p=self.model.predict(x)
        return np.maximum(p*1000,.01) if self.name=='cat_dollar_target' else np.exp(np.clip(p,-3,4))*frame.distance.to_numpy()

def build(name,frame):
    if name not in BLENDS:return [Candidate(name).fit(frame)]
    a,b,_=BLENDS[name];return [Candidate(a).fit(frame),Candidate(b).fit(frame)]

def predict(name,models,frame):
    if name not in BLENDS:return models[0].predict(frame)
    weight=BLENDS[name][2]
    return np.exp(weight*np.log(models[0].predict(frame))+(1-weight)*np.log(models[1].predict(frame)))

def bootstrap(oof,winner,challengers):
    data=oof.copy();data['base_error']=np.abs(data.baseline-data.posted_rate)
    data['candidate_error']=np.abs(data[winner]-data.posted_rate)
    grouped=[]
    for _,month in data.groupby('fold'):
        daily=month.groupby('date').agg(base=('base_error','sum'),candidate=('candidate_error','sum'),n=('load_id','size'))
        grouped.append(daily.to_numpy())
    rng=np.random.default_rng(2026);gains=[]
    for _ in range(3000):
        months=[]
        for g in grouped:
            n=len(g);starts=rng.integers(0,n,size=int(np.ceil(n/7)))
            indexes=((starts[:,None]+np.arange(7))%n).ravel()[:n]
            base,candidate,count=g[indexes].sum(axis=0)
            months.append((base-candidate)/count)
        gains.append(np.mean(months))
    alpha=.05/max(challengers,1)
    return {'method':'paired month-stratified circular seven-day block bootstrap','repetitions':3000,
            'mae_reduction_dollars_ci95':np.quantile(gains,[.025,.975]).tolist(),
            'family_adjusted_mae_reduction_dollars_interval':np.quantile(gains,[alpha/2,1-alpha/2]).tolist(),
            'family_candidates':challengers,'interpretation':'Observed-period uncertainty only; not proof of future or hidden-set gain.'}

def main():
    start=time.time();protocol=json.loads((ROOT/'PROTOCOL.json').read_text())
    provenance={'protocol_sha256':hashlib.sha256((ROOT/'PROTOCOL.json').read_bytes()).hexdigest(),
       'versions':{p:importlib.metadata.version(p) for p in ['catboost','lightgbm','numpy','pandas','scikit-learn','joblib']},
       'frozen_inputs':{p.relative_to(ML).as_posix():hashlib.sha256(p.read_bytes()).hexdigest() for p in
          [ML/'src/model.py',ML/'src/train.py',ML/'data/train-test.csv',ML/'validation_predictions.csv',ML/'december_predictions.csv',ML/'output/pdf/Freight_Rate_Report.pdf']}}
    if (ROOT/'provenance.json').exists():
        prior=json.loads((ROOT/'provenance.json').read_text())
        assert prior['protocol_sha256']==provenance['protocol_sha256'],'Protocol changed after the experiment started'
        assert {k.replace('\\','/'):v for k,v in prior['frozen_inputs'].items()}==provenance['frozen_inputs'],'Frozen submission inputs changed'
    (ROOT/'provenance.json').write_text(json.dumps(provenance,indent=2))
    frame=pd.read_csv(ML/'data/train-test.csv').sort_values(['date','load_id']).reset_index(drop=True)
    validate_input(frame,True);rows=[];pieces=[]
    completed={}
    if '--fresh' not in sys.argv and (ROOT/'monthly_predictions.csv').exists() and (ROOT/'monthly_metrics.csv').exists():
        previous=pd.read_csv(ROOT/'monthly_predictions.csv');previous_metrics=pd.read_csv(ROOT/'monthly_metrics.csv')
        for month,part in previous.groupby('fold'):
            mr=previous_metrics[previous_metrics.fold==month]
            if set(mr.model)==set(BASE)|set(BLENDS) and all(c in part for c in BASE+list(BLENDS)):
                assert part.load_id.is_unique and np.isfinite(part[BASE+list(BLENDS)].to_numpy()).all()
                completed[month]=(part,mr)
    workers=max(1,min(3,(os.cpu_count() or 4)//4))
    print('EXECUTION',workers,'independent fits; four threads per tree model; completed months',sorted(completed),flush=True)
    for month in protocol['selection_folds']:
        if month in completed:
            part,mr=completed[month];pieces.append(part);rows.extend(mr.to_dict('records'))
            print('RESUMED',month,flush=True);continue
        begin=month+'-01';end=(pd.Timestamp(begin)+pd.offsets.MonthBegin(1)).strftime('%Y-%m-%d')
        fit=frame[frame.date<begin].copy();test=frame[(frame.date>=begin)&(frame.date<end)].copy()
        assert fit.date.max()<test.date.min() and len(set(fit.load_id)&set(test.load_id))==0
        output=test[['load_id','date','equipment','distance','posted_rate']].copy();output['fold']=month
        values={}
        def evaluate(name):
            t=time.time();model=Candidate(name).fit(fit);values[name]=model.predict(test)
            row={'fold':month,'model':name,'train_rows':len(fit),'test_rows':len(test),
                 'fit_seconds':time.time()-t,**metrics(test.posted_rate.to_numpy(),values[name])}
            return name,row,values[name]
        with ThreadPoolExecutor(max_workers=workers) as pool:
            futures=[pool.submit(evaluate,name) for name in BASE]
            for future in as_completed(futures):
                name,row,p=future.result();rows.append(row);output[name]=p
                pd.DataFrame(rows).to_csv(ROOT/'monthly_metrics.csv',index=False)
                print(json.dumps(row),flush=True)
        for name,(a,b,weight) in BLENDS.items():
            values[name]=np.exp(weight*np.log(values[a])+(1-weight)*np.log(values[b]))
            rows.append({'fold':month,'model':name,'train_rows':len(fit),'test_rows':len(test),'fit_seconds':0,
                         **metrics(test.posted_rate.to_numpy(),values[name])})
            output[name]=values[name]
        pieces.append(output);pd.DataFrame(rows).to_csv(ROOT/'monthly_metrics.csv',index=False)
        pd.concat(pieces).to_csv(ROOT/'monthly_predictions.csv',index=False)
    results=pd.DataFrame(rows);summary=results.groupby('model')[['mae','mape_pct','rmse']].mean().sort_values('mae')
    summary.to_csv(ROOT/'selection_summary.csv');winner=summary.index[0]
    base=results[results.model=='baseline'].set_index('fold');chosen=results[results.model==winner].set_index('fold')
    gain=1-summary.loc[winner,'mae']/summary.loc['baseline','mae'];wins=int((chosen.mae<base.mae).sum())
    max_regression=float((chosen.mae/base.mae-1).max());mape_delta=float(summary.loc[winner,'mape_pct']-summary.loc['baseline','mape_pct'])
    threshold=protocol['promotion_screen']
    qualifies=(winner!='baseline' and gain>=threshold['relative_mean_mae_gain_at_least'] and wins>=threshold['months_improved_at_least']
               and max_regression<=threshold['maximum_single_month_relative_mae_regression'] and mape_delta<=threshold['mean_mape_increase_at_most_percentage_points'])
    decision={'locked_winner':winner,'relative_mae_gain':float(gain),'months_improved':wins,
              'maximum_monthly_relative_mae_regression':max_regression,'mean_mape_delta_percentage_points':mape_delta,
              'passes_preregistered_screen':bool(qualifies),'selection_summary':summary.reset_index().to_dict('records'),
              'bootstrap':bootstrap(pd.concat(pieces),winner,len(summary)-1)}
    (ROOT/'locked_selection.json').write_text(json.dumps(decision,indent=2));print('LOCKED',json.dumps(decision),flush=True)

    comparisons=[];comparison_predictions=[]
    periods=[('June-July','2025-06-01','2025-08-01'),('August-September','2025-08-01','2025-10-01'),('October exploratory','2025-10-01','2025-11-01')]
    def compare(label,begin,end,name):
        fit=frame[frame.date<begin];test=frame[(frame.date>=begin)&(frame.date<end)]
        models=build(name,fit);p=predict(name,models,test)
        row={'period':label,'model':name,'train_rows':len(fit),'test_rows':len(test),**metrics(test.posted_rate.to_numpy(),p)}
        pred=test[['load_id','date','equipment','distance','posted_rate']].copy();pred['period']=label;pred['model']=name;pred['predicted_rate']=p
        if name=='baseline':
            old=pd.read_csv(ML/'artifacts/metrics.csv');fold={'June-July':'selection_1','August-September':'selection_2','October exploratory':'october_audit'}[label]
            original=old[(old.fold==fold)&(old.model=='catboost')].iloc[0]
            assert abs(row['mae']-original.mae)<1e-6,(row,original.mae)
        return row,pred
    with ThreadPoolExecutor(max_workers=workers) as pool:
        futures=[pool.submit(compare,label,begin,end,name) for label,begin,end in periods for name in dict.fromkeys(['baseline',winner])]
        for future in as_completed(futures):
            row,pred=future.result();comparisons.append(row);comparison_predictions.append(pred)
            print('COMPARISON',json.dumps(row),flush=True)
    pd.DataFrame(comparisons).to_csv(ROOT/'reference_comparison.csv',index=False)
    pd.concat(comparison_predictions).to_csv(ROOT/'reference_predictions.csv',index=False)

    final=pd.read_csv(ML/'data/validation.csv');validate_input(final,False)
    trained=build(winner,frame);p=predict(winner,trained,final)
    template=pd.read_csv(ML/'data/validation-predictions-template.csv')[['load_id']]
    output=template.merge(pd.DataFrame({'load_id':final.load_id,'predicted_rate':p}),on='load_id',validate='one_to_one',how='left')
    assert output.predicted_rate.notna().all() and (output.predicted_rate>0).all() and len(output)==12000
    output.to_csv(ROOT/'candidate_validation_predictions.csv',index=False,float_format='%.2f')
    chart=pd.read_csv(ML/'data/december-chart-inputs.csv');filled,assumptions=complete_december(chart,frame,final)
    chart['predicted_rate']=predict(winner,trained,filled);chart.to_csv(ROOT/'candidate_december_predictions.csv',index=False,float_format='%.2f')
    joblib.dump({'name':winner,'models':trained,'protocol':protocol},ROOT/'candidate_model.joblib')
    for relative,before in provenance['frozen_inputs'].items():assert hashlib.sha256((ML/relative).read_bytes()).hexdigest()==before,relative
    decision.update({'runtime_seconds':time.time()-start,'submission_inputs_unchanged':True,'december_assumptions':assumptions,
                     'reference_comparisons':comparisons,'candidate_prediction_rows':len(output)})
    (ROOT/'results.json').write_text(json.dumps(decision,indent=2));print('COMPLETE',json.dumps(decision),flush=True)

if __name__=='__main__':
    # Importable class names keep newly saved model bundles portable across tools.
    import experiment as runnable
    runnable.main()
