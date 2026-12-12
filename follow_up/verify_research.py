"""Independently validate row coverage, metrics, model persistence and output schema."""
from pathlib import Path
import sys,json,hashlib
import numpy as np
import pandas as pd
import joblib
from experiment import Candidate,predict,metrics
from src.model import FreightModel

ROOT=Path(__file__).resolve().parent;ML=ROOT.parent
def verify_feature_contract():
    labelled=pd.read_csv(ML/'data/train-test.csv');fit=labelled.iloc[:1000]
    context=FreightModel('quote_baseline').fit(fit);original_weights=context.weights.copy()
    future=labelled.iloc[1000:1010].copy()
    for name in ['cat_enriched','cat_dollar_target','lightgbm_l1']:
        model=Candidate(name);model.context=context
        model.categories={col:sorted(context.prepare(fit)[col].unique()) for col in ['equipment','weekday']}
        a=model.prepare(future)
        changed=future.copy();changed['load_id']='changed';changed['posted_rate']=1e12
        changed['market_index']=-1e12
        pd.testing.assert_frame_equal(a,model.prepare(changed))
        assert not {'load_id','posted_rate','market_index','date','pickup','delivery'} & set(a)
        missing=future.copy();missing['weight']=np.nan
        transformed=model.prepare(missing)
        expected=missing.equipment.map(context.weights).fillna(context.default_weight).to_numpy()/40000
        assert np.allclose(transformed.weight.to_numpy(),expected)
        assert context.weights==original_weights
    print('Feature contract passed: targets/IDs/market excluded; inference uses training-only imputation')

def main():
    verify_feature_contract()
    summary=json.loads((ROOT/'results.json').read_text())
    protocol=json.loads((ROOT/'PROTOCOL.json').read_text())
    frame=pd.read_csv(ML/'data/train-test.csv');oof=pd.read_csv(ROOT/'monthly_predictions.csv')
    recorded=pd.read_csv(ROOT/'monthly_metrics.csv')
    names=list(summary['selection_summary'][i]['model'] for i in range(len(summary['selection_summary'])))
    for month in protocol['selection_folds']:
        expected=frame[frame.date.str.startswith(month)]
        observed=oof[oof.fold==month]
        assert observed.load_id.is_unique and set(observed.load_id)==set(expected.load_id)
        expected_rates=observed.load_id.map(frame.set_index('load_id').posted_rate)
        assert np.array_equal(expected_rates.to_numpy(),observed.posted_rate.to_numpy())
        for name in names:
            actual=metrics(observed.posted_rate.to_numpy(),observed[name].to_numpy())
            row=recorded[(recorded.fold==month)&(recorded.model==name)].iloc[0]
            for metric in ['mae','mape_pct','rmse']:assert abs(actual[metric]-row[metric])<1e-8,(month,name,metric)
    final=pd.read_csv(ML/'data/validation.csv');out=pd.read_csv(ROOT/'candidate_validation_predictions.csv')
    template=pd.read_csv(ML/'data/validation-predictions-template.csv')
    assert list(out)==['load_id','predicted_rate'] and len(out)==12000 and out.load_id.is_unique
    assert out.load_id.equals(template.load_id) and np.isfinite(out.predicted_rate).all() and out.predicted_rate.gt(0).all()
    # Candidate is in this __main__ namespace to load the first pilot bundle, too.
    bundle=joblib.load(ROOT/'candidate_model.joblib')
    sample=final.iloc[:100].copy();before=predict(bundle['name'],bundle['models'],sample)
    changed=sample.copy();changed['posted_rate']=1e9;changed['load_id']='irrelevant'
    assert np.array_equal(before,predict(bundle['name'],bundle['models'],changed))
    expected=out.set_index('load_id').loc[sample.load_id].predicted_rate.to_numpy()
    assert np.allclose(before,expected,atol=.0051,rtol=0)
    joblib.dump(bundle,ROOT/'candidate_model.joblib')
    reloaded=joblib.load(ROOT/'candidate_model.joblib')
    assert np.array_equal(before,predict(reloaded['name'],reloaded['models'],sample))
    provenance=json.loads((ROOT/'provenance.json').read_text())
    for path,digest in provenance['frozen_inputs'].items():assert hashlib.sha256((ML/path).read_bytes()).hexdigest()==digest,path
    checks={'all_months_all_rows_verified':True,'all_candidate_metrics_recomputed':True,
            'candidate_prediction_schema_and_ids_verified':True,'test_targets_and_ids_do_not_affect_predictions':True,
            'model_serialization_verified':True,'original_submission_files_unchanged':True}
    (ROOT/'verification.json').write_text(json.dumps(checks,indent=2));print(json.dumps(checks,indent=2))
if __name__=='__main__':
    if '--features-only' in sys.argv:verify_feature_contract()
    else:main()
