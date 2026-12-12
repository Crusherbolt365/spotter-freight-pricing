"""Write an evidence-based local research report after the fixed run completes."""
from pathlib import Path
import json
import numpy as np
import pandas as pd
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt

ROOT=Path(__file__).resolve().parent
def table(headers,rows):
    return '\n'.join(['| '+' | '.join(headers)+' |','| '+' | '.join(['---']*len(headers))+' |']+['| '+' | '.join(map(str,r))+' |' for r in rows])
def main():
    result=json.loads((ROOT/'results.json').read_text());winner=result['locked_winner']
    selection=pd.read_csv(ROOT/'selection_summary.csv').set_index('model')
    monthly=pd.read_csv(ROOT/'monthly_metrics.csv');paired=monthly[monthly.model.isin(['baseline',winner])].pivot(index='fold',columns='model',values='mae')
    baseline=selection.loc['baseline','mae'];ci=result['bootstrap']['family_adjusted_mae_reduction_dollars_interval']
    oof=pd.read_csv(ROOT/'monthly_predictions.csv');slices=[]
    masks=[('all',np.ones(len(oof),dtype=bool)),('under_500_miles',oof.distance<500),
           ('500_to_1499_miles',(oof.distance>=500)&(oof.distance<1500)),('1500_plus_miles',oof.distance>=1500)]
    masks += [(str(e),oof.equipment==e) for e in sorted(oof.equipment.unique())]
    for label,mask in masks:
        part=oof.loc[mask]
        for name in dict.fromkeys(['baseline',winner]):
            error=part[name]-part.posted_rate
            slices.append({'slice':label,'model':name,'rows':len(part),'mae':float(error.abs().mean()),
                           'mape_pct':float((error.abs()/part.posted_rate).mean()*100)})
    pd.DataFrame(slices).to_csv(ROOT/'slice_metrics.csv',index=False)
    reference=pd.DataFrame(result['reference_comparisons'])
    reference_means=reference.groupby('model')[['mae','mape_pct']].mean()
    original_selection=reference[reference.period!='October exploratory'].groupby('model')[['mae','mape_pct']].mean()
    prediction_rows=pd.read_csv(ROOT/'reference_predictions.csv')
    wide=prediction_rows.pivot(index=['period','load_id','date','posted_rate'],columns='model',values='predicted_rate').reset_index()
    wide=wide.rename(columns={'period':'fold','posted_rate':'actual_rate'});wide.columns.name=None
    assert len(wide)==23977 and wide.load_id.is_unique and wide[['baseline',winner]].notna().all().all()
    wide.to_csv(ROOT/'comparison_predictions.csv',index=False)
    if winner=='baseline':verdict='No tested candidate beat the baseline on the fixed primary selection metric.'
    elif result['passes_preregistered_screen'] and ci[0]>0:
        verdict='The locked candidate passed the fixed stability screen and its family-adjusted bootstrap interval excludes zero improvement. This supports an observed-period validation gain, not a guarantee of future accuracy.'
    elif result['passes_preregistered_screen']:
        verdict='The candidate passed the point-estimate stability screen, but the family-adjusted bootstrap interval includes zero. Treat the gain as uncertain.'
    else:verdict='The candidate has the lowest mean MAE, but fails at least one fixed stability criterion. The evidence does not justify an automatic replacement of the submitted model.'
    lines=['# Freight-model follow-up results','',verdict,'',
      f"Locked winner: **{winner}**. Relative mean monthly MAE reduction: **{result['relative_mae_gain']*100:.2f}%**. Improved months: **{result['months_improved']}/6**.",'',
      '## What was fixed before the run','',
      'Six expanding monthly checks cover April through September 2025. Models train only on earlier dates. Every evaluation label is retained. No test fold is used for early stopping. The primary metric is the unweighted mean monthly dollar MAE. The candidate list and thresholds are in PROTOCOL.json. This is development research prompted by an external comparison; the data is not a newly acquired independent test set.','',
      '## Selection results','',table(['Candidate','Mean MAE','Mean MAPE','MAE reduction'],
       [(name,f"${row.mae:.2f}",f"{row.mape_pct:.2f}%",f"{(1-row.mae/baseline)*100:.2f}%") for name,row in selection.iterrows()]),'',
      '## Stability check','',
      f"Fixed screen passed: **{result['passes_preregistered_screen']}**. It requires at least 3% mean MAE improvement, improvements in at least four months, no month more than 10% worse, and no mean MAPE increase above 0.05 percentage points.",'',
      f"Worst monthly relative MAE change: {result['maximum_monthly_relative_mae_regression']*100:+.2f}%. Mean MAPE change: {result['mean_mape_delta_percentage_points']:+.3f} percentage points.",'',
      table(['Month','Baseline MAE','Candidate MAE'],[(m,f"${r['baseline']:.2f}",f"${r[winner]:.2f}") for m,r in paired.iterrows()]),'',
      '## Uncertainty','',
      f"Paired month-stratified circular seven-day block bootstrap, 3,000 repetitions. Conventional 95% interval for dollar MAE reduction: {result['bootstrap']['mae_reduction_dollars_ci95']}. Family-adjusted interval across {result['bootstrap']['family_candidates']} challengers: {ci}.",'',
      'Positive reductions favour the candidate. These intervals depend on the block-bootstrap assumptions and describe variation in the observed periods. They do not establish accuracy on the hidden November-December labels or new seasons.','',
      '## Error slices','',
      'These are pooled April-September rows, rather than the macro monthly selection metric. No row is removed from the overall result.','',
      table(['Slice','Model','Rows','MAE','MAPE'],[(r['slice'],r['model'],r['rows'],f"${r['mae']:.2f}",f"{r['mape_pct']:.2f}%") for r in slices]),'',
      '## Matching the original evaluation windows','',
      'These comparisons were run after the monthly winner was locked. October has already been examined and is explicitly exploratory. It is not reused to change the locked winner. The original baseline results are reproduced and checked against the published metrics.','',
      table(['Period','Model','MAE','MAPE','Rows'],[(r['period'],r['model'],f"${r['mae']:.2f}",f"{r['mape_pct']:.2f}%",r['test_rows']) for r in sorted(result['reference_comparisons'],key=lambda r:({'June-July':0,'August-September':1,'October exploratory':2}[r['period']],r['model']))]),'',
      'Original two selection windows only:',
      table(['Model','Mean MAE','Mean MAPE'],[(name,f'${row.mae:.2f}',f'{row.mape_pct:.2f}%') for name,row in original_selection.iterrows()]),'',
      'Three reference windows, including the exploratory October comparison:',
      table(['Model','Mean MAE','Mean MAPE'],[(name,f'${row.mae:.2f}',f'{row.mape_pct:.2f}%') for name,row in reference_means.iterrows()]),'',
      'These are macro averages of windows, not pooled per-load scores. comparison_predictions.csv provides all 23,977 matching test rows with both models for independent recomputation.','',
      '## Deliverables and boundaries','',
      'The existing submission code, prediction files and PDF remain unchanged, with SHA-256 checks recorded in provenance.json. Separate candidate files contain 12,000 final-load predictions and 31 fixed December scenarios. Passing the official scorer checks structure and produces the chart; hidden accuracy remains unknown.','',
      'Run python follow_up/verify_research.py to independently recalculate every candidate metric, check row coverage and IDs, and verify model persistence. See verification.json and scorer_results/ after validation.','',
      '## Implementation references','',
      'LightGBM uses its documented L1 regression objective on log rate per mile: [LightGBM parameters](https://lightgbm.readthedocs.io/en/stable/Parameters.html). CatBoost weight experiments use its sample_weight interface: [CatBoost fit](https://catboost.ai/docs/en/concepts/python-reference_catboostregressor_fit). All variants and preprocessing are implemented locally in experiment.py.','']
    (ROOT/'RESULTS.md').write_text('\n'.join(lines),encoding='utf-8')
    fig,ax=plt.subplots(figsize=(10,4.8),constrained_layout=True)
    x=np.arange(len(paired));ax.plot(x,paired['baseline'],label='Published CatBoost baseline',marker='o',color='#60758a')
    if winner!='baseline':ax.plot(x,paired[winner],label=winner,marker='o',color='#147568')
    ax.set_xticks(x,[m[-2:] for m in paired.index]);ax.set_xlabel('Evaluation month in 2025');ax.set_ylabel('All-row dollar MAE')
    ax.set_ylim(bottom=0);ax.set_title('Fixed expanding-window monthly comparison');ax.legend();ax.grid(axis='y',alpha=.2)
    fig.savefig(ROOT/'monthly_comparison.png',dpi=160);plt.close(fig)
    print(ROOT/'RESULTS.md')
if __name__=='__main__':main()
