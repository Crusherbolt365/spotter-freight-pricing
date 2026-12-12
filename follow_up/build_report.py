"""Measured follow-up results; does not replace the original submission PDF."""
from pathlib import Path
import json
from xml.sax.saxutils import escape
import pandas as pd
from reportlab.lib import colors
from reportlab.lib.styles import ParagraphStyle
from reportlab.platypus import SimpleDocTemplate,Paragraph,Spacer,Table,TableStyle,PageBreak,Image

ROOT=Path(__file__).resolve().parent
INK=colors.HexColor('#183940');TEAL=colors.HexColor('#167569');MUTED=colors.HexColor('#536a76');LINE=colors.HexColor('#dae5e8')
styles={
 'title':ParagraphStyle('title',fontName='Helvetica-Bold',fontSize=23,leading=29,textColor=INK,spaceAfter=13),
 'heading':ParagraphStyle('heading',fontName='Helvetica-Bold',fontSize=14,leading=19,textColor=INK,spaceBefore=12,spaceAfter=8,keepWithNext=True),
 'body':ParagraphStyle('body',fontSize=9.4,leading=13.6,textColor=INK,spaceAfter=8),
 'small':ParagraphStyle('small',fontSize=8.2,leading=11.5,textColor=MUTED,spaceAfter=6),
 'cell':ParagraphStyle('cell',fontSize=8.5,leading=11.5,textColor=INK),
}
def p(text,kind='body'):return Paragraph(escape(text),styles[kind])
def table(headers,rows,widths):
    data=[[p(str(x),'cell') for x in row] for row in [headers]+rows]
    t=Table(data,colWidths=widths,repeatRows=1,hAlign='LEFT')
    t.setStyle(TableStyle([('BACKGROUND',(0,0),(-1,0),colors.HexColor('#e1eeeb')),('VALIGN',(0,0),(-1,-1),'TOP'),
       ('TOPPADDING',(0,0),(-1,-1),5),('BOTTOMPADDING',(0,0),(-1,-1),5),('LEFTPADDING',(0,0),(-1,-1),8),
       ('RIGHTPADDING',(0,0),(-1,-1),8),('LINEBELOW',(0,0),(-1,0),.6,LINE),
       ('ROWBACKGROUNDS',(0,1),(-1,-1),[colors.white,colors.HexColor('#f5f8f9')])]))
    return t
def footer(canvas,doc):
    canvas.setFont('Helvetica',8);canvas.setFillColor(MUTED)
    canvas.drawString(42,818,'FREIGHT PRICING / FOLLOW-UP EVALUATION')
    canvas.setStrokeColor(LINE);canvas.line(42,806,553,806);canvas.line(42,40,553,40)
    canvas.drawString(42,27,'Development evidence; hidden-set accuracy is unknown')
    canvas.drawRightString(553,27,str(doc.page))

def main():
    r=json.loads((ROOT/'results.json').read_text());winner=r['locked_winner']
    s=pd.read_csv(ROOT/'selection_summary.csv');m=pd.read_csv(ROOT/'monthly_metrics.csv')
    paired=m[m.model.isin(['baseline',winner])].pivot(index='fold',columns='model',values='mae')
    conventional=r['bootstrap']['mae_reduction_dollars_ci95'];family=r['bootstrap']['family_adjusted_mae_reduction_dollars_interval']
    best=s[s.model==winner].iloc[0];base=s[s.model=='baseline'].iloc[0]
    ref=pd.DataFrame(r['reference_comparisons'])
    two=ref[ref.period!='October exploratory'].groupby('model').mae.mean()
    three=ref.groupby('model').mae.mean()
    order={'June-July':0,'August-September':1,'October exploratory':2}
    verdict=('Clears the fixed stability screen.' if r['passes_preregistered_screen'] else 'Does not clear the fixed stability screen; retain caution about replacement.')
    story=[p('Freight pricing:\nfollow-up evaluation','title'),p('Fixed candidates, all-row metrics, and a frozen published baseline.','small'),
      p(f"The locked candidate is {winner}. Mean monthly dollar MAE changed from ${base.mae:.2f} to ${best.mae:.2f}, a {r['relative_mae_gain']*100:.2f}% reduction across April-September. It improved {r['months_improved']} of six months. {verdict}"),
      p('This is follow-up development research motivated by an external comparison. It is not a new independent holdout, and no hidden November-December labels are available.'),
      p('Protocol and selection','heading'),
      p('Six expanding monthly evaluations cover April through September 2025. Every fit uses only dates before its test month. Every test row is included. Preprocessing and weights use training data only. Tree counts are fixed; no test fold supplies early stopping. The primary score is the unweighted mean monthly dollar MAE.'),
      p('Candidates: CatBoost baseline; recency weighting with a 120-day exponential time constant; equipment-specific CatBoost; enriched geometry/quote features; quote-dollar training weights; a dollar-target model; LightGBM L1; robust splines; and four fixed log-space blends.'),
      table(['Candidate','Mean MAE','Mean MAPE'],[(row.model,f'${row.mae:.2f}',f'{row.mape_pct:.2f}%') for row in s.itertuples()], [300,105,106]),
      p('The local protocol is in PROTOCOL.json. Original source, report and prediction hashes are recorded in provenance.json.','small'),PageBreak(),
      p('Stability and uncertainty','title'),
      p('The fixed screen requires at least 3% mean MAE improvement, gains in at least four months, no monthly MAE regression above 10%, and no mean MAPE increase above 0.05 percentage points.'),
      table(['Test month','Baseline MAE','Candidate MAE'],[(month,f"${row['baseline']:.2f}",f"${row[winner]:.2f}") for month,row in paired.iterrows()],[205,153,153]),
      Spacer(1,10),Image(str(ROOT/'monthly_comparison.png'),width=511,height=245),
      p(f"Worst monthly relative MAE change: {r['maximum_monthly_relative_mae_regression']*100:+.2f}%. Mean MAPE change: {r['mean_mape_delta_percentage_points']:+.3f} percentage points."),
      p(f'Paired seven-day circular-block bootstrap, stratified by month, with 3,000 repetitions: conventional 95% interval for dollar MAE reduction [{conventional[0]:.2f}, {conventional[1]:.2f}]. Family-adjusted interval across the fixed challengers [{family[0]:.2f}, {family[1]:.2f}].'),
      p('Positive reductions favour the candidate. These intervals depend on the resampling assumptions, describe the observed periods, and do not guarantee performance under new seasons or market regimes.','small'),PageBreak(),
      p('Reference windows and limits','title'),
      p('These comparisons were run after monthly selection was locked. October was already examined in prior work and the external discussion. Its result is exploratory, not an untouched audit, and it does not change the locked winner.'),
      table(['Period','Model','MAE','MAPE'],[(x['period'],x['model'],f"${x['mae']:.2f}",f"{x['mape_pct']:.2f}%") for x in sorted(r['reference_comparisons'],key=lambda x:(order[x['period']],x['model']))],[155,156,100,100]),
      p(f"The original two-window mean MAE changes from ${two['baseline']:.2f} to ${two[winner]:.2f}. Including the exploratory October comparison, the three-window mean changes from ${three['baseline']:.2f} to ${three[winner]:.2f}. These are averages of windows, not pooled per-load scores. The gain here is smaller than on the broader six-month protocol."),
      p('Practical interpretation','heading'),
      p('A lower development score supports a candidate for further evaluation; it does not prove better hidden-set predictions. Error slices by equipment and distance are in slice_metrics.csv. Unusual labels remain in headline metrics rather than being declared corrupt solely because they differ from lane medians.'),
      p('Quote-signal availability at pricing time remains unverified. Coordinate features do not establish reliable generalisation to unseen cities. The December chart uses fixed recovered lane inputs and weekday variation; it is not a market forecast.'),
      p('Outputs and verification','heading'),
      p('Separate candidate files contain all 12,000 required final IDs and 31 December scenarios. The existing submission remains unchanged during research. The verifier recomputes every monthly candidate score, checks row coverage and IDs, tests that inference ignores target/ID changes, and checks saved-model predictions. The unchanged official scorer validates structure and produces the chart; it does not expose hidden accuracy.'),
      p('Reproduce: python follow_up/experiment.py; python follow_up/verify_research.py. Measured artifacts: results.json, monthly_metrics.csv, monthly_predictions.csv, reference_comparison.csv, verification.json.','small'),
      p('Implementation references: lightgbm.readthedocs.io/en/stable/Parameters.html; catboost.ai/docs/en/concepts/python-reference_catboostregressor_fit.','small')]
    out=ROOT/'output/pdf';out.mkdir(parents=True,exist_ok=True)
    doc=SimpleDocTemplate(str(out/'Freight_Follow_Up_Results.pdf'),pagesize=(595.28,841.89),leftMargin=42,rightMargin=42,topMargin=52,bottomMargin=52,
                          title='Freight pricing follow-up evaluation',author='')
    doc.build(story,onFirstPage=footer,onLaterPages=footer)
    print(out/'Freight_Follow_Up_Results.pdf')
if __name__=='__main__':main()
