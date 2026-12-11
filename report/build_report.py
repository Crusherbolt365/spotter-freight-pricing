"""Rebuild the submission report from measured artifacts, never hard-coded scores."""

import json
from pathlib import Path

import pandas as pd
from reportlab.lib import colors
from reportlab.lib.enums import TA_LEFT
from reportlab.lib.styles import ParagraphStyle, getSampleStyleSheet
from reportlab.platypus import (
    Image,
    PageBreak,
    Paragraph,
    SimpleDocTemplate,
    Spacer,
    Table,
    TableStyle,
)

ROOT = Path(__file__).resolve().parents[1]
OUT = ROOT / "output/pdf"
INK = colors.HexColor("#12343D")
TEAL = colors.HexColor("#167B71")
MUTED = colors.HexColor("#526976")
LINE = colors.HexColor("#DFE8EA")
styles = getSampleStyleSheet()
styles.add(
    ParagraphStyle(
        name="TitleCustom",
        fontName="Helvetica-Bold",
        fontSize=29,
        leading=33,
        textColor=INK,
        spaceAfter=14,
    )
)
styles.add(
    ParagraphStyle(
        name="Deck",
        fontName="Helvetica",
        fontSize=12,
        leading=18,
        textColor=MUTED,
        spaceAfter=17,
    )
)
styles.add(
    ParagraphStyle(
        name="Section",
        fontName="Helvetica-Bold",
        fontSize=16,
        leading=21,
        textColor=INK,
        spaceBefore=14,
        spaceAfter=9,
    )
)
styles.add(
    ParagraphStyle(
        name="TextCustom",
        fontName="Helvetica",
        fontSize=9.4,
        leading=14.3,
        textColor=INK,
        spaceAfter=9,
    )
)
styles.add(
    ParagraphStyle(
        name="CaptionCustom",
        fontName="Helvetica",
        fontSize=8,
        leading=11.5,
        textColor=MUTED,
        spaceAfter=10,
    )
)
styles.add(
    ParagraphStyle(
        name="CellCustom", fontName="Helvetica", fontSize=8, leading=11, textColor=INK
    )
)
styles.add(
    ParagraphStyle(
        name="Kicker",
        fontName="Helvetica-Bold",
        fontSize=9,
        leading=14,
        textColor=TEAL,
        spaceAfter=12,
    )
)


def p(text, style="TextCustom"):
    return Paragraph(text, styles[style])


def table(rows, widths, header=True):
    data = [[p(str(c), "CellCustom") for c in row] for row in rows]
    t = Table(data, colWidths=widths, hAlign=TA_LEFT, repeatRows=1 if header else 0)
    commands = [
        ("VALIGN", (0, 0), (-1, -1), "TOP"),
        ("TOPPADDING", (0, 0), (-1, -1), 8),
        ("BOTTOMPADDING", (0, 0), (-1, -1), 8),
        ("LEFTPADDING", (0, 0), (-1, -1), 9),
        ("RIGHTPADDING", (0, 0), (-1, -1), 9),
        ("LINEBELOW", (0, 0), (-1, 0), 0.8, LINE),
        ("LINEBELOW", (0, -1), (-1, -1), 0.8, LINE),
        (
            "ROWBACKGROUNDS",
            (0, 1),
            (-1, -1),
            [colors.white, colors.HexColor("#F4F8F8")],
        ),
    ]
    if header:
        commands += [("BACKGROUND", (0, 0), (-1, 0), colors.HexColor("#E5F0EE"))]
    t.setStyle(TableStyle(commands))
    return t


def footer(canvas, doc):
    canvas.setStrokeColor(LINE)
    canvas.line(43, 42, 552, 42)
    canvas.setFont("Helvetica", 8)
    canvas.setFillColor(MUTED)
    canvas.drawString(43, 29, "SPOTTER / FREIGHT RATE PREDICTION")
    canvas.drawRightString(552, 29, f"{doc.page}")
    canvas.setFillColor(TEAL)
    canvas.rect(43, 799, 27, 3, fill=1, stroke=0)


def main():
    OUT.mkdir(parents=True, exist_ok=True)
    metrics = pd.read_csv(ROOT / "artifacts/metrics.csv")
    summary = json.loads((ROOT / "artifacts/run_summary.json").read_text())
    audit = json.loads((ROOT / "artifacts/data_audit.json").read_text())
    diagnostics = json.loads((ROOT / "artifacts/diagnostics.json").read_text())
    lane = pd.read_csv(ROOT / "artifacts/lane_benchmark.csv")
    slices = pd.read_csv(ROOT / "artifacts/audit_slices.csv")
    winner = summary["selected_model"]
    final = metrics[(metrics.fold == "october_audit") & (metrics.model == winner)].iloc[
        0
    ]
    median = lane[lane.fold == "october_audit"].iloc[0]
    improvement = (1 - final.mae / median.mae) * 100
    content = [
        p("MODEL VALIDATION / DECEMBER 2025", "Kicker"),
        p("Freight rates,<br/>tested forward.", "TitleCustom"),
        p(
            "A reproducible pricing model for 12,000 future loads. Time-based validation, robust losses, and an explicit account of what the data cannot establish.",
            "Deck",
        ),
        table(
            [
                ["October audit MAE", "October audit MAPE", "Final predictions"],
                [f"${final.mae:.2f}", f"{final.mape_pct:.2f}%", "12,000 / 12,000"],
            ],
            [170, 170, 169],
        ),
        Spacer(1, 14),
        p("Decision and evidence", "Section"),
        p(
            f"The submitted model is <b>{winner}</b>, fitted to log rate per mile and retrained on all 48,000 labelled loads. It was selected by mean dollar MAE over two forward validation windows. October was excluded from model selection. On that audit month, MAE is <b>${final.mae:.2f}</b>, {improvement:.1f}% below a training-only lane/equipment median benchmark (${median.mae:.2f}). All test labels are included in these numbers."
        ),
        p("Data and prediction task", "Section"),
        p(
            f"The development file has {audit['development_rows']:,} rows dated {audit['development_dates'][0]} to {audit['development_dates'][1]}. The unlabelled file has {audit['prediction_rows']:,} rows from {audit['prediction_dates'][0]} to {audit['prediction_dates'][1]}. This requires future-period generalization. A random split would mix market regimes and would not reproduce the deployment boundary."
        ),
        table(
            [
                ["Observed issue", "Treatment / limit"],
                [
                    f"{audit['negative_weights_train']} negative weights; {audit['missing_weights_train']} missing in development",
                    "Use absolute weight as a sign-error assumption. Impute missing weight using equipment medians fitted on the training fold; retain a missingness indicator.",
                ],
                [
                    f"{audit['missing_market_train']} missing market values; {audit['missing_market_validation']} in validation",
                    "Market is imputed from the training median in ablation runs. The selected model excludes it.",
                ],
                [
                    f"{len(audit['unseen_cities'])} unseen cities; {diagnostics['validation_unseen_city_rows']:,} validation rows touch one",
                    "Use supplied coordinates instead of city IDs. Unseen-city accuracy cannot be measured on the unlabelled set.",
                ],
                [
                    f"{audit['duplicate_feature_rows']} duplicate feature rows",
                    "Load IDs are unique. IDs never enter the feature matrix. Required numeric inputs, dates, and positive distance/rate are checked before fitting.",
                ],
            ],
            [169, 340],
        ),
        PageBreak(),
        p("VALIDATION DESIGN", "Kicker"),
        p("Select first. Audit later.", "TitleCustom"),
        p(
            "Two expanding-window folds compare five models and one fixed blend. Every preprocessing statistic is fitted using the training portion of that fold. The selection rule is the unweighted mean of the two all-row MAEs. The October audit is evaluated only after that choice is fixed."
        ),
        table(
            [
                ["Window", "Train through", "Evaluate", "Rows: train / test"],
                ["Selection 1", "May 31", "June-July", "24,023 / 9,695"],
                ["Selection 2", "July 31", "August-September", "33,718 / 9,429"],
                ["Final audit", "September 30", "October", "43,147 / 4,853"],
            ],
            [104, 106, 119, 180],
        ),
        p("Measured model comparison", "Section"),
    ]
    rows = [["Model", "Jun-Jul MAE", "Aug-Sep MAE", "Mean MAE"]]
    labels = {
        "quote_baseline": "Quote-scaled baseline",
        "robust_spline": "Robust additive splines",
        "spline_market": "Splines + market",
        "catboost": "CatBoost (submitted)",
        "catboost_market": "CatBoost + market",
        "blend": "50/50 log-space blend",
    }
    selection = metrics[metrics.fold.str.startswith("selection")]
    for name in [
        "quote_baseline",
        "robust_spline",
        "spline_market",
        "catboost",
        "catboost_market",
        "blend",
    ]:
        values = selection[selection.model == name].sort_values("fold").mae.to_list()
        rows.append(
            [
                labels[name],
                *[f"${v:.2f}" for v in values],
                f"${sum(values) / len(values):.2f}",
            ]
        )
    content += [
        table(rows, [208, 100, 100, 101]),
        p("Why market_index was excluded", "Section"),
        p(
            "Adding the market index improves the June-July CatBoost MAE but worsens August-September enough to lose on the predeclared average. This is evidence of an unstable predictive association across these two regimes, not proof that market conditions have no causal effect on freight rates. The chosen feature policy should be revisited with future labelled periods."
        ),
        p("What the competitors test", "Section"),
        p(
            "The quote baseline scales the supplied quote signal using a training-median correction. Robust splines test smooth, additive effects with iteratively reweighted ridge regression. CatBoost uses absolute-error loss on log rate per mile, 650 trees, depth 6, learning rate 0.055, L2 penalty 8 and seed 2026. The fixed blend averages the spline and CatBoost predictions in log space. No hyperparameter search or early stopping used October labels."
        ),
        p(
            "The lane/equipment benchmark was added after selection as a separate diagnostic: its two selection-window MAEs are $"
            + f"{lane.iloc[0].mae:.2f} and ${lane.iloc[1].mae:.2f}. It does not change the selected winner.",
            "CaptionCustom",
        ),
        PageBreak(),
        p("AUDIT AND LIMITS", "Kicker"),
        p("Strong typical errors.<br/>A heavy residual tail.", "TitleCustom"),
        table(
            [
                ["October model", "MAE", "MAPE", "RMSE"],
                [
                    "Submitted CatBoost",
                    f"${final.mae:.2f}",
                    f"{final.mape_pct:.2f}%",
                    f"${final.rmse:.2f}",
                ],
                [
                    "Lane/equipment median",
                    f"${median.mae:.2f}",
                    f"{median.mape_pct:.2f}%",
                    f"${median.rmse:.2f}",
                ],
            ],
            [207, 100, 101, 101],
        ),
        p(
            f"The median absolute error is ${diagnostics['october_median_absolute_error']:.2f}; the 90th percentile is ${diagnostics['october_error_p90']:.2f}, while the 99th percentile is ${diagnostics['october_error_p99']:.2f}. {diagnostics['october_large_residual_rows']} audit rows have actual rates below half or above twice the prediction. These may reflect label issues or missing commercial factors. They remain in every headline metric; no assumption that they are corrupted is needed for scoring."
        ),
        p(
            f"Resampling the {diagnostics['october_days']} October days 3,000 times gives a descriptive 95% day-bootstrap interval of <b>${diagnostics['october_mae_day_bootstrap_95pct'][0]:.2f}-${diagnostics['october_mae_day_bootstrap_95pct'][1]:.2f}</b> for audit MAE. This captures sampling variation within October, not uncertainty about a new seasonal regime or a per-load prediction interval."
        ),
        p("Where accuracy needs attention", "Section"),
    ]
    rows = [["Audit slice", "Rows", "MAE", "MAPE"]]
    for _, r in slices[
        slices["slice"].isin(
            ["short_haul", "long_haul", "Dry Van", "Flatbed", "Reefer"]
        )
    ].iterrows():
        rows.append(
            [
                str(r["slice"]).replace("_", " "),
                int(r.n),
                f"${r.mae:.2f}",
                f"{r.mape_pct:.2f}%",
            ]
        )
    content += [
        table(rows, [207, 100, 101, 101]),
        p(
            "Only eight October audit rows have unseen pickup-delivery pairs. Their result is too small to support a broad generalization claim. The final set also contains eight entirely unseen cities, a harder case for which no labels are available. Coordinate-based features help represent those locations but do not establish reliable extrapolation."
        ),
        p("Inputs and interpretation", "Section"),
        p(
            "Features include equipment, quote signal, log road distance, absolute/imputed weight, supplied endpoint coordinates, log great-circle distance, clipped road/air-distance ratio, weekday and weight-missingness. Quote signal must actually be available when pricing a new load; its provenance and timing are not documented in the files. Its predictive association must not be mistaken for a leakage-free commercial feed without that verification."
        ),
        p(
            "The target transformation guarantees positive predictions after exponentiation and makes large proportional pricing errors costly. Absolute-error loss limits the influence of extreme labels. There are no city IDs, load IDs, month, day-of-year or extrapolated time-trend features. No observations are removed based on their rate."
        ),
        PageBreak(),
        p("REQUIRED DECEMBER SCENARIO", "Kicker"),
        p("One lane. Thirty-one dates.", "TitleCustom"),
        p("Lexington to Fort Wayne / 360 miles / Dry Van / 32,000 lb", "Deck"),
        Image(
            str(ROOT / "scorer_results/candidate_december.png"),
            width=509,
            height=225,
            kind="proportional",
        ),
        Spacer(1, 5),
        p(
            "Chart generated unchanged by the assessment-provided evaluation/score.py. This scorer validates file structure and fixed inputs; it does not reveal the hidden validation score.",
            "CaptionCustom",
        ),
        p("How missing chart inputs are supplied", "Section"),
        p(
            f"The official seven-column December file has no endpoint coordinates, quote signal or market index. Coordinates are recovered by city from labelled development data. A fixed quote signal of <b>{summary['december_assumptions']['quote_signal']:.5f}</b> is the median of {summary['december_assumptions']['reference_rows']} labelled loads matching this lane and equipment. A market median is also filled for schema consistency, but the submitted model does not consume it. Neither value uses unlabelled daily means."
        ),
        p(
            f"Only weekday changes across the fixed scenario, so the chart is nearly flat: <b>${summary['december_min']:.2f}-${summary['december_max']:.2f}</b>. This is a conditional fixed-input comparison, not an observed December rate series or a forecast of future quote signals. Actual day-to-day market movement is outside what these incomplete inputs identify."
        ),
        p("Reproduce and inspect", "Section"),
        p(
            '<font name="Courier" size="8">python -m src.train<br/>python -m src.analyze<br/>python evaluation/score.py --predictions validation_predictions.csv<br/>&nbsp;&nbsp;--december-predictions december_predictions.csv<br/>python report/build_report.py</font>'
        ),
        p(
            "The scorer command above is one command on a single line. Environment setup and inference instructions are in README.md. The report reads the measured CSV/JSON artifacts directly. Input SHA-256 hashes are in artifacts/data_audit.json; fold metrics, audit slices, feature importances and saved-model inference are independently inspectable."
        ),
        p("Next steps", "Section"),
        p(
            "Verify quote availability, audit large residuals with source records, and backtest later seasons. November-December accuracy remains unknown until Spotter evaluates the submission."
        ),
    ]
    doc = SimpleDocTemplate(
        str(OUT / "Freight_Rate_Report.pdf"),
        pagesize=(595.28, 841.89),
        rightMargin=43,
        leftMargin=43,
        topMargin=54,
        bottomMargin=58,
        title="Freight rates, tested forward",
        author="",
    )
    doc.build(content, onFirstPage=footer, onLaterPages=footer)
    print(OUT / "Freight_Rate_Report.pdf")


if __name__ == "__main__":
    main()
