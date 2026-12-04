from pathlib import Path
import pandas as pd

from openpyxl.styles import Font, PatternFill, Alignment
from openpyxl.utils import get_column_letter
from openpyxl.chart import BarChart, Reference
from openpyxl.formatting.rule import FormulaRule

# 1. Define project paths
BASE_DIR = Path(__file__).resolve().parent.parent

BANK_DIR = BASE_DIR / "data/bank"
REGULATORY_DIR = BASE_DIR / "data/regulatory"
PROCESSED_DIR = BASE_DIR / "data/processed"
REPORT_DIR = BASE_DIR / "reports"

REPORT_DIR.mkdir(parents=True, exist_ok=True)

REPORT_FILE = REPORT_DIR / "MainBridge_AML_Gap_Analysis.xlsx"

# 2. Load datasets
profile = pd.read_csv(BANK_DIR / "bank_profile.csv")
risks = pd.read_csv(BANK_DIR / "risk_assessment.csv")
controls = pd.read_csv(BANK_DIR / "internal_controls.csv")

sources = pd.read_csv(REGULATORY_DIR / "sources.csv")

requirements = pd.read_csv(
    PROCESSED_DIR / "regulatory_expectations.csv"
)

matches = pd.read_csv(
    PROCESSED_DIR / "hybrid_all_matches.csv"
)

gap = pd.read_csv(
    PROCESSED_DIR / "gap_analysis.csv"
)

evaluation = pd.read_csv(
    PROCESSED_DIR / "model_evaluation_summary.csv"
)

# 3. Validate input data
assert len(gap) == len(requirements)
assert gap["requirement_id"].is_unique

assert len(matches) == len(requirements) * len(controls)

assert requirements["excerpt_verified"].astype(
    str
).str.lower().eq("true").all()

assert "Hybrid" in evaluation["model"].values

# 4. Create remediation roadmap
roadmap = gap[
    gap["remediation_priority"].isin([
        "High", "Medium", "Low", "Scope review"
    ])
][[
    "requirement_id",
    "assessment_scope",
    "risk_category",
    "residual_risk",
    "selected_control_id",
    "documented_coverage",
    "gap_description",
    "recommended_action",
    "remediation_priority"
]].copy()

priority_order = {
    "High": 1,
    "Medium": 2,
    "Low": 3,
    "Scope review": 4
}

roadmap["priority_order"] = (
    roadmap["remediation_priority"].map(priority_order)
)

roadmap = roadmap.sort_values(
    ["priority_order", "assessment_scope", "requirement_id"]
).drop(columns="priority_order")

# 5. Organize gap analysis columns
gap_columns = [
    "requirement_id",
    "authority",
    "assessment_scope",
    "section_reference",
    "expectation",
    "risk_category",
    "residual_risk",
    "applicability",
    "ai_control_id",
    "ai_top_three",
    "selected_control_id",
    "selected_control_rank",
    "review_decision",
    "semantic_similarity",
    "tfidf_similarity",
    "hybrid_score",
    "documented_coverage",
    "evidence_status",
    "implementation_effectiveness",
    "gap_description",
    "recommended_action",
    "remediation_priority",
    "review_status",
    "source_file",
    "pdf_page_start",
    "pdf_page_end",
    "source_url"
]

gap_report = gap[gap_columns].copy()

# 6. Define worksheet datasets
sheets = {
    "Bank Profile": profile,
    "Risk Assessment": risks,
    "Internal Controls": controls,
    "Regulatory Sources": sources,
    "Regulatory Expectations": requirements,
    "AI Matching Results": matches,
    "Gap Analysis": gap_report,
    "Remediation Roadmap": roadmap,
    "Model Evaluation": evaluation
}

# 7. Define report colors
NAVY = "173650"
BLUE = "DCE8F1"
WHITE = "FFFFFF"
LIGHT_GREY = "F2F5F8"

RED = "FCE4D6"
AMBER = "FFF2CC"
GREEN = "E2F0D9"
GREY = "E7E6E6"

# 8. Define worksheet formatting function
def format_worksheet(ws):

    ws.freeze_panes = "B2"
    ws.auto_filter.ref = ws.dimensions
    ws.sheet_view.showGridLines = False

    # Format column headers
    for cell in ws[1]:
        cell.font = Font(
            bold=True,
            color=WHITE,
            size=11
        )

        cell.fill = PatternFill(
            "solid",
            fgColor=NAVY
        )

        cell.alignment = Alignment(
            vertical="center",
            wrap_text=True
        )

    ws.row_dimensions[1].height = 32

    # Format column widths
    for column in ws.columns:

        header = column[0].value
        column_letter = column[0].column_letter

        max_length = max(
            len(str(cell.value or ""))
            for cell in column
        )

        width = min(max(max_length + 3, 14), 55)

        ws.column_dimensions[column_letter].width = width

        # Format individual cells
        for cell in column[1:]:

            cell.alignment = Alignment(
                vertical="top",
                wrap_text=True
            )

            cell.font = Font(size=10)

            if cell.row % 2 == 0:
                cell.fill = PatternFill(
                    "solid",
                    fgColor=LIGHT_GREY
                )

            if header in [
                "recall_at_1",
                "recall_at_3"
            ]:
                cell.number_format = "0.0%"

            elif header in [
                "semantic_similarity",
                "tfidf_similarity",
                "hybrid_score",
                "ai_hybrid_score",
                "mrr_at_3"
            ]:
                cell.number_format = "0.0000"

    # Set row height according to text length
    for row in ws.iter_rows(min_row=2):

        lines = 1

        for cell in row:
            width = ws.column_dimensions[
                cell.column_letter
            ].width

            estimated_lines = (
                len(str(cell.value or "")) / max(width, 1)
            )

            lines = max(lines, int(estimated_lines) + 1)

        ws.row_dimensions[row[0].row].height = min(
            max(lines * 15, 22),
            120
        )

    # Add conditional formatting
    status_colors = {
        "High": RED,
        "Medium": AMBER,
        "Low": GREEN,
        "Not demonstrated": RED,
        "Partial": AMBER,
        "Full": GREEN,
        "Missing": RED,
        "Documented": GREEN,
        "Scope review": GREY,
        "Pending applicability": GREY
    }

    formatted_columns = [
        "remediation_priority",
        "documented_coverage",
        "residual_risk",
        "inherent_risk",
        "evidence_status"
    ]

    for cell in ws[1]:

        if cell.value in formatted_columns:

            letter = get_column_letter(cell.column)

            cell_range = (
                f"{letter}2:{letter}{ws.max_row}"
            )

            for status, color in status_colors.items():

                rule = FormulaRule(
                    formula=[f'{letter}2="{status}"'],
                    fill=PatternFill(
                        "solid",
                        fgColor=color
                    )
                )

                ws.conditional_formatting.add(
                    cell_range,
                    rule
                )


# 9. Calculate executive summary metrics
hybrid_metrics = evaluation[
    evaluation["model"] == "Hybrid"
].iloc[0]

high_priority = (
    gap["remediation_priority"] == "High"
).sum()

verified_count = (
    requirements["excerpt_verified"]
    .astype(str)
    .str.lower()
    .eq("true")
    .sum()
)

coverage_summary = pd.crosstab(
    gap["documented_coverage"],
    gap["assessment_scope"]
)

priority_summary = pd.crosstab(
    gap["remediation_priority"],
    gap["assessment_scope"]
)

# 10. Create the Excel workbook
with pd.ExcelWriter(
    REPORT_FILE,
    engine="openpyxl"
) as writer:

    workbook = writer.book

    # Create executive summary as first worksheet
    dashboard = workbook.create_sheet(
        "Executive Summary"
    )

    # Export all remaining DataFrames
    for sheet_name, dataframe in sheets.items():

        dataframe.to_excel(
            writer,
            sheet_name=sheet_name,
            index=False
        )

        ws = workbook[sheet_name]

        format_worksheet(ws)

    # 11. Configure dashboard layout
    dashboard.sheet_view.showGridLines = False

    dashboard.column_dimensions["A"].width = 34
    dashboard.column_dimensions["B"].width = 18
    dashboard.column_dimensions["C"].width = 22
    dashboard.column_dimensions["D"].width = 26
    dashboard.column_dimensions["E"].width = 18
    dashboard.column_dimensions["F"].width = 15

    dashboard.merge_cells("A1:F1")
    dashboard["A1"] = "MAINBRIDGE BANK AG"

    dashboard["A1"].font = Font(
        size=22,
        bold=True,
        color=WHITE
    )

    dashboard["A1"].fill = PatternFill(
        "solid",
        fgColor=NAVY
    )

    dashboard.row_dimensions[1].height = 38

    dashboard.merge_cells("A2:F2")

    dashboard["A2"] = (
        "Regulatory Intelligence & AML Gap Analysis"
    )

    dashboard["A2"].font = Font(
        size=14,
        bold=True,
        color=NAVY
    )

    dashboard.row_dimensions[2].height = 26

    # 12. Add key performance indicators
    metrics = [
        ("Regulatory expectations", len(requirements)),
        ("Internal controls", len(controls)),
        ("High-priority findings", int(high_priority)),
        ("Verified source excerpts",
         verified_count / len(requirements)),
        ("Hybrid Recall@1",
         float(hybrid_metrics["recall_at_1"])),
        ("Hybrid Recall@3",
         float(hybrid_metrics["recall_at_3"]))
    ]

    for row_number, (label, value) in enumerate(
        metrics,
        start=4
    ):

        dashboard.cell(row_number, 1, label)
        dashboard.cell(row_number, 2, value)

        dashboard.cell(row_number, 1).font = Font(
            bold=True,
            color=NAVY
        )

        dashboard.cell(row_number, 2).font = Font(
            size=16,
            bold=True,
            color=NAVY
        )

        dashboard.cell(row_number, 2).fill = PatternFill(
            "solid",
            fgColor=BLUE
        )

        dashboard.row_dimensions[row_number].height = 25

    for row_number in [7, 8, 9]:
        dashboard.cell(
            row_number, 2
        ).number_format = "0.0%"

    # 13. Add coverage summary table
    dashboard["A12"] = "Documented coverage"
    dashboard["B12"] = "Baseline"
    dashboard["C12"] = "Draft readiness"

    coverage_categories = [
        "Full",
        "Partial",
        "Not demonstrated",
        "Pending applicability"
    ]

    for row_number, category in enumerate(
        coverage_categories,
        start=13
    ):

        dashboard.cell(row_number, 1, category)

        for column_number, scope in enumerate(
            ["Baseline", "Draft readiness"],
            start=2
        ):

            value = (
                coverage_summary
                .reindex(
                    index=coverage_categories,
                    columns=["Baseline", "Draft readiness"],
                    fill_value=0
                )
                .loc[category, scope]
            )

            dashboard.cell(
                row_number,
                column_number,
                int(value)
            )

    # 14. Add remediation priority table
    dashboard["A19"] = "Remediation priority"
    dashboard["B19"] = "Baseline"
    dashboard["C19"] = "Draft readiness"

    priorities = [
        "High",
        "Medium",
        "Low",
        "Scope review"
    ]

    for row_number, priority in enumerate(
        priorities,
        start=20
    ):

        dashboard.cell(row_number, 1, priority)

        for column_number, scope in enumerate(
            ["Baseline", "Draft readiness"],
            start=2
        ):

            value = (
                priority_summary
                .reindex(
                    index=priorities,
                    columns=["Baseline", "Draft readiness"],
                    fill_value=0
                )
                .loc[priority, scope]
            )

            dashboard.cell(
                row_number,
                column_number,
                int(value)
            )

    # 15. Add model evaluation table
    model_headers = [
        "Model",
        "Recall@1",
        "Recall@3",
        "MRR@3"
    ]

    for column_number, header in enumerate(
        model_headers,
        start=1
    ):
        dashboard.cell(26, column_number, header)

    for row_number, (_, model_row) in enumerate(
        evaluation.iterrows(),
        start=27
    ):

        dashboard.cell(
            row_number, 1, model_row["model"]
        )

        dashboard.cell(
            row_number, 2,
            float(model_row["recall_at_1"])
        ).number_format = "0.0%"

        dashboard.cell(
            row_number, 3,
            float(model_row["recall_at_3"])
        ).number_format = "0.0%"

        dashboard.cell(
            row_number, 4,
            float(model_row["mrr_at_3"])
        ).number_format = "0.0000"

    # Format dashboard table headers
    for header_row, number_of_columns in [
        (12, 3),
        (19, 3),
        (26, 4)
    ]:

        for column_number in range(
            1, number_of_columns + 1
        ):

            cell = dashboard.cell(
                header_row,
                column_number
            )

            cell.font = Font(
                bold=True,
                color=WHITE
            )

            cell.fill = PatternFill(
                "solid",
                fgColor=NAVY
            )

        dashboard.row_dimensions[
            header_row
        ].height = 25

    # 16. Create coverage chart
    coverage_chart = BarChart()

    coverage_chart.type = "bar"
    coverage_chart.grouping = "stacked"
    coverage_chart.overlap = 100
    coverage_chart.title = "Documented coverage"
    coverage_chart.x_axis.title = None
    coverage_chart.y_axis.title = "Number of expectations"

    coverage_chart.x_axis.tickLblPos = "nextTo"
    coverage_chart.y_axis.tickLblPos = "nextTo"

    coverage_chart.x_axis.delete = False
    coverage_chart.y_axis.delete = False

    coverage_chart.legend.position = "b"

    coverage_chart.add_data(
        Reference(
            dashboard,
            min_col=2,
            max_col=3,
            min_row=12,
            max_row=16
        ),
        titles_from_data=True
    )

    coverage_chart.set_categories(
        Reference(
            dashboard,
            min_col=1,
            min_row=13,
            max_row=16
        )
    )

    coverage_chart.width = 18
    coverage_chart.height = 9

    dashboard.add_chart(coverage_chart, "H4")

    # 17. Create remediation priority chart
    priority_chart = BarChart()

    priority_chart.type = "bar"
    priority_chart.grouping = "stacked"
    priority_chart.overlap = 100
    priority_chart.title = "Remediation priorities"
    priority_chart.x_axis.title = None
    priority_chart.y_axis.title = "Number of expectations"

    priority_chart.x_axis.tickLblPos = "nextTo"
    priority_chart.y_axis.tickLblPos = "nextTo"

    priority_chart.x_axis.delete = False
    priority_chart.y_axis.delete = False

    priority_chart.legend.position = "b"

    priority_chart.add_data(
        Reference(
            dashboard,
            min_col=2,
            max_col=3,
            min_row=19,
            max_row=23
        ),
        titles_from_data=True
    )

    priority_chart.set_categories(
        Reference(
            dashboard,
            min_col=1,
            min_row=20,
            max_row=23
        )
    )

    priority_chart.width = 18
    priority_chart.height = 9

    dashboard.add_chart(priority_chart, "H22")

    # 18. Add important limitations
    notes = [
        "IMPORTANT ASSESSMENT LIMITATIONS",
        "All bank information and control data are synthetic.",
        "Historical AMLA draft expectations are assessed separately.",
        "Similarity scores do not establish regulatory compliance.",
        "Control implementation and effectiveness have not been tested.",
        "Model evaluation uses eight preliminary reference pairs.",
        "All findings require qualified human validation."
    ]

    for row_number, note in enumerate(
        notes,
        start=32
    ):

        dashboard.merge_cells(
            start_row=row_number,
            start_column=1,
            end_row=row_number,
            end_column=6
        )

        cell = dashboard.cell(row_number, 1, note)

        cell.font = Font(
            size=11,
            bold=(row_number == 32),
            color=NAVY
        )

        cell.alignment = Alignment(wrap_text=True)

        dashboard.row_dimensions[row_number].height = 22

# 19. Display final report summary
print("=== EXCEL REPORT GENERATED ===")

print("Regulatory expectations:", len(requirements))
print("Internal controls:", len(controls))
print("High-priority findings:", high_priority)
print("Remediation actions:", len(roadmap))
print("Worksheets:", len(sheets) + 1)

print("\nReport location:")
print(REPORT_FILE)

print("\nReport generation completed successfully.")