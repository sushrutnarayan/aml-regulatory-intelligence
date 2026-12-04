from pathlib import Path
import shutil
import subprocess
import sys
import pandas as pd

# 1. Define project paths
BASE_DIR = Path(__file__).resolve().parent.parent

RUN_DIR = (
    BASE_DIR
    / "data/processed/scenarios/kyc_event_driven"
)

BASELINE_DIR = RUN_DIR / "baseline"
SCENARIO_DIR = RUN_DIR / "revised"

# Protect existing scenario results
if RUN_DIR.exists():
    raise SystemExit(
        "Scenario already exists. "
        "Use a new scenario folder name."
    )

BASELINE_DIR.mkdir(parents=True)
SCENARIO_DIR.mkdir(parents=True)

# 2. Preserve baseline results
baseline_files = [
    "data/processed/gap_analysis.csv",
    "data/processed/model_evaluation_summary.csv",
    "data/bank/internal_controls.csv",
    "data/regulatory/analyst_reviews.csv",
    "reports/MainBridge_AML_Gap_Analysis.xlsx"
]

for filename in baseline_files:

    source = BASE_DIR / filename

    shutil.copy2(
        source,
        BASELINE_DIR / source.name
    )

# 3. Copy bank and regulatory input datasets
shutil.copytree(
    BASE_DIR / "data/bank",
    SCENARIO_DIR / "data/bank"
)

shutil.copytree(
    BASE_DIR / "data/regulatory",
    SCENARIO_DIR / "data/regulatory"
)

processed_dir = SCENARIO_DIR / "data/processed"
processed_dir.mkdir(parents=True)

# Regulatory expectations remain unchanged
shutil.copy2(
    BASE_DIR
    / "data/processed/regulatory_expectations.csv",
    processed_dir / "regulatory_expectations.csv"
)

# 4. Copy the existing analytical scripts
scripts = [
    "tfidf_matching.py",
    "semantic_matching.py",
    "hybrid_matching.py",
    "evaluate_models.py",
    "gap_analysis.py",
    "generate_report.py"
]

scenario_src = SCENARIO_DIR / "src"
scenario_src.mkdir()

for script in scripts:

    shutil.copy2(
        BASE_DIR / "src" / script,
        scenario_src / script
    )

# 5. Modify control C004 in the scenario only
control_file = (
    SCENARIO_DIR / "data/bank/internal_controls.csv"
)

controls = pd.read_csv(
    control_file,
    keep_default_na=False
)

control_mask = controls["control_id"] == "C004"

assert control_mask.sum() == 1

new_description = (
    "Kundeninformationen werden in Abhängigkeit "
    "von der Risikoklasse in regelmäßigen "
    "Abständen aktualisiert. Bei risikorelevanten "
    "Ereignissen werden die relevanten Kundendaten "
    "überprüft und bei Bedarf aktualisiert. "
    "Dazu zählen Änderungen der Eigentümerstruktur, "
    "der Geschäftstätigkeit und auffällige "
    "Transaktionsmuster."
)

controls.loc[
    control_mask,
    "control_description"
] = new_description

controls.loc[
    control_mask,
    "frequency"
] = "Periodic and event-driven"

controls.to_csv(
    control_file,
    index=False
)

# 6. Record the revised human assessment
review_file = (
    SCENARIO_DIR
    / "data/regulatory/analyst_reviews.csv"
)

reviews = pd.read_csv(
    review_file,
    keep_default_na=False
)

review_mask = (
    reviews["requirement_id"] == "BAFIN-011"
)

assert review_mask.sum() == 1

reviews.loc[
    review_mask,
    "documented_coverage"
] = "Full"

reviews.loc[
    review_mask,
    "gap_description"
] = (
    "Die periodische und anlassbezogene "
    "Aktualisierung ist nun in der "
    "Kontrollbeschreibung berücksichtigt. "
    "Die Umsetzung ist noch nicht geprüft."
)

reviews.loc[
    review_mask,
    "recommended_action"
] = (
    "Umsetzung und Nachweise der "
    "anlassbezogenen Aktualisierung prüfen."
)

reviews.to_csv(
    review_file,
    index=False
)

# 7. Execute the complete analytical pipeline
for script in scripts:

    print(f"\nRunning scenario: {script}")

    subprocess.run(
        [
            sys.executable,
            str(scenario_src / script)
        ],
        cwd=SCENARIO_DIR,
        check=True
    )

# 8. Load baseline and revised gap results
before = pd.read_csv(
    BASELINE_DIR / "gap_analysis.csv"
)

after = pd.read_csv(
    processed_dir / "gap_analysis.csv"
)

comparison_columns = [
    "requirement_id",
    "documented_coverage",
    "remediation_priority",
    "evidence_status",
    "implementation_effectiveness"
]

comparison = before[
    comparison_columns
].merge(
    after[comparison_columns],
    on="requirement_id",
    suffixes=("_before", "_after"),
    validate="one_to_one"
)

# 9. Identify changes in coverage and priority
changed = comparison[
    (
        comparison["documented_coverage_before"]
        != comparison["documented_coverage_after"]
    )
    |
    (
        comparison["remediation_priority_before"]
        != comparison["remediation_priority_after"]
    )
]

# 10. Export the impact analysis
comparison.to_csv(
    RUN_DIR / "change_comparison.csv",
    index=False
)

# 11. Display results
print("\n=== CONTROL CHANGE IMPACT ===")

print("Modified control: C004")

print(
    "Expectations with changed assessments:",
    len(changed)
)

print(changed[[
    "requirement_id",
    "documented_coverage_before",
    "documented_coverage_after",
    "remediation_priority_before",
    "remediation_priority_after"
]].to_string(index=False))

print("\n=== COVERAGE BEFORE ===")
print(before["documented_coverage"].value_counts())

print("\n=== COVERAGE AFTER ===")
print(after["documented_coverage"].value_counts())

print("\nScenario directory:")
print(RUN_DIR)

print("\nOriginal assessment preserved.")
print("Change simulation completed successfully.")