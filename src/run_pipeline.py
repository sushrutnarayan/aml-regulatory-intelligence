from pathlib import Path
from datetime import datetime
import shutil
import subprocess
import sys
import tempfile
import time
import sqlite3

# 1. Define project directory
BASE_DIR = Path(__file__).resolve().parent.parent

RUNS_DIR = BASE_DIR / "data/processed/pipeline_runs"
RUNS_DIR.mkdir(parents=True, exist_ok=True)

# 2. Define pipeline execution order
scripts = [
    "extract_documents.py",
    "clean_documents.py",
    "build_requirements.py",
    "tfidf_matching.py",
    "semantic_matching.py",
    "hybrid_matching.py",
    "evaluate_models.py",
    "gap_analysis.py",
    "generate_report.py",
    "simulate_control_change.py",
    "register_new_publication.py",
    "compare_regulatory_versions.py",
    "regulatory_impact.py",
    "build_database.py"
]

# 3. Check required input files
pdf_files = [
    "data/raw/bafin_aua_2025.pdf",
    "data/raw/amla_draft_2026.pdf",
    "data/raw/versions/amla_final_2026.pdf"
]

for filename in pdf_files:
    if not (BASE_DIR / filename).is_file():
        raise FileNotFoundError(filename)

for script in scripts:
    if not (BASE_DIR / "src" / script).is_file():
        raise FileNotFoundError(script)

# 4. Create a unique execution directory
timestamp = datetime.now().strftime("%Y%m%d_%H%M%S")

WORKSPACE = Path(tempfile.mkdtemp(
    prefix=f"run_{timestamp}_",
    dir=RUNS_DIR
))

print("=== PIPELINE EXECUTION ===", flush=True)
print("Workspace:", WORKSPACE, flush=True)

# 5. Copy original input datasets
for folder in [
    "data/bank",
    "data/regulatory"
]:

    shutil.copytree(
        BASE_DIR / folder,
        WORKSPACE / folder
    )

# Copy regulatory PDFs
for filename in pdf_files:

    destination = WORKSPACE / filename

    destination.parent.mkdir(
        parents=True,
        exist_ok=True
    )

    shutil.copy2(
        BASE_DIR / filename,
        destination
    )

# 6. Copy analytical scripts
workspace_src = WORKSPACE / "src"
workspace_src.mkdir()

for script in scripts:

    shutil.copy2(
        BASE_DIR / "src" / script,
        workspace_src / script
    )

(WORKSPACE / "data/processed").mkdir(
    parents=True,
    exist_ok=True
)

# 7. Start execution timer
start_time = time.perf_counter()

log_file = WORKSPACE / "pipeline_execution.log"

# 8. Execute all pipeline stages
with log_file.open("w", encoding="utf-8") as log:

    for number, script in enumerate(scripts, start=1):

        message = (
            f"\n[{number}/{len(scripts)}] "
            f"Running {script}"
        )

        print(message, flush=True)

        log.write(message + "\n")
        log.flush()

        result = subprocess.run(
            [
                sys.executable,
                str(workspace_src / script)
            ],
            cwd=WORKSPACE,
            stdout=log,
            stderr=subprocess.STDOUT
        )

        if result.returncode != 0:

            raise SystemExit(
                f"Pipeline failed at {script}. "
                f"See log: {log_file}"
            )

        print("Completed successfully.")

# 9. Verify generated database
db_file = (
    WORKSPACE / "data/processed/aml_intelligence.db"
)

if not db_file.is_file():
    raise FileNotFoundError(db_file)

conn = sqlite3.connect(db_file)

integrity = conn.execute(
    "PRAGMA integrity_check"
).fetchone()[0]

foreign_key_errors = conn.execute(
    "PRAGMA foreign_key_check"
).fetchall()

assessment_count = conn.execute(
    "SELECT COUNT(*) FROM assessments"
).fetchone()[0]

matching_count = conn.execute(
    "SELECT COUNT(*) FROM ai_matches"
).fetchone()[0]

conn.close()

assert integrity == "ok"
assert not foreign_key_errors

# 10. Verify Excel reports
original_report = (
    WORKSPACE
    / "reports/MainBridge_AML_Gap_Analysis.xlsx"
)

revised_report = (
    WORKSPACE
    / "data/processed/scenarios/kyc_event_driven"
    / "revised/reports/MainBridge_AML_Gap_Analysis.xlsx"
)

assert original_report.is_file()
assert revised_report.is_file()

# 11. Calculate execution duration
elapsed = time.perf_counter() - start_time

# 12. Display final pipeline summary
print("\n=== PIPELINE COMPLETED ===")

print("Scripts executed:", len(scripts))
print("Assessment records:", assessment_count)
print("Matching records:", matching_count)

print("Database integrity:", integrity)
print("Foreign key violations:", len(foreign_key_errors))

print(f"Execution time: {elapsed:.2f} seconds")

print("\nOriginal Excel report:")
print(original_report)

print("\nRevised Excel report:")
print(revised_report)

print("\nSQLite database:")
print(db_file)

print("\nExecution log:")
print(log_file)

print("\nOriginal project files remain unchanged.")