from pathlib import Path
import sqlite3
import tempfile
import pandas as pd

# 1. Define project paths
BASE_DIR = Path(__file__).resolve().parent.parent

DATA = BASE_DIR / "data"
PROCESSED = DATA / "processed"

FINAL = PROCESSED / "scenarios/amla_final_2026"
KYC = PROCESSED / "scenarios/kyc_event_driven/revised"

DB_FILE = PROCESSED / "aml_intelligence.db"


# 2. Define helper functions
def read_csv(path):
    return pd.read_csv(path, keep_default_na=False)


def insert_records(conn, table, df, columns):

    # Convert empty and missing values to SQL NULL
    records = [
        tuple(
            None if pd.isna(value) or value == ""
            else value
            for value in row
        )
        for row in df[columns].itertuples(
            index=False, name=None
        )
    ]

    placeholders = ", ".join(["?"] * len(columns))
    column_names = ", ".join(columns)

    sql = (
        f"INSERT INTO {table} ({column_names}) "
        f"VALUES ({placeholders})"
    )

    conn.executemany(sql, records)


# 3. Create database in memory
conn = sqlite3.connect(":memory:")

# Enforce foreign key relationships
conn.execute("PRAGMA foreign_keys = ON")


# 4. Define relational database schema
conn.executescript("""
CREATE TABLE sources (
    source_id TEXT PRIMARY KEY,
    authority TEXT NOT NULL,
    title TEXT NOT NULL,
    version_date TEXT,
    publication_date TEXT,
    application_date TEXT,
    legal_status TEXT,
    source_url TEXT,
    sha256 TEXT
);

CREATE TABLE risks (
    risk_id TEXT PRIMARY KEY,
    risk_category TEXT NOT NULL,
    inherent_risk TEXT,
    residual_risk TEXT
);

CREATE TABLE requirements (
    requirement_id TEXT PRIMARY KEY,
    source_id TEXT NOT NULL,
    risk_id TEXT NOT NULL,
    section_reference TEXT,
    pdf_page_start INTEGER,
    pdf_page_end INTEGER,
    original_text TEXT,
    expectation TEXT NOT NULL,
    FOREIGN KEY (source_id)
        REFERENCES sources(source_id),
    FOREIGN KEY (risk_id)
        REFERENCES risks(risk_id)
);

CREATE TABLE assessment_runs (
    run_id TEXT PRIMARY KEY,
    description TEXT NOT NULL,
    retrieval_model TEXT NOT NULL
);

CREATE TABLE controls (
    run_id TEXT,
    control_id TEXT,
    risk_id TEXT NOT NULL,
    control_name TEXT,
    control_description TEXT,
    owner TEXT,
    evidence_status TEXT,
    PRIMARY KEY (run_id, control_id),
    FOREIGN KEY (run_id)
        REFERENCES assessment_runs(run_id),
    FOREIGN KEY (risk_id)
        REFERENCES risks(risk_id)
);

CREATE TABLE assessments (
    run_id TEXT,
    requirement_id TEXT,
    selected_control_id TEXT,
    assessment_scope TEXT,
    applicability TEXT,
    documented_coverage TEXT,
    remediation_priority TEXT,
    evidence_status TEXT,
    implementation_effectiveness TEXT,
    gap_description TEXT,
    recommended_action TEXT,
    review_status TEXT,
    PRIMARY KEY (run_id, requirement_id),
    FOREIGN KEY (run_id)
        REFERENCES assessment_runs(run_id),
    FOREIGN KEY (requirement_id)
        REFERENCES requirements(requirement_id),
    FOREIGN KEY (run_id, selected_control_id)
        REFERENCES controls(run_id, control_id)
);

CREATE TABLE ai_matches (
    run_id TEXT,
    requirement_id TEXT,
    control_id TEXT,
    rank INTEGER NOT NULL,
    retrieval_score REAL,
    PRIMARY KEY (run_id, requirement_id, control_id),
    FOREIGN KEY (run_id, requirement_id)
        REFERENCES assessments(run_id, requirement_id),
    FOREIGN KEY (run_id, control_id)
        REFERENCES controls(run_id, control_id)
);

CREATE TABLE regulatory_lineage (
    final_requirement_id TEXT PRIMARY KEY,
    draft_requirement_id TEXT,
    change_type TEXT,
    change_description TEXT,
    FOREIGN KEY (final_requirement_id)
        REFERENCES requirements(requirement_id),
    FOREIGN KEY (draft_requirement_id)
        REFERENCES requirements(requirement_id)
);
""")


# 5. Import regulatory sources
sources = pd.concat([
    read_csv(DATA / "regulatory/sources.csv"),
    read_csv(FINAL / "final_source_metadata.csv")
], ignore_index=True)

insert_records(conn, "sources", sources, [
    "source_id",
    "authority",
    "title",
    "version_date",
    "publication_date",
    "application_date",
    "legal_status",
    "source_url",
    "sha256"
])


# 6. Import risk assessment
risks = read_csv(DATA / "bank/risk_assessment.csv")

insert_records(conn, "risks", risks, [
    "risk_id",
    "risk_category",
    "inherent_risk",
    "residual_risk"
])


# 7. Import all regulatory expectations
original_requirements = read_csv(
    PROCESSED / "regulatory_expectations.csv"
)

final_requirements = read_csv(
    DATA / "regulatory/final_expectations.csv"
)

requirements = pd.concat([
    original_requirements,
    final_requirements
], ignore_index=True)

insert_records(conn, "requirements", requirements, [
    "requirement_id",
    "source_id",
    "risk_id",
    "section_reference",
    "pdf_page_start",
    "pdf_page_end",
    "original_text",
    "expectation"
])


# 8. Register assessment scenarios
runs = pd.DataFrame([
    ["original", "Original assessment", "Hybrid"],
    ["kyc_revised", "Event-driven KYC scenario", "Hybrid"],
    ["amla_final_pilot", "Final AMLA pilot", "Semantic"]
], columns=[
    "run_id",
    "description",
    "retrieval_model"
])

insert_records(conn, "assessment_runs", runs, [
    "run_id",
    "description",
    "retrieval_model"
])


# 9. Configure scenario input files
scenarios = [
    (
        "original",
        DATA / "bank/internal_controls.csv",
        PROCESSED / "gap_analysis.csv",
        PROCESSED / "hybrid_all_matches.csv",
        "hybrid_score"
    ),
    (
        "kyc_revised",
        KYC / "data/bank/internal_controls.csv",
        KYC / "data/processed/gap_analysis.csv",
        KYC / "data/processed/hybrid_all_matches.csv",
        "hybrid_score"
    ),
    (
        "amla_final_pilot",
        DATA / "bank/internal_controls.csv",
        FINAL / "regulatory_impact_assessment.csv",
        FINAL / "final_control_matches.csv",
        "semantic_similarity"
    )
]


# 10. Import each assessment scenario
for run_id, control_path, gap_path, match_path, score_col in scenarios:

    print("Importing:", run_id)

    controls = read_csv(control_path)
    gap = read_csv(gap_path)
    matches = read_csv(match_path)

    # Standardize column names
    gap = gap.rename(columns={
        "final_requirement_id": "requirement_id"
    })

    matches = matches.rename(columns={
        "final_requirement_id": "requirement_id",
        score_col: "retrieval_score"
    })

    # Assign the scenario identifier
    controls["run_id"] = run_id
    gap["run_id"] = run_id
    matches["run_id"] = run_id

    # Import control snapshots
    insert_records(conn, "controls", controls, [
        "run_id",
        "control_id",
        "risk_id",
        "control_name",
        "control_description",
        "owner",
        "evidence_status"
    ])

    # Import human gap assessments
    insert_records(conn, "assessments", gap, [
        "run_id",
        "requirement_id",
        "selected_control_id",
        "assessment_scope",
        "applicability",
        "documented_coverage",
        "remediation_priority",
        "evidence_status",
        "implementation_effectiveness",
        "gap_description",
        "recommended_action",
        "review_status"
    ])

    # Import AI-generated rankings
    insert_records(conn, "ai_matches", matches, [
        "run_id",
        "requirement_id",
        "control_id",
        "rank",
        "retrieval_score"
    ])


# 11. Import regulatory version relationships
lineage = read_csv(
    DATA / "regulatory/regulatory_change_reviews.csv"
)

insert_records(conn, "regulatory_lineage", lineage, [
    "final_requirement_id",
    "draft_requirement_id",
    "change_type",
    "change_description"
])


# 12. Validate database integrity
foreign_key_errors = conn.execute(
    "PRAGMA foreign_key_check"
).fetchall()

integrity = conn.execute(
    "PRAGMA integrity_check"
).fetchone()[0]

assert not foreign_key_errors
assert integrity == "ok"

conn.commit()


# 13. Display database inventory
tables = [
    "sources",
    "risks",
    "requirements",
    "assessment_runs",
    "controls",
    "assessments",
    "ai_matches",
    "regulatory_lineage"
]

print("\n=== DATABASE INVENTORY ===")

for table in tables:

    count = conn.execute(
        f"SELECT COUNT(*) FROM {table}"
    ).fetchone()[0]

    print(f"{table:25} {count}")


# 14. Save validated database to disk
with tempfile.TemporaryDirectory(
    dir=PROCESSED
) as temp_dir:

    temp_file = Path(temp_dir) / "database.db"

    disk_conn = sqlite3.connect(temp_file)

    conn.backup(disk_conn)

    disk_conn.close()

    temp_file.replace(DB_FILE)

conn.close()

print("\n=== DATABASE VALIDATION ===")

print("Integrity check:", integrity)
print("Foreign key violations:", len(foreign_key_errors))

print("\nDatabase location:")
print(DB_FILE)

print("\nDatabase created successfully.")