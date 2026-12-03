import pandas as pd

# 1. Load the datasets
profile = pd.read_csv("data/bank/bank_profile.csv")
risks = pd.read_csv("data/bank/risk_assessment.csv")
controls = pd.read_csv("data/bank/internal_controls.csv")

# 2. Display dataset sizes
print("=== MAINBRIDGE BANK AG ===")
print("Bank profile records:", len(profile))
print("Risk categories:", len(risks))
print("Internal controls:", len(controls))

# 3. Preview the internal controls
print("\n=== INTERNAL CONTROLS ===")
print(controls[["control_id", "control_name"]].head())

# 4. Validate unique identifiers
print("\n=== DATA VALIDATION ===")
print("Unique profile IDs:", profile["profile_id"].is_unique)
print("Unique risk IDs:", risks["risk_id"].is_unique)
print("Unique control IDs:", controls["control_id"].is_unique)

valid_references = controls["risk_id"].isin(risks["risk_id"]).all()
print("Valid risk references:", valid_references)

# 5. Identify high residual risks
high_risks = risks[risks["residual_risk"] == "High"]

print("\n=== HIGH RESIDUAL RISKS ===")
print(high_risks[["risk_id", "risk_category"]].to_string(index=False))

# 6. Identify risks without mapped controls
unmapped_risks = risks[
    ~risks["risk_id"].isin(controls["risk_id"])
]

print("\n=== RISKS WITHOUT MAPPED CONTROLS ===")
print(unmapped_risks[["risk_id", "risk_category"]].to_string(index=False))

# 7. Count controls by documentation status
print("\n=== CONTROL DOCUMENTATION ===")
print(controls["evidence_status"].value_counts())