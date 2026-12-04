# Automated Regulatory Intelligence & AML Gap Analysis

An end-to-end Python-based proof of concept for AI-assisted
regulatory intelligence, AML gap analysis, regulatory change
management and remediation planning.

## 1. Business Problem

Financial institutions operate in an evolving regulatory
environment. Identifying relevant regulatory expectations,
mapping them to internal controls and assessing the impact
of regulatory changes can require substantial manual effort.

This project explores how natural language processing,
machine learning and structured banking data can support
these activities while retaining human regulatory judgment.

## 2. Fictional Case Study

MainBridge Bank AG is a fictional German commercial bank
serving retail and SME customers.

The synthetic bank framework includes:

- 120,000 retail customers
- 8,500 SME customers
- EUR 4.2 billion in total assets
- 650 employees
- 10 AML risk categories
- 12 internal controls
- Rule-based transaction monitoring
- KYC and customer due diligence
- PEP and sanctions screening

All institution-specific data are synthetic.

## 3. Regulatory Sources

The prototype processes selected expectations from:

- BaFin Auslegungs- und Anwendungshinweise zum GwG,
  July 2025
- AMLA consultation draft on ongoing monitoring of
  business relationships, June 2026
- AMLA final report on ongoing monitoring of business
  relationships under Article 26(5) AMLR, November 2026

The historical draft, BaFin baseline and final-version
readiness assessments are maintained separately.

Source metadata and document references are maintained
in the regulatory data directory.

## 4. System Architecture

    Regulatory PDFs + Synthetic Bank Data
                     |
                     v
          PDF Extraction and Cleaning
                     |
                     v
        Regulatory Expectation Register
                     |
                     v
         TF-IDF + Semantic Embeddings
                     |
                     v
          Hybrid Retrieval and Ranking
                     |
                     v
             Model Evaluation
                     |
                     v
          Human-Led AML Gap Assessment
                     |
                     v
          Regulatory Change Intelligence
                     |
                     v
         Excel Reporting + SQLite Database

## 5. Technical Methodology

### Document Processing

- PDF extraction using PyMuPDF
- Text normalization and preprocessing
- Manual expectation curation
- Source excerpt verification
- Regulatory version metadata
- SHA-256 document fingerprinting for the final AMLA report

### Natural Language Processing

Three retrieval approaches are compared:

1. TF-IDF with cosine similarity
2. Multilingual sentence embeddings
3. Hybrid retrieval using Reciprocal Rank Fusion
   and structured AML risk information

The semantic model is:

sentence-transformers/paraphrase-multilingual-MiniLM-L12-v2

The pretrained model produces 384-dimensional embeddings.

### Human-in-the-Loop Assessment

AI-generated rankings support control retrieval.

Regulatory assessments independently consider:

- Applicability
- Documented control coverage
- Evidence status
- Implementation effectiveness
- Residual risk
- Remediation priority

Similarity scores do not determine regulatory compliance.

### Regulatory Change Intelligence

The prototype supports:

- Regulatory version registration
- Semantic comparison between regulatory versions
- Human-reviewed change classification
- Internal control change simulation
- Before-and-after gap analysis
- Regulatory impact assessment
- Remediation roadmap updates

## 6. Experimental Results

### Baseline Retrieval Evaluation

| Model | Recall@1 | Recall@3 | MRR@3 |
|---|---:|---:|---:|
| TF-IDF | 50.0% | 50.0% | 0.5000 |
| Semantic | 37.5% | 87.5% | 0.5833 |
| Hybrid | 75.0% | 87.5% | 0.8125 |

Evaluation is based on eight preliminary human-labelled
requirement-control reference pairs.

### Baseline Gap Assessment

| Coverage | Expectations |
|---|---:|
| Full | 0 |
| Partial | 12 |
| Not demonstrated | 10 |
| Pending applicability | 2 |

The assessment identifies 10 high-priority preliminary
findings across the BaFin baseline and historical
AMLA draft scopes.

### Internal Control Change Simulation

An event-driven KYC update mechanism was added to
synthetic control C004.

The documented coverage of BAFIN-011 changed from
Partial to Full.

Implementation effectiveness remained untested.

The hybrid retrieval model retained its baseline
Recall@1 and Recall@3 results, while semantic Recall@3
decreased from 87.5% to 62.5%.

### Regulatory Version Comparison

Five selected final AMLA expectations were compared
against thirteen historical draft expectations.

Human-reviewed classifications:

- 3 amended expectations
- 1 unchanged expectation
- 1 new explicit provision

The model retrieved all four manually linked predecessors
at rank one.

This is a limited pilot, not a comprehensive comparison
of the regulatory publications.

### End-to-End Pipeline Results

| Metric | Result |
|---|---:|
| Regulatory publications | 3 |
| PDF pages processed | 236 |
| Unique curated expectations | 29 |
| Assessment scenarios | 3 |
| Assessment records | 53 |
| Requirement-control matching records | 636 |
| Regulatory version comparisons | 65 |
| Relational database tables | 8 |
| Foreign key violations | 0 |
| Processing stages | 14 |
| Observed pipeline runtime | 96.53 seconds |

Runtime was measured on the development Mac and excludes
manual regulatory curation and human assessment.

## 7. Technology Stack

- Python
- pandas
- NumPy
- PyMuPDF
- scikit-learn
- Sentence Transformers
- PyTorch
- openpyxl
- SQLite and SQL
- Git and GitHub

## 8. Repository Structure

    aml-regulatory-intelligence/
    |-- data/
    |   |-- bank/
    |   |-- regulatory/
    |   |-- raw/          # Local source PDFs
    |   |-- processed/    # Generated outputs
    |-- src/
    |-- reports/          # Generated Excel reports
    |-- requirements.txt
    |-- requirements-lock.txt
    |-- README.md
    |-- .gitignore

Downloaded PDFs and generated analytical outputs
are excluded from version control.

## 9. Installation

Clone the repository and create a virtual environment:

    python3 -m venv .venv
    source .venv/bin/activate
    python -m pip install -r requirements.txt

Development environment: Python 3.13 on macOS.

Obtain the original regulatory PDFs using the source
references in the regulatory data and registration script.

Place the PDFs in the following locations:

    data/raw/bafin_aua_2025.pdf
    data/raw/amla_draft_2026.pdf
    data/raw/versions/amla_final_2026.pdf

The pretrained embedding model is downloaded and
cached during initial execution.

## 10. Run the Complete Pipeline

    python src/run_pipeline.py

The pipeline creates an isolated execution workspace
containing input snapshots, generated analytical outputs,
Excel reports, a SQLite database and an execution log.

Each execution preserves the original project files
and previous pipeline results.

## 11. Generated Deliverables

- Management dashboard
- Regulatory expectation register
- AI matching results
- Regulatory gap assessment
- Remediation roadmap
- Model evaluation
- Regulatory change register
- Regulatory impact assessment
- Before-and-after control change comparison
- SQLite relational database
- Pipeline execution log

## 12. Limitations and Model Governance

- All bank information is synthetic.
- The regulatory expectation register is manually curated.
- Regulatory excerpts and expectations are not exhaustive.
- Model evaluation uses a small development dataset.
- Hybrid parameters have not been independently validated.
- Semantic similarity does not establish legal equivalence.
- Retrieval performance does not establish compliance.
- Implementation effectiveness has not been tested.
- Human assessments require qualified regulatory validation.
- The system does not autonomously discover new publications.
- The prototype is not a production transaction monitoring
  system or an automated compliance decision engine.

## 13. Future Enhancements

- Expanded regulatory expectation coverage
- Automated publication monitoring
- Independent model validation datasets
- Many-to-many risk and control relationships
- Versioned risk assessments
- Improved regulatory change detection
- Human review interface
- Model revision pinning and execution manifests
- Production-grade testing and access controls

## Disclaimer

This is an independent educational proof of concept.

It does not constitute legal advice, regulatory advice,
an audit opinion or an assessment of an actual institution.

The project is not affiliated with or endorsed by EY,
BaFin, AMLA or any financial institution.