# Automated-Vehicle-Claims-Triage
# Smart Claims Triage — Medallion & Vision Pipeline on Databricks

An end-to-end insurance claims data engineering and machine learning project built on **Databricks**. It combines a **Medallion Architecture (`Bronze → Silver → Gold`)**, **Auto Loader / Delta Live Tables (DLT)**, a fine-tuned **ResNet-50** computer vision model registered in **Unity Catalog** via **MLflow**, and a **SQL rule engine** for automated claims triage.

---

## Aim of the Project

To demonstrate a clean, reproducible, end-to-end workflow that automatically ingests insurance claim records and damage photos, classifies damage severity (`ok`, `minor`, `major`), and routes claims into prioritized action buckets—turning raw, unstructured inputs into validated, BI-ready triage tables.

---

## What It Does

1. **Ingests raw data (Bronze):** Auto Loader streams raw claim records and image metadata from Unity Catalog Volumes (`smart_claims_dev.landing.raw_data`) into Bronze Delta tables.
2. **Cleans & standardizes (Silver):** Transforms raw records, normalizes fields, and prepares structured claim data and image paths for downstream scoring.
3. **Curates Gold tables (Gold):** Materializes analytics-ready Delta tables for ML inference and reporting.
4. **Classifies claim damage (Computer Vision + MLOps):** Fine-tunes `microsoft/resnet-50` on labeled images (`ok`, `minor`, `major`), tracks runs and artifacts in MLflow, registers the model to Unity Catalog as `smart_claims_dev.gold.claims_damage_level`, and promotes version `1` to the `@prod` alias.
5. **Triages claims (SQL Rule Engine):** Combines structured claim data with ML damage predictions to materialize actionable triage tables (`claim_insights` and `claim_insights_bi`).
6. **Validates outputs:** Runs post-pipeline sanity and data-quality checks against Gold outputs.
7. **Orchestrates the workflow:** `jobs/smart_claims_medallion_e2e.yml` documents the end-to-end task sequence.

---

## Repository Structure

```text
smart-claims-triage/
├── pipelines/
│   ├── bronze_autoloader.py       # Auto Loader ingestion into Bronze layer
│   ├── silver_transformer.py      # Cleaning & standardization (Silver)
│   └── gold_transforms.py         # Gold layer DLT / transform logic
├── notebooks/
│   ├── claims_damage_cv_mlflow_uc.ipynb  # ResNet-50 fine-tuning, MLflow & UC registration
│   ├── rule_engine.ipynb          # SQL triage logic -> claim_insights & claim_insights_bi
│   └── validate_gold.ipynb        # Post-pipeline data quality validation
├── jobs/
│   └── smart_claims_medallion_e2e.yml    # Sanitized Databricks Job workflow blueprint
├── docs/
│   └── confusion_matrix.png       # Model evaluation visual (56 images)
├── .gitignore
├── LICENSE                        # MIT License
└── README.md
