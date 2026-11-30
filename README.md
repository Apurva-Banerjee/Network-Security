# 🛡️ Network Security — End-to-End Phishing Detection MLOps System

![Python](https://img.shields.io/badge/Python-3.11-3776AB?logo=python&logoColor=white)
![FastAPI](https://img.shields.io/badge/FastAPI-0.1.0-009688?logo=fastapi&logoColor=white)
![Scikit-Learn](https://img.shields.io/badge/Scikit--Learn-ML_Pipeline-F7931E?logo=scikitlearn&logoColor=white)
![MongoDB Atlas](https://img.shields.io/badge/MongoDB-Atlas_ETL-47A248?logo=mongodb&logoColor=white)
![MLflow](https://img.shields.io/badge/MLflow_%26_DagsHub-Experiment_Tracking-0194E2?logo=mlflow&logoColor=white)
![Docker](https://img.shields.io/badge/Docker-Containerized-2496ED?logo=docker&logoColor=white)
![AWS](https://img.shields.io/badge/AWS-S3_%7C_ECR_%7C_EC2-FF9900?logo=amazonaws&logoColor=white)
![GitHub Actions](https://img.shields.io/badge/GitHub_Actions-CI%2FCD-2088FF?logo=githubactions&logoColor=white)

An end-to-end, production-grade **Machine Learning & MLOps system** engineered to detect malicious **phishing websites** from structural URL, SSL/TLS, HTML/JavaScript DOM, and domain reputation signals.

This project implements the full lifecycle of a modern enterprise ML application: **automated ETL ingestion into MongoDB Atlas**, a **modular 4-stage training pipeline** (Data Ingestion, Statistical Data Validation & Drift Detection, KNN-Imputed Data Transformation, and Multi-Model GridSearch Training), **experiment tracking via MLflow & DagsHub**, **artifact/model versioning in Amazon S3**, a **FastAPI web service** for on-demand retraining and batch CSV inference, and **automated CI/CD deployment** using **GitHub Actions, Docker, Amazon ECR, and AWS EC2**.

---

## Table of Contents

1. [Problem Statement & Business Objective](#1-problem-statement--business-objective)
2. [Dataset & Feature Engineering Overview](#2-dataset--feature-engineering-overview)
3. [End-to-End System Architecture](#3-end-to-end-system-architecture)
4. [Repository Structure & Module Responsibilities](#4-repository-structure--module-responsibilities)
5. [Deep Dive: How Every Component Is Built & Its Purpose](#5-deep-dive-how-every-component-is-built--its-purpose)
   - [Cross-Cutting Infrastructure (Logging, Exceptions, Packaging, Entities)](#51-cross-cutting-infrastructure)
   - [Stage 0: ETL Pipeline (`push_data.py` -> MongoDB Atlas)](#52-stage-0-etl-pipeline-push_datapy)
   - [Stage 1: Data Ingestion (`data_ingestion.py`)](#53-stage-1-data-ingestion-data_ingestionpy)
   - [Stage 2: Data Validation & KS Drift Detection (`data_validation.py`)](#54-stage-2-data-validation--ks-drift-detection-data_validationpy)
   - [Stage 3: Data Transformation & KNN Imputation (`data_transformation.py`)](#55-stage-3-data-transformation--knn-imputation-data_transformationpy)
   - [Stage 4: Model Trainer, GridSearchCV & MLflow Tracking (`model_trainer.py`)](#56-stage-4-model-trainer-gridsearchcv--mlflow-tracking-model_trainerpy)
   - [Stage 5: Cloud Artifact & Model Synchronization (`training_pipeline.py` & `s3_syncer.py`)](#57-stage-5-cloud-artifact--model-synchronization-training_pipelinepy--s3_syncerpy)
   - [Stage 6: FastAPI Application & Batch Prediction Service (`app.py`)](#58-stage-6-fastapi-application--batch-prediction-service-apppy)
6. [Model Performance & Benchmark Results](#6-model-performance--benchmark-results)
7. [Local Setup & Execution Guide](#7-local-setup--execution-guide)
8. [Docker Containerization](#8-docker-containerization)
9. [Complete Cloud Deployment & CI/CD Pipeline (GitHub Actions + Docker + AWS ECR + AWS EC2)](#9-complete-cloud-deployment--cicd-pipeline-github-actions--docker--aws-ecr--aws-ec2)

---

## 1. Problem Statement & Business Objective

### What Problem Does This Project Solve?
**Phishing** remains one of the most pervasive cybersecurity attack vectors worldwide, serving as the primary entry point for credential harvesting, financial fraud, ransomware delivery, and corporate network compromise. Attackers clone legitimate banking, SaaS, and e-commerce portals while disguising malicious links through URL shorteners, IP-based hosts, misleading subdomains, Punycode/prefix-suffix tricks, and client-side DOM manipulation.

Traditional **static blacklist/denylist approaches** fail against modern phishing campaigns because:
- Phishing domains are ephemeral — attackers spin up thousands of fresh domains daily that live for only hours (**zero-day phishing URLs**).
- A single syntactic tweak to a URL bypasses exact-match signature lists.
- Manual security review cannot scale to enterprise network traffic volumes.

### How This System Addresses It
Instead of relying on static domain blacklists, **Network Security** treats phishing detection as a **supervised binary classification problem** over intrinsic structural, cryptographic, behavioral, and reputation properties of a webpage/URL:
1. **Proactive Zero-Day Detection**: Evaluates 30 behavioral and structural indicators (such as SSL certificate trust state, anchor URL mismatches, Server Form Handlers, WHOIS domain age, and iframe/right-click obfuscation) to flag previously unseen phishing sites.
2. **Automated Drift-Aware Retraining**: Phishing tactics evolve over time. Built-in schema validation and **Kolmogorov-Smirnov statistical data drift detection** monitor feature distribution shifts between reference and incoming splits, while the `/train` API endpoint triggers full pipeline retraining from MongoDB Atlas and pushes versioned artifacts to AWS S3.
3. **High-Throughput Batch Screening**: Security analysts and upstream URL scanners can submit bulk CSV logs to the `/predict` endpoint and immediately receive row-level phishing classifications both as rendered HTML tables and downloadable CSV reports.

---

## 2. Dataset & Feature Engineering Overview

The raw dataset is located at `Network_Data/phisingData.csv` and validated against the formal contract in `data_schema/schema.yaml`.

### Dataset Summary
| Property | Value |
| :--- | :--- |
| **Source File** | `Network_Data/phisingData.csv` |
| **Total Records** | **11,055** website instances |
| **Total Columns** | **31** (`30` predictive features + `1` target column `Result`) |
| **Data Types** | All `int64` numerical indicators (defined in `data_schema/schema.yaml`) |
| **Raw Class Distribution** | **Legitimate (`+1`)**: `6,157` (`55.7%`) · **Phishing (`-1`)**: `4,898` (`44.3%`) |
| **Transformed Target Encoding** | **`1`** = Legitimate / Safe Website · **`0`** = Phishing / Malicious Website (`-1` mapped to `0`) |
| **Train / Test Split** | **80% Train** (`8,844` rows) / **20% Test** (`2,211` rows) |

### Feature Value Convention
Each of the 30 input features is encoded using discrete rule-based security heuristics:
- **`1`** — Characteristic aligns with a **legitimate** website.
- **`0`** — Characteristic is **suspicious / borderline** (used in ternary features).
- **`-1`** — Characteristic strongly indicates a **phishing** website.

### Complete 30-Feature Taxonomy (`data_schema/schema.yaml`)

#### 1. Address Bar & URL Lexical Features (12 Features)
| # | Feature Name | Values | Cybersecurity Signal Captured |
| :- | :--- | :---: | :--- |
| 1 | `having_IP_Address` | `{-1, 1}` | Checks if raw IPv4/hex IP is used in place of a domain name (`http://125.98.3.123/login`). |
| 2 | `URL_Length` | `{-1, 0, 1}` | Long URLs (`>= 54` or `> 75` chars) are used to hide the true domain or bury redirect parameters. |
| 3 | `Shortining_Service` | `{-1, 1}` | Detects URL shorteners (`bit.ly`, `tinyurl`) masking the destination host. |
| 4 | `having_At_Symbol` | `{-1, 1}` | Browsers ignore everything preceding `@` in a URL, letting attackers spoof leading text. |
| 5 | `double_slash_redirecting` | `{-1, 1}` | Presence of `//` past position 7 indicates open URL redirection to an external site. |
| 6 | `Prefix_Suffix` | `{-1, 1}` | Hyphens (`-`) added to domain names (e.g., `paypal-secure.com`) mimic trusted brands. |
| 7 | `having_Sub_Domain` | `{-1, 0, 1}` | Counts subdomain depth (1 vs. 2 vs. 3+ dots after stripping `www.` and ccTLD). |
| 8 | `SSLfinal_State` | `{-1, 0, 1}` | Combines HTTPS usage, Certificate Authority (CA) trustworthiness, and certificate age. |
| 9 | `Domain_registeration_length` | `{-1, 1}` | Phishing domains are typically registered for `<= 1` year rather than multi-year terms. |
| 10 | `Favicon` | `{-1, 1}` | Favicon loaded from an external domain differing from the address bar host indicates cloning. |
| 11 | `port` | `{-1, 1}` | Checks whether non-standard or unencrypted ports outside standard `80`/`443` are exposed. |
| 12 | `HTTPS_token` | `{-1, 1}` | Detects deceptive `"https"` substrings placed inside the domain part (`http://https-bank.com`). |

#### 2. Abnormal Request, Anchor & Form Features (6 Features)
| # | Feature Name | Values | Cybersecurity Signal Captured |
| :- | :--- | :---: | :--- |
| 13 | `Request_URL` | `{-1, 1}` | Fraction of embedded images/videos/scripts loaded from the same domain vs. external hosts. |
| 14 | `URL_of_Anchor` | `{-1, 0, 1}` | Percentage of `<a>` tags pointing to a different domain or non-navigational `#`/`javascript:void(0)`. |
| 15 | `Links_in_tags` | `{-1, 0, 1}` | Proportion of `<meta>`, `<script>`, and `<link>` tags referencing the same domain. |
| 16 | `SFH` | `{-1, 0, 1}` | **Server Form Handler**: empty/`about:blank` (`-1`) or cross-domain (`0`) form `action` targets. |
| 17 | `Submitting_to_email` | `{-1, 1}` | Detects forms exfiltrating credentials directly via `mailto:` or PHP `mail()`. |
| 18 | `Abnormal_URL` | `{-1, 1}` | Checks whether the hostname matches the registered WHOIS identity record. |

#### 3. HTML & JavaScript Client-Side Obfuscation Features (5 Features)
| # | Feature Name | Values | Cybersecurity Signal Captured |
| :- | :--- | :---: | :--- |
| 19 | `Redirect` | `{0, 1}` | Number of HTTP/client redirects (`>= 2` redirects indicates chaining to evade scanners). |
| 20 | `on_mouseover` | `{-1, 1}` | JavaScript `onMouseOver` handlers rewriting the browser status bar to spoof link destinations. |
| 21 | `RightClick` | `{-1, 1}` | Disabling context menus (`event.button == 2`) to prevent users from inspecting page source. |
| 22 | `popUpWidnow` | `{-1, 1}` | Pop-up windows prompting for text/credential inputs rather than standard page forms. |
| 23 | `Iframe` | `{-1, 1}` | Invisible borderless `<iframe>` overlays used to frame legitimate content over credential traps. |

#### 4. Domain Age, DNS & External Web Reputation Features (7 Features)
| # | Feature Name | Values | Cybersecurity Signal Captured |
| :- | :--- | :---: | :--- |
| 24 | `age_of_domain` | `{-1, 1}` | WHOIS domain age (`< 6` months is strongly correlated with throwaway phishing domains). |
| 25 | `DNSRecord` | `{-1, 1}` | Missing or unresolvable DNS/WHOIS records for the queried host. |
| 26 | `web_traffic` | `{-1, 0, 1}` | Website traffic ranking tier (phishing sites have negligible or unranked organic traffic). |
| 27 | `Page_Rank` | `{-1, 1}` | Global PageRank authority score (`< 0.2` indicates low link authority). |
| 28 | `Google_Index` | `{-1, 1}` | Whether the URL/domain is indexed by Google Search. |
| 29 | `Links_pointing_to_page` | `{-1, 0, 1}` | Number of external backlinks pointing to the webpage (`0` backlinks indicates freshly minted page). |
| 30 | `Statistical_report` | `{-1, 1}` | Whether the host IP or domain belongs to top known phishing ASN/IP blocks (PhishTank/StopBadware). |

---

## 3. End-to-End System Architecture

The system is architected into three decoupled operational planes:
1. **ETL Layer**: Extracts raw tabular CSV data, converts rows into JSON documents, and loads them into **MongoDB Atlas** (`NetworkSecurity.NetworkData`).
2. **Modular MLOps Training Pipeline**: Sequentially executes `Data Ingestion -> Data Validation -> Data Transformation -> Model Trainer`, passing strongly typed **Config** and **Artifact** dataclasses between stages, tracking metrics in **MLflow / DagsHub**, and syncing versioned artifacts + production models to **Amazon S3**.
3. **Serving & CI/CD Deployment Plane**: Exposes `/train` and `/predict` via **FastAPI**, packaged as a **Docker** image, automatically tested, pushed to **Amazon ECR**, and deployed to an **AWS EC2** self-hosted runner via **GitHub Actions**.

```mermaid
flowchart TD
    subgraph ETL["1. ETL Pipeline (push_data.py)"]
        CSV["Local Raw Dataset (Network_Data/phisingData.csv)"] -->|"Read & Clean csv_to_json_converter()"| JSON["JSON Document Records"]
        JSON -->|"pymongo + certifi TLS insert_data_mongodb()"| MONGO[("MongoDB Atlas (NetworkSecurity.NetworkData)")]
    end

    subgraph PIPELINE["2. Modular ML Training Pipeline (TrainingPipeline)"]
        MONGO -->|"Export Collection (Drop _id, 'na' to NaN)"| DI["Data Ingestion (Feature Store + 80/20 Split)"]
        DI -->|"DataIngestionArtifact (train.csv, test.csv)"| DV["Data Validation (Schema Check + KS Drift Report)"]
        SCHEMA["data_schema/schema.yaml"] -.->|"31 int64 Columns"| DV
        DV -->|"DataValidationArtifact (validated CSVs + report.yaml)"| DT["Data Transformation (Target -1 to 0 + KNNImputer k=3)"]
        DT -->|"DataTransformationArtifact (train.npz, test.npz, preprocessor.pkl)"| MT["Model Trainer (6 Classifiers + 3-Fold GridSearchCV)"]
        MT -->|"Track Params, F1/Precision/Recall"| MLFLOW[("DagsHub / MLflow + Local SQLite Fallback")]
        MT -->|"Bundle Preprocessor + Best Model"| FINAL["Production Model Registry (final_model/model.pkl & preprocessor.pkl)"]
    end

    subgraph CLOUD["3. Cloud Storage & Serving"]
        PIPELINE -->|"S3Syncer (aws s3 sync)"| S3[("Amazon S3 Bucket (artifact/{timestamp} & final_model/{timestamp})")]
        FINAL -->|"Loaded by NetworkModel"| API["FastAPI Service (app.py: /docs | /train | /predict)"]
    end
```

---

## 4. Repository Structure & Module Responsibilities

```text
Network-Security/
├── .github/
│   └── workflows/
│       └── main.yml                 # 3-stage GitHub Actions CI/CD workflow (CI -> ECR -> EC2)
├── Network_Data/
│   └── phisingData.csv              # Raw dataset (11,055 rows x 31 columns)
├── data_schema/
│   └── schema.yaml                  # Column names & int64 type contract for DataValidation
├── final_model/
│   ├── model.pkl                    # Latest production classifier (RandomForestClassifier)
│   └── preprocessor.pkl             # Fitted sklearn Pipeline with KNNImputer(n_neighbors=3)
├── networksecurity/                 # Core installable Python package
│   ├── __init__.py
│   ├── cloud/
│   │   └── s3_syncer.py             # AWS CLI wrapper for bi-directional S3 folder sync
│   ├── components/
│   │   ├── data_ingestion.py        # MongoDB fetch -> Feature Store -> 80/20 Train/Test split
│   │   ├── data_validation.py       # Schema column verification + SciPy KS two-sample drift test
│   │   ├── data_transformation.py   # Target mapping (-1->0) + KNNImputer Pipeline + .npz export
│   │   └── model_trainer.py         # 6-model GridSearchCV + MLflow/DagsHub tracking + NetworkModel
│   ├── constants/
│   │   └── training_pipeline/
│   │       └── __init__.py          # Centralized pipeline constants, paths, thresholds & bucket names
│   ├── entity/
│   │   ├── config_entity.py         # Timestamped configuration classes for every pipeline stage
│   │   └── artifact_entity.py       # Immutable @dataclass contracts passed between stages
│   ├── exception/
│   │   └── exception.py             # Custom NetworkSecurityException with file & line traceback
│   ├── logging/
│   │   └── logger.py                # Timestamped file logger writing to logs/<timestamp>/
│   ├── pipeline/
│   │   ├── training_pipeline.py     # End-to-end orchestrator + AWS S3 artifact/model sync
│   │   └── batch_prediction.py      # Placeholder module for standalone batch jobs
│   └── utils/
│       ├── main_utils/
│       │   └── utils.py             # YAML I/O, pickle/NumPy serialization, GridSearchCV evaluator
│       └── ml_utils/
│           ├── metric/
│           │   └── classification_metric.py  # F1, Precision, and Recall calculator
│           └── model/
│               └── estimator.py     # NetworkModel wrapper combining Preprocessor + Classifier
├── templates/
│   └── table.html                   # Jinja2 HTML template rendering batch prediction tables
├── valid_data/
│   └── test.csv                     # Sample unlabeled 30-feature CSV for testing POST /predict
├── prediction_output/
│   └── output.csv                   # Generated CSV containing input features + predicted_column
├── push_data.py                     # Standalone ETL script: CSV -> JSON -> MongoDB Atlas
├── main.py                          # Local CLI entry point to execute the 4-stage ML pipeline
├── app.py                           # FastAPI web server (/docs, /train, /predict)
├── test_mongodb.py                  # Connectivity health-check script for MongoDB Atlas
├── Dockerfile                       # Production container image (Python 3.11 + AWS CLI + Uvicorn)
├── requirements.txt                 # Project Python dependencies
└── setup.py                         # Setuptools package definition for networksecurity
```

---

## 5. Deep Dive: How Every Component Is Built & Its Purpose

### 5.1 Cross-Cutting Infrastructure

Every production ML system needs consistent observability, error reporting, and configuration contracts before any model code runs:

- **Packaging (`setup.py` & `requirements.txt`)**: `setup.py` uses `setuptools.find_packages()` to package `networksecurity` as a first-class installable module (`Network Security v0.0.1`), allowing clean absolute imports (`from networksecurity.components...`) across scripts, API routes, and Docker containers without `PYTHONPATH` hacks.
- **Custom Exception Handling (`networksecurity/exception/exception.py`)**: `NetworkSecurityException` wraps standard Python exceptions using `sys.exc_info()` to extract the **exact script filename**, **line number**, and **root error message**:
  ```text
  Error occurred in python script name [<file>] at line number [<line>] error message [<msg>]
  ```
- **Structured Logging (`networksecurity/logging/logger.py`)**: Automatically creates timestamped log files (`%m_%d_%Y_%H_%M_%S.log`) inside `logs/` recording execution timestamps, line numbers, logger names, and severity levels across every pipeline run.
- **Centralized Constants & Entities (`constants/training_pipeline/__init__.py`, `config_entity.py`, `artifact_entity.py`)**:
  - **Constants** eliminate hardcoded magic strings/numbers across the codebase (e.g., `TARGET_COLUMN = "Result"`, `DATA_INGESTION_TRAIN_TEST_SPLIT_RATIO = 0.2`, `KNNImputer n_neighbors = 3`, `TRAINING_BUCKET_NAME = "networksecurity33435"`).
  - **Config Entities** (`TrainingPipelineConfig`, `DataIngestionConfig`, `DataValidationConfig`, `DataTransformationConfig`, `ModelTrainerConfig`) dynamically construct isolated, timestamped run directories (`Artifacts/<MM_DD_YYYY_HH_MM_SS>/...`) so every training run is 100% reproducible and never overwrites historical runs.
  - **Artifact Entities** (`@dataclass` objects) enforce strict input/output contracts between components — each stage consumes only the upstream stage's artifact and its own config.

---

### 5.2 Stage 0: ETL Pipeline (`push_data.py`)

**Purpose**: Decouples raw flat-file collection from ML training by establishing **MongoDB Atlas** as a cloud-hosted central NoSQL source of truth.

```mermaid
flowchart LR
    A["Network_Data/phisingData.csv (11,055 Rows)"] -->|"pd.read_csv() + reset_index()"| B["DataFrame Cleaning"]
    B -->|"data.T.to_json().values()"| C["List of 11,055 JSON Dicts"]
    C -->|"MongoClient(MONGO_DB_URL, tlsCAFile=certifi.where())"| D[("MongoDB Atlas (NetworkSecurity.NetworkData)")]
```

**How It Is Built (`NetworkDataExtract` class)**:
1. **TLS-Verified Connection**: Connects to MongoDB Atlas via `MONGO_DB_URL` (loaded from `.env`) using `certifi.where()` as the trusted SSL/TLS Certificate Authority bundle to prevent handshake errors across Windows/Linux/Docker environments.
2. **Extract & Transform (`csv_to_json_converter`)**: Reads `Network_Data/phisingData.csv` into Pandas, resets the index, transposes and serializes each row into a native Python dictionary (`[{"having_IP_Address": -1, "URL_Length": 1, ...}, ...]`).
3. **Load (`insert_data_mongodb`)**: Bulk-inserts all `11,055` JSON documents into database `NetworkSecurity`, collection `NetworkData` via `col.insert_many(records)`.

---

### 5.3 Stage 1: Data Ingestion (`data_ingestion.py`)

**Purpose**: Pulls live documents from MongoDB Atlas into a versioned local **Feature Store** and creates isolated training and testing datasets for the current pipeline run.

```mermaid
flowchart LR
    DB[("MongoDB Atlas (NetworkSecurity.NetworkData)")] -->|"1. export_collection_as_dataframe()"| DF["Clean Pandas DataFrame"]
    DF -->|"2. export_data_into_feature_store()"| FS["Artifacts/{ts}/data_ingestion/feature_store/phisingData.csv"]
    DF -->|"3. split_data_as_train_test() (80/20)"| SPLIT["Artifacts/{ts}/data_ingestion/ingested/train.csv & test.csv"]
    SPLIT -->|"4. Return"| ART["DataIngestionArtifact"]
```

**How It Is Built (`DataIngestion` class)**:
1. `export_collection_as_dataframe()`: Queries all records from `NetworkSecurity.NetworkData`, converts them to a Pandas `DataFrame`, drops MongoDB's internal `_id` ObjectId column, and standardizes literal `"na"` strings into `np.nan`.
2. `export_data_into_feature_store()`: Snapshots the complete raw DataFrame to `Artifacts/<timestamp>/data_ingestion/feature_store/phisingData.csv` so the exact dataset state used for that training run is permanently archived.
3. `split_data_as_train_test()`: Splits the dataset using `train_test_split` (`test_size=0.20`), writes `train.csv` (`8,844` rows) and `test.csv` (`2,211` rows) under `ingested/`, and emits `DataIngestionArtifact`.

---

### 5.4 Stage 2: Data Validation & KS Drift Detection (`data_validation.py`)

**Purpose**: Acts as a quality gate ensuring corrupted schemas or silent statistical distribution shifts are caught and logged before feature engineering or model training begins.

```mermaid
flowchart TD
    IN["DataIngestionArtifact (train.csv, test.csv)"] --> READ["Read Train & Test CSVs"]
    SCHEMA["data_schema/schema.yaml (31 Expected Columns)"] --> COL["Validate Column Count (len == 31)"]
    READ --> COL
    COL -->|"Mismatch"| ERR["Raise NetworkSecurityException"]
    COL -->|"Valid"| DRIFT["Detect Dataset Drift: scipy.stats.ks_2samp(train[col], test[col])"]
    DRIFT --> REPORT["Write YAML Drift Report (drift_report/report.yaml)"]
    DRIFT --> VALID["Save Validated Splits (validated/train.csv & test.csv)"]
    VALID --> OUT["DataValidationArtifact"]
```

**How It Is Built (`DataValidation` class)**:
1. **Schema Verification (`validate_number_of_columns`)**: Reads `data_schema/schema.yaml` and verifies both `train.csv` and `test.csv` contain all 31 expected columns. Any mismatch immediately halts the pipeline with a `NetworkSecurityException`.
2. **Statistical Data Drift Detection (`detect_dataset_drift`)**: Runs the non-parametric **Two-Sample Kolmogorov-Smirnov (`ks_2samp`) test** on every feature column comparing `base_df` (`train.csv`) against `current_df` (`test.csv`) at significance threshold $\alpha = 0.05$:
   - If `p_value >= 0.05`: Distributions match (`drift_status: False`).
   - If `p_value < 0.05`: Statistically significant distribution shift detected (`drift_status: True`).
3. **Drift Reporting & Artifact Generation**: Writes per-column `p_value` and `drift_status` to `Artifacts/<timestamp>/data_validation/drift_report/report.yaml`, exports validated CSVs to `validated/`, and returns `DataValidationArtifact`.

---

### 5.5 Stage 3: Data Transformation & KNN Imputation (`data_transformation.py`)

**Purpose**: Prepares clean, numerical, leak-free NumPy feature matrices and persists a reusable preprocessing pipeline for downstream training and real-time API inference.

**How It Is Built (`DataTransformation` class)**:
1. **Feature/Target Separation & Label Normalization**:
   - Drops `Result` from input feature DataFrames (`X_train`, `X_test` -> 30 features).
   - Remaps target labels `Result` from `{-1, 1}` to `{0, 1}` (`replace(-1, 0)`) for compatibility with standard binary classification metrics and probability estimators.
2. **Nearest-Neighbor Missing Value Imputation (`KNNImputer`)**:
   - Instead of naive mean/median imputation (which distorts discrete `{-1, 0, 1}` security indicators), builds a `scikit-learn` `Pipeline` containing `KNNImputer(missing_values=np.nan, n_neighbors=3, weights="uniform")`.
   - When a feature value is missing (`NaN`), `KNNImputer` locates the **3 closest website samples** in the 30-dimensional feature space and imputes from their values.
   - **Strict Anti-Leakage Discipline**: Calls `.fit()` **exclusively** on `input_feature_train_df`, then `.transform()` on both training and test inputs.
3. **Artifact & Production Preprocessor Persistence**:
   - Concatenates transformed `X` and `y` (`np.c_[X_transformed, y]`) and saves compressed binary arrays (`train.npz`, `test.npz`).
   - Saves the fitted `preprocessor` pipeline both inside the run's `Artifacts/<timestamp>/data_transformation/` folder and to `final_model/preprocessor.pkl`.

---

### 5.6 Stage 4: Model Trainer, GridSearchCV & MLflow Tracking (`model_trainer.py`)

**Purpose**: Benchmarks multiple machine learning families via cross-validated hyperparameter search, tracks experiments in **MLflow / DagsHub**, and packages the winning classifier alongside its preprocessor into an atomic `NetworkModel` inference object.

```mermaid
flowchart TD
    NPZ["Load train.npz & test.npz"] --> SPLIT["Slice X_train, y_train, X_test, y_test"]
    SPLIT --> GRID["evaluate_models() — 3-Fold GridSearchCV across 6 Classifiers"]
    GRID --> BEST["Select Highest-Scoring Model & Refit with Best Hyperparameters"]
    BEST --> METRIC["Compute ClassificationMetricArtifact (F1, Precision, Recall)"]
    METRIC --> TRACK["track_mlflow() -> DagsHub MLflow (Fallback: sqlite:///mlflow.db)"]
    BEST --> WRAP["Bundle NetworkModel(preprocessor, best_model)"]
    WRAP --> SAVE1["Artifacts/{ts}/model_trainer/trained_model/model.pkl"]
    WRAP --> SAVE2["final_model/model.pkl"]
```

**How It Is Built (`ModelTrainer` class)**:
1. **Multi-Algorithm Hyperparameter Search (`evaluate_models` in `utils.py`)**: Tunes **6 classifiers** using 3-fold `GridSearchCV`:
   - **Random Forest**: `criterion` (`gini`, `entropy`, `log_loss`), `max_features` (`sqrt`, `log2`, `None`)
   - **Gradient Boosting**: `loss`, `learning_rate` (`0.001`–`0.1`), `subsample` (`0.6`–`0.9`), `criterion`, `max_features`
   - **Decision Tree**: `criterion`, `splitter` (`best`, `random`), `max_features`
   - **Logistic Regression**: Multi-solver grids (`lbfgs`, `newton-cg`, `sag`, `liblinear`, `saga`) across regularization strengths `C` (`0.1`–`100.0`) and `l1_ratio`
   - **KNN Classifier**: `n_neighbors` (`3, 5, 7, 9`), `weights` (`uniform`, `distance`), `algorithm` (`auto`, `ball_tree`, `kd_tree`, `brute`)
   - **AdaBoost Classifier**: `n_estimators` (`50, 100, 150`), `learning_rate` (`0.01, 0.1, 1.0`)
2. **Classification Evaluation (`get_classification_score`)**: Computes **F1-Score**, **Precision**, and **Recall** on both training and test splits (`ClassificationMetricArtifact`).
3. **Resilient Experiment Tracking (`track_mlflow`)**:
   - Connects to **DagsHub** (`Apurva-Banerjee/Network-Security`) with `mlflow=True` under experiment `"Network-Security-Phishing-Detection"`.
   - **Offline Resilience**: If DagsHub is unreachable or credentials are absent, automatically falls back to local SQLite tracking (`sqlite:///mlflow.db`) without crashing training!
   - Logs winning model name, full `get_params()` dictionary, train/test F1, Precision, Recall, and the serialized `sklearn` model artifact.
4. **Unified Inference Wrapper (`NetworkModel` in `estimator.py`)**:
   - Combines `preprocessor` and `best_model` into a single object whose `.predict(X)` method runs `preprocessor.transform(X)` followed by `model.predict(X_transformed)` — guaranteeing zero training-serving skew.
   - Exports to both `Artifacts/<timestamp>/model_trainer/trained_model/model.pkl` and `final_model/model.pkl`.

---

### 5.7 Stage 5: Cloud Artifact & Model Synchronization (`training_pipeline.py` & `s3_syncer.py`)

**Purpose**: Acts as the **Model Pusher / Artifact Store**, persisting ephemeral container/local filesystem outputs to durable **Amazon S3** cloud storage.

**How It Is Built (`TrainingPipeline` & `S3Syncer`)**:
- `TrainingPipeline.run_pipeline()` orchestrates Stages 1–4 sequentially and then invokes two cloud synchronization hooks via `S3Syncer` (`aws s3 sync`):
  1. `sync_artifacts_dir_to_s3()`: Uploads the entire timestamped run directory (feature store, ingested splits, YAML drift report, `.npz` arrays, and trained `NetworkModel`) to:
     ```text
     s3://networksecurity33435/artifact/<MM_DD_YYYY_HH_MM_SS>
     ```
  2. `sync_saved_model_dir_to_s3()`: Uploads `final_model/` (`model.pkl` and `preprocessor.pkl`) to:
     ```text
     s3://networksecurity33435/final_model/<MM_DD_YYYY_HH_MM_SS>
     ```

---

### 5.8 Stage 6: FastAPI Application & Batch Prediction Service (`app.py`)

**Purpose**: Exposes a lightweight, CORS-enabled RESTful API and interactive Swagger UI for triggering pipeline retraining and serving batch CSV phishing predictions.

#### API Endpoints
| Method | Endpoint | Purpose & Behavior |
| :---: | :--- | :--- |
| `GET` | `/` | Automatically redirects browsers (`RedirectResponse`) to interactive Swagger UI (`/docs`). |
| `GET` | `/docs` | Interactive OpenAPI documentation where users can trigger training or upload CSV files directly. |
| `GET` | `/train` | Instantiates `TrainingPipeline().run_pipeline()`, executing full MongoDB ingestion -> validation -> transformation -> training -> MLflow logging -> AWS S3 sync. |
| `POST` | `/predict` | Accepts multipart `UploadFile` (`.csv`), strips accidental `Result` or `Unnamed: 0` columns, runs `NetworkModel.predict()`, appends `predicted_column` (`1.0` = Legitimate, `0.0` = Phishing), saves `prediction_output/output.csv`, and renders an HTML table via `templates/table.html`. |

**Smart Model Resolution (`get_inference_model()`)**:
When `POST /predict` is called, `app.py` first loads `final_model/model.pkl` + `final_model/preprocessor.pkl`. If `final_model/` is missing, it automatically searches `Artifacts/*/model_trainer/trained_model/*` sorted by modification time (`mtime`) to load the latest trained artifact seamlessly.

---

## 6. Model Performance & Benchmark Results

Recorded directly from tracked runs in the `Network-Security-Phishing-Detection` MLflow experiment (`mlflow.db`):

| Winning Model | Key Tuned Hyperparameters | Split | F1-Score | Precision | Recall |
| :--- | :--- | :---: | :---: | :---: | :---: |
| **Random Forest Classifier** | `n_estimators=100`, `criterion='entropy'`, `max_features='log2'`, `bootstrap=True` | **Train (80%)** | **99.14%** | **98.89%** | **99.39%** |
| **Random Forest Classifier** | `n_estimators=100`, `criterion='entropy'`, `max_features='log2'`, `bootstrap=True` | **Test (20%)** | **97.78%** | **97.27%** | **98.29%** |

- **High Recall (`98.29%`)** ensures minimal false negatives while maintaining **97.27% Precision** so legitimate websites are rarely blocked.
- Minimal train-to-test gap (`1.36%` F1 difference) confirms strong generalization across unseen websites without severe overfitting.

---

## 7. Local Setup & Execution Guide

### Prerequisites
- **Python 3.11**
- **MongoDB Atlas** account & cluster connection URI
- *(Optional)* **AWS CLI** configured if running `TrainingPipeline` with S3 sync (`app.py`'s `/train` route)

### Step 1: Clone Repository & Create Virtual Environment
```bash
git clone https://github.com/Apurva-Banerjee/Network-Security.git
cd Network-Security

# Create and activate virtual environment
python -m venv venv

# Windows (PowerShell)
.\venv\Scripts\Activate.ps1
# Linux / macOS
source venv/bin/activate
```

### Step 2: Install Dependencies & Local Package
```bash
pip install --upgrade pip
pip install -r requirements.txt
pip install -e .
```

### Step 3: Configure Environment Variables (`.env`)
Create a `.env` file in the project root:
```env
MONGO_DB_URL="mongodb+srv://<DB_USERNAME>:<DB_PASSWORD>@<CLUSTER_URI>.mongodb.net/?retryWrites=true&w=majority"
AWS_ACCESS_KEY_ID="<YOUR_AWS_ACCESS_KEY_ID>"
AWS_SECRET_ACCESS_KEY="<YOUR_AWS_SECRET_ACCESS_KEY>"
AWS_REGION="us-east-1"
```

### Step 4: Seed MongoDB Atlas via the ETL Script
Run the one-time ETL script to convert `Network_Data/phisingData.csv` into JSON documents and populate `NetworkSecurity.NetworkData`:
```bash
python push_data.py
# Expected output: Number of records inserted into MongoDB: 11055
```

### Step 5: Run the Local Training Pipeline (`main.py`)
To run Data Ingestion, Data Validation, Data Transformation, and Model Training locally (without requiring AWS S3 sync):
```bash
python main.py
```
This populates timestamped artifacts under `Artifacts/<timestamp>/`, updates `final_model/model.pkl` & `final_model/preprocessor.pkl`, and logs metrics to DagsHub / `mlflow.db`.

To inspect logged MLflow runs locally:
```bash
mlflow ui --backend-store-uri sqlite:///mlflow.db
# Open http://127.0.0.1:5000 in your browser
```

### Step 6: Launch the FastAPI Server (`app.py`)
```bash
python app.py
# Or directly with Uvicorn:
uvicorn app:app --host 0.0.0.0 --port 8000 --reload
```
- Open **`http://localhost:8000`** (auto-redirects to **`http://localhost:8000/docs`**).
- Test **`POST /predict`** by uploading `valid_data/test.csv` — inspect the rendered HTML table or open `prediction_output/output.csv`.

---

## 8. Docker Containerization

The `Dockerfile` builds a lean, production-ready container image:
- **Base Image**: `python:3.11-slim-bookworm` with `PYTHONDONTWRITEBYTECODE=1` and `PYTHONUNBUFFERED=1`.
- **AWS CLI Integration**: Installs `awscli` via `apt-get` (`--no-install-recommends`) so `S3Syncer` can execute `aws s3 sync` inside the container when `/train` is invoked.
- **Optimized Layer Caching**: Copies `requirements.txt`, `setup.py`, and `networksecurity/` before the rest of the repository so Docker caches dependency installation across code changes.
- **Runtime**: Exposes port `8000` and launches `uvicorn app:app --host 0.0.0.0 --port 8000`.

### Build and Run Locally with Docker
```bash
# Build image
docker build -t networksecurity:latest .

# Run container (mapping host port 8080 -> container port 8000)
docker run -d \
  -p 8080:8000 \
  --name networksecurity \
  --env-file .env \
  networksecurity:latest
```
Access the containerized Swagger UI at **`http://localhost:8080/docs`**.

---

## 9. Complete Cloud Deployment & CI/CD Pipeline (GitHub Actions + Docker + AWS ECR + AWS EC2)

The production deployment automates testing, container image building, registry publishing, and live server rollout through `.github/workflows/main.yml`.

### CI/CD & AWS Cloud Deployment Architecture

```mermaid
flowchart LR
    DEV["Developer (git push origin main)"] -->|"Triggers Workflow (ignores README.md)"| CI

    subgraph GHA["GitHub Actions (.github/workflows/main.yml)"]
        CI["Job 1: Continuous Integration (ubuntu-latest: Python 3.11 + pytest)"]
        CD_BUILD["Job 2: Continuous Delivery (ubuntu-latest: AWS Auth + Docker Build & Push)"]
        CD_DEPLOY["Job 3: Continuous Deployment (self-hosted EC2: Pull ECR & Docker Run)"]
        CI -->|"Needs CI Pass"| CD_BUILD
        CD_BUILD -->|"Needs Image Push"| CD_DEPLOY
    end

    CD_BUILD -->|"docker push"| ECR[("Amazon ECR (networkssecurity:latest)")]
    ECR -->|"docker pull"| EC2

    subgraph AWS["AWS Cloud Infrastructure"]
        EC2["AWS EC2 Ubuntu Instance (Self-Hosted Runner, Port 8080 -> 8000)"]
        S3_CLOUD[("Amazon S3 (Artifacts & Models)")]
        EC2 <-->|"aws s3 sync"| S3_CLOUD
    end

    EC2 <-->|"TLS Connection"| ATLAS[("MongoDB Atlas")]
    USER["End User / Security Analyst"] -->|"HTTP :8080/docs & /predict"| EC2
```

*(Note: Because the image in Amazon ECR is a standard OCI container exposing port `8000`, it can also be deployed serverlessly via **AWS App Runner** in addition to the **AWS EC2** self-hosted runner workflow below.)*

---

### Step-by-Step AWS & GitHub Actions Setup

#### Step 1: Create AWS IAM User & Attach Policies
In the **AWS IAM Console**, create a programmatic IAM user (with Access Key & Secret Key) and attach the following policies:
1. `AmazonEC2ContainerRegistryFullAccess` — Allows GitHub Actions and EC2 to authenticate, push, and pull Docker images from Amazon ECR.
2. `AmazonEC2FullAccess` — Manages EC2 compute operations.
3. `AmazonS3FullAccess` — Enables `S3Syncer` inside the container to sync `Artifacts/` and `final_model/` to Amazon S3.

#### Step 2: Provision Amazon S3 Bucket & Amazon ECR Repository
1. **Amazon S3**: Create an S3 bucket in your target region (e.g., `us-east-1`) matching `TRAINING_BUCKET_NAME` in `networksecurity/constants/training_pipeline/__init__.py` (`networksecurity33435` or your custom bucket name).
2. **Amazon ECR**: Create a **Private Repository** named `networkssecurity` in `us-east-1` and copy its URI:
   ```text
   <YOUR_AWS_ACCOUNT_ID>.dkr.ecr.us-east-1.amazonaws.com/networkssecurity
   ```

#### Step 3: Launch AWS EC2 Instance & Configure Security Group
1. Launch an **Ubuntu Server (22.04 / 24.04 LTS)** EC2 instance (recommended: `t2.medium` or `t3.medium` so GridSearchCV training and Docker have ample RAM).
2. In the EC2 **Security Group -> Inbound Rules**, allow:
   - **SSH (`22`)** — Your IP (for terminal administration)
   - **HTTP (`80`)** & **HTTPS (`443`)** — `0.0.0.0/0`
   - **Custom TCP (`8080`)** — `0.0.0.0/0` *(Required: host port `8080` maps to container Uvicorn port `8000`)*

#### Step 4: Install Docker Engine on the AWS EC2 Instance
SSH into your Ubuntu EC2 instance and execute the following commands:
```bash
# Optional: Update system packages
sudo apt-get update -y
sudo apt-get upgrade -y

# Required: Download and install official Docker Engine
curl -fsSL https://get.docker.com -o get-docker.sh
sudo sh get-docker.sh

# Grant non-root 'ubuntu' user permission to run Docker commands (required by GitHub runner)
sudo usermod -aG docker ubuntu
newgrp docker

# Verify Docker is active
docker --version
```

#### Step 5: Register AWS EC2 as a GitHub Actions Self-Hosted Runner
1. Navigate to your GitHub Repository -> **Settings -> Actions -> Runners -> New self-hosted runner**.
2. Select **Linux** (`x64`) and execute the generated download and configuration commands on your EC2 terminal (`mkdir actions-runner && cd actions-runner`, download tarball, `./config.sh --url ... --token ...`).
   - Accept the default `self-hosted` label so Job 3 (`runs-on: self-hosted`) matches automatically.
3. Start the runner (or install it as a persistent background systemd service so it survives SSH disconnects):
   ```bash
   sudo ./svc.sh install
   sudo ./svc.sh start
   ```
   Confirm the runner status shows **Idle (Green)** under **Settings -> Actions -> Runners**.

#### Step 6: Configure GitHub Repository Secrets
Navigate to **GitHub Repository -> Settings -> Secrets and variables -> Actions -> New repository secret** and add:

| Secret Name | Example / Format | Purpose in CI/CD & Runtime |
| :--- | :--- | :--- |
| `AWS_ACCESS_KEY_ID` | `AKIA...` | Authenticates GitHub Actions with ECR and injects S3 credentials into EC2 container. |
| `AWS_SECRET_ACCESS_KEY` | `<your-secret-key>` | Paired secret key for IAM authentication. |
| `AWS_REGION` | `us-east-1` | Target AWS region for ECR login and S3 bucket operations. |
| `ECR_REPOSITORY_NAME` | `networkssecurity` | Name of the private Amazon ECR repository receiving `:latest` images. |
| `AWS_ECR_LOGIN_URI` | `<ACCOUNT_ID>.dkr.ecr.us-east-1.amazonaws.com/networkssecurity` | Full ECR registry URI reference for manual/CLI reference. |
| `MONGO_DB_URL` | `mongodb+srv://<user>:<pass>@cluster.mongodb.net/` | Passed into the EC2 Docker container (`-e MONGO_DB_URL=...`) for live `/train` & DB access. |

---

### How the 3-Stage GitHub Actions Workflow (`.github/workflows/main.yml`) Works

Whenever code is pushed or a Pull Request is opened against `main` (excluding `README.md`-only edits via `paths-ignore`):

1. **Job 1 — Continuous Integration (`integration` on `ubuntu-latest`)**:
   - Checks out repository code (`actions/checkout@v4`) and configures Python `3.11` with pip caching (`actions/setup-python@v5`).
   - Installs `requirements.txt` and `pytest`.
   - Executes `pytest --maxfail=1 --disable-warnings -q || [ $? -eq 5 ]` — failing immediately if any unit test breaks while gracefully permitting exit code `5` (no tests collected yet).

2. **Job 2 — Continuous Delivery (`build-and-push-ecr-image` on `ubuntu-latest`)**:
   - Triggered **only** on `push` to `main` after `integration` succeeds (`needs: integration`).
   - Configures AWS IAM credentials (`aws-actions/configure-aws-credentials@v4`) and authenticates with Amazon ECR (`aws-actions/amazon-ecr-login@v2`).
   - Builds the production Docker image (`docker build -t $ECR_REGISTRY/$ECR_REPOSITORY:latest .`) and pushes it directly to Amazon ECR.

3. **Job 3 — Continuous Deployment (`continuous-deployment` on `self-hosted` EC2)**:
   - Triggered automatically on your **AWS EC2 self-hosted runner** once the ECR image push finishes (`needs: build-and-push-ecr-image`).
   - Gracefully stops and removes any running `networksecurity` container (`docker rm -f networksecurity || true`) and reclaims disk space (`docker system prune -af`).
   - Logs into Amazon ECR from EC2 and pulls `$ECR_REGISTRY/$ECR_REPOSITORY:latest`.
   - Launches the updated container in detached mode, mapping EC2 port `8080` to container port `8000` (`-p 8080:8000 --ipc="host"`) and securely injecting `AWS_ACCESS_KEY_ID`, `AWS_SECRET_ACCESS_KEY`, `AWS_REGION`, and `MONGO_DB_URL` environment variables:
     ```bash
     docker run -d \
       -p 8080:8000 \
       --ipc="host" \
       --name=networksecurity \
       -e AWS_ACCESS_KEY_ID="${{ secrets.AWS_ACCESS_KEY_ID }}" \
       -e AWS_SECRET_ACCESS_KEY="${{ secrets.AWS_SECRET_ACCESS_KEY }}" \
       -e AWS_REGION="${{ secrets.AWS_REGION }}" \
       -e MONGO_DB_URL="${{ secrets.MONGO_DB_URL }}" \
       $ECR_REGISTRY/$ECR_REPOSITORY:latest
     ```

### Accessing the Live Deployed Application
Once all three GitHub Actions jobs show green checkmarks, open your browser to:
- **Interactive API Docs (Swagger UI)**: `http://<EC2-PUBLIC-IPV4>:8080/docs`
- **Trigger Cloud Retraining + S3 Sync**: `http://<EC2-PUBLIC-IPV4>:8080/train`
- **Batch Phishing Prediction**: Upload a CSV (such as `valid_data/test.csv`) to `POST http://<EC2-PUBLIC-IPV4>:8080/predict`

---

## 👤 Author & License

- **Author**: Apurva Banerjee (`banerjeeapurv84@gmail.com`)
- **License**: Licensed under the terms in `LICENSE`.
