# Sentinel AI — Machine Learning Service

## Overview

This repository contains the Machine Learning service powering the Sentinel AI predictive maintenance platform.

The service provides AI capabilities required by the industrial intelligence platform, including:

- Remaining Useful Life (RUL) prediction
- Equipment degradation analysis
- Anomaly detection
- Failure risk assessment
- AI-assisted diagnosis
- Face recognition authentication support
- Inventory forecasting assistance


The service is implemented as an internal **FastAPI microservice** and communicates with the Sentinel AI backend through secured service-to-service communication.

The frontend applications do not communicate directly with this service. All requests are handled through the Spring Boot backend layer.


---

# Role in Sentinel AI Architecture

The Sentinel AI platform is composed of several independent applications:

```
Sentinel AI Platform

├── Sentinel AI Client Website
│
│   Public website
│   - Company presentation
│   - Service descriptions
│   - Contact interface
│
├── Sentinel Operations Dashboard
│
│   Angular enterprise dashboard
│   - Machine monitoring
│   - Alerts management
│   - Maintenance workflows
│   - AI insights visualization
│
├── Spring Boot Backend
│
│   Application backend
│   - Authentication
│   - Authorization
│   - Business logic
│   - API orchestration
│
└── Machine Learning Service
    (This Repository)

    - Predictive models
    - RUL estimation
    - Anomaly detection
    - AI diagnosis
    - Forecasting services
```


Communication flow:

```
Angular Dashboard

        |

Spring Boot Backend

        |

FastAPI ML Service

        |

Machine Learning Models
```


---

# AI Capabilities

## Predictive Maintenance Engine

The main objective of this service is to analyze industrial telemetry data and estimate machine health.

The prediction engine provides:

- Remaining Useful Life estimation
- Failure probability assessment
- Machine degradation tracking
- Maintenance risk indicators


The predictive model is trained using the official:

**NASA C-MAPSS FD001 turbofan degradation dataset**

This dataset contains real degradation trajectories from simulated aircraft engines and is widely used for predictive maintenance research.


---

# Machine Learning Pipeline

The prediction workflow follows:

```
Industrial Telemetry

        |

Feature Engineering

        |

Rolling Window Generation

        |

Machine Learning Model

        |

Risk Fusion

        |

Maintenance Insight
```


The final assessment combines:

- RUL prediction
- Anomaly score
- Degradation phase classification


---

# Predictive Model Architecture

The current model uses an ensemble regression approach.

```
Input Data

3 Operational Settings

+

14 Sensor Measurements

        |

Feature Engineering

        |

73 Engineered Features

        |

Voting Regressor

        |

+-----------------------+
| Random Forest (40%)   |
| XGBoost (60%)         |
+-----------------------+

        |

RUL Prediction
```


Model information:

| Parameter | Value |
|-----------|-------|
| Dataset | NASA C-MAPSS FD001 |
| Model Type | Voting Regressor |
| Algorithms | Random Forest + XGBoost |
| Features | 73 engineered features |
| Objective | Remaining Useful Life prediction |


---

# Additional AI Modules

## Anomaly Detection

The anomaly detection component analyzes machine behavior changes using historical telemetry sequences.

It detects:

- Abnormal sensor patterns
- Unexpected degradation trends
- Operational deviations


---

## Failure Classification

The service classifies machine condition into different operational states:

```
HEALTHY

↓

DEGRADING

↓

PRE_FAILURE

↓

FAILURE
```


---

## Risk Fusion Engine

Multiple AI signals are combined:

```
RUL Prediction

+

Anomaly Detection

+

Failure Phase

        |

Machine Risk Assessment
```


This produces a unified maintenance risk indicator used by the backend and dashboard.


---

## NLP Diagnosis Assistant

The NLP module provides maintenance assistance through:

- Failure type classification
- Intent detection
- Root cause suggestions
- Maintenance recommendations


Technologies:

- TF-IDF feature extraction
- Logistic Regression classifier
- Rule-based reasoning engine


---

## Inventory Forecasting

The inventory module supports:

- Spare part monitoring
- Shortage detection
- Forecast generation
- Backend notification


---

# Technology Stack

## Backend Framework

| Technology | Purpose |
|------------|---------|
| FastAPI | API framework |
| Python | Programming language |
| Uvicorn | ASGI server |
| Socket.IO | Real-time communication |


## Machine Learning

| Technology | Purpose |
|------------|---------|
| Scikit-learn | ML algorithms |
| XGBoost | Gradient boosting |
| Pandas | Data processing |
| NumPy | Numerical computation |


## Computer Vision

| Technology | Purpose |
|------------|---------|
| dlib | Face recognition |
| Face embeddings | Identity matching |


## Data Communication

| Technology | Purpose |
|------------|---------|
| REST API | Backend communication |
| WebSocket | Real-time events |
| PostgreSQL | Inventory data integration |


---

# Project Structure

```
ml_service/

├── run.py
│   Application entry point
│
├── app/
│
│   ├── main_v2.py
│   │   FastAPI application
│   │
│   ├── config.py
│   │   Environment configuration
│   │
│   ├── predictor_v2.py
│   │   RUL prediction engine
│   │
│   ├── feature_pipeline.py
│   │   Feature engineering
│   │
│   ├── sequence_store.py
│   │   Telemetry history management
│   │
│   ├── anomaly_detector.py
│   │   Anomaly analysis
│   │
│   ├── failure_classifier.py
│   │   Failure phase classification
│   │
│   ├── fusion_engine.py
│   │   Risk aggregation
│   │
│   ├── explainer.py
│   │   Prediction explanations
│   │
│   ├── api/
│   │   API endpoints
│   │
│   ├── nlp/
│   │   NLP diagnosis modules
│   │
│   ├── inventory/
│   │   Forecasting services
│   │
│   └── websocket/
│       Real-time handlers
│
├── training/
│
│   ├── train.py
│   ├── evaluate.py
│   └── feature_engineering.py
│
├── models/
│
└── data/
```


---

# Local Development

## Requirements

Install:

- Python 3.10+
- pip
- Virtual environment support


Verify:

```bash
python --version

pip --version
```


---

# Installation

Clone the repository:

```bash
git clone <repository-url>
```


Navigate:

```bash
cd ml_service
```


Create virtual environment:

```bash
python -m venv .venv
```


Activate environment.

Windows:

```powershell
.venv\Scripts\activate
```


Linux/macOS:

```bash
source .venv/bin/activate
```


Install dependencies:

```bash
pip install -r requirements.txt
```


---

# Running the Service

The service is started through the project entry point.

Windows:

```powershell
.venv\Scripts\python.exe run.py
```


Linux/macOS:

```bash
.venv/bin/python run.py
```


The API will start on:

```
http://localhost:8000
```


API documentation:

```
http://localhost:8000/docs
```


Health check:

```
http://localhost:8000/health
```


---

# Docker Deployment

Build and run:

```bash
docker compose up --build
```


The service will be available at:

```
localhost:8000
```


---

# Model Training

Train the predictive model:

```bash
cd training

python train.py
```


Evaluate:

```bash
python evaluate.py
```


Training workflow:

1. Load NASA C-MAPSS dataset
2. Generate features
3. Train machine learning models
4. Evaluate performance
5. Store trained artifacts


---

# API Security

The ML service is an internal backend service.

Protected endpoints require:

```
X-Internal-Key
```


Authentication is controlled using:

```
ML_INTERNAL_API_KEY
```


Only the Spring Boot backend is authorized to communicate with this service.


---

# Main API Endpoints

| Endpoint | Description |
|----------|-------------|
| POST `/telemetry` | Process telemetry and generate prediction |
| POST `/predict` | Batch prediction |
| GET `/model-info` | Model information |
| GET `/health` | Service health |
| POST `/face/enroll` | Register face identity |
| POST `/face/recognize` | Face recognition |
| POST `/nlp/analyze` | AI diagnosis |
| POST `/inventory/check` | Inventory analysis |
| GET `/inventory/status` | Inventory status |


---

# Configuration

Configuration is managed through environment variables.

Main settings:

```
DB_HOST
DB_PORT
DB_NAME
DB_USER
DB_PASSWORD

JAVA_BACKEND_URL

ML_INTERNAL_API_KEY

ALLOWED_ORIGINS
```


Configuration file:

```
app/config.py
```


---

# Explainability

The service provides human-readable explanations using:

- Feature importance analysis
- Risk indicators
- Machine degradation state
- Prediction context


The goal is to transform machine learning outputs into understandable maintenance insights.


---

# Future Improvements

Planned improvements include:

- Advanced SHAP-based explainability
- Larger NLP training datasets
- Additional industrial datasets
- Model monitoring
- Automated model retraining pipelines


---

# License

This project is developed as part of an engineering project focused on AI-driven predictive maintenance and industrial intelligence.