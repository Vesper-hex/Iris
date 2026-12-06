\# 🐋 Iris ML Service: End-to-End MLOps Pipeline



A production-ready Machine Learning API that serves an Iris species classifier. This project demonstrates a complete backend and MLOps lifecycle, including model serving, API security, database logging, monitoring, containerization, and CI/CD.



\## 🛠️ Tech Stack

\*   \*\*Machine Learning\*\*: `scikit-learn`, `joblib`

\*   \*\*Backend Framework\*\*: `FastAPI`, `Uvicorn`

\*   \*\*Database\*\*: `SQLite`, `SQLAlchemy` (ORM)

\*   \*\*Containerization\*\*: `Docker`

\*   \*\*Testing\*\*: `pytest`

\*   \*\*CI/CD\*\*: `GitHub Actions`



\## 🚀 Features

\*   \*\*Model Serving\*\*: Exposes a REST API to predict Iris species based on 4 features.

\*   \*\*Security\*\*: Protected endpoints using API Key authentication via Environment Variables.

\*   \*\*Data Logging\*\*: Every successful prediction is logged to a SQLite database for auditing.

\*   \*\*Observability\*\*: A `/metrics` endpoint tracks total predictions and errors (Prometheus-style).

\*   \*\*Containerized\*\*: Fully packaged with Docker for consistent deployment.

\*   \*\*Automated Testing\*\*: GitHub Actions pipeline runs `pytest` on every push.



\## 📁 Project Structure

```text

iris-service/

├── main.py              # FastAPI application, routes, and database logic

├── train.py             # Script to train and save the ML model

├── model.joblib         # The trained RandomForest model

├── test\_main.py         # Pytest suite for API endpoints

├── requirements.txt     # Python dependencies

├── Dockerfile           # Docker container instructions

├── .gitignore           # Ignored files (venv, db, etc.)

└── .github/workflows/   # GitHub Actions CI/CD pipeline

