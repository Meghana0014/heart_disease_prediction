# Deployment Guide — Live Heart Disease Prediction App

This guide covers running the Streamlit app locally and publishing it to a free live URL on **Streamlit Community Cloud**.

## 1. Run Locally

```powershell
# (Optional) Create and activate a virtual environment
python -m venv .venv
.venv\Scripts\Activate.ps1

# Install dependencies
pip install -r requirements.txt

# Build and verify preprocessing + baseline models (saves files under artifacts/)
python prepare_artifacts.py

# Launch the live Streamlit web app
streamlit run app.py
```

The app opens automatically at `http://localhost:8501`.

## 2. Publish a Live URL (Streamlit Community Cloud)

1. Push the updated repository files to GitHub (make sure `heart_disease_ann.keras`, `app.py`, `model_utils.py`, `prepare_artifacts.py`, `requirements.txt`, `.streamlit/config.toml`, `results/`, and `artifacts/` are committed).
2. Go to [share.streamlit.io](https://share.streamlit.io) and sign in with GitHub.
3. Click **New app** and select:
   - **Repository:** `Meghana0014/heart_disease_prediction` (or your fork)
   - **Branch:** `main`
   - **Main file path:** `app.py`
4. Open **Advanced settings** and select **Python 3.12**.
5. Click **Deploy**. Because `requirements.txt` uses lightweight NumPy/SciPy inference with the exact weights extracted from `heart_disease_ann.keras` (no heavy TensorFlow server install required at runtime), deployment finishes quickly (~1–2 minutes) and gives you a public HTTPS URL (e.g., `https://<app-name>.streamlit.app`).

> **Training vs. Deployment Dependencies:** `requirements.txt` is optimized for fast, reliable web deployment. For retraining the Keras ANN in Google Colab or Jupyter (`notebooks/Heart_Disease_ANN.ipynb`), use `requirements-train.txt`.

> **Note:** Because `artifacts/` caches the fitted preprocessor, extracted ANN weights, Logistic Regression, SVM, and dataset CSV, the deployed app starts instantaneously even if the UCI repository is slow or temporarily unreachable. If `artifacts/` is deleted, `app.py` will rebuild it automatically via `prepare_artifacts.py`.
