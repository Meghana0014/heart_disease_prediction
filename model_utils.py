"""Shared metadata, artifact loading, and pure NumPy/SciPy prediction helpers."""

from __future__ import annotations

import json
from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd

from prepare_artifacts import (
    ARTIFACTS_DIR,
    RAW_COLUMN_ORDER,
    build_all_artifacts,
    predict_ann,
    predict_logistic_regression,
    predict_rbf_svm,
    transform_features,
)

RESULTS_DIR = Path(__file__).resolve().parent / "results"

# Human-readable labels and value mappings for the 13 UCI Heart Disease features
SEX_OPTIONS = {1: "Male", 0: "Female"}

CP_OPTIONS = {
    1: "Typical angina (1)",
    2: "Atypical angina (2)",
    3: "Non-anginal pain (3)",
    4: "Asymptomatic (4)",
}

FBS_OPTIONS = {
    0: "No (≤ 120 mg/dL)",
    1: "Yes (> 120 mg/dL)",
}

RESTECG_OPTIONS = {
    0: "Normal (0)",
    1: "ST-T wave abnormality (1)",
    2: "Left ventricular hypertrophy (2)",
}

EXANG_OPTIONS = {
    0: "No",
    1: "Yes",
}

SLOPE_OPTIONS = {
    1: "Upsloping (1)",
    2: "Flat (2)",
    3: "Downsloping (3)",
}

CA_OPTIONS = {
    0.0: "0 major vessels",
    1.0: "1 major vessel",
    2.0: "2 major vessels",
    3.0: "3 major vessels",
}

THAL_OPTIONS = {
    3.0: "Normal (3)",
    6.0: "Fixed defect (6)",
    7.0: "Reversible defect (7)",
}

FEATURE_DESCRIPTIONS = {
    "age": "Patient age in years (dataset range: 29–77).",
    "sex": "Biological sex recorded in the UCI Cleveland dataset.",
    "cp": "Type of chest pain experienced (asymptomatic is strongly associated with disease in this dataset).",
    "trestbps": "Resting blood pressure on hospital admission in mm Hg.",
    "chol": "Serum cholesterol in mg/dL.",
    "fbs": "Whether fasting blood sugar exceeds 120 mg/dL.",
    "restecg": "Resting electrocardiographic result.",
    "thalach": "Maximum heart rate achieved during exercise testing (bpm).",
    "exang": "Exercise-induced angina (chest pain during exercise).",
    "oldpeak": "ST depression induced by exercise relative to rest.",
    "slope": "Slope of the peak exercise ST segment.",
    "ca": "Number of major vessels (0–3) colored by fluoroscopy.",
    "thal": "Thalassemia stress test result.",
}

# Example patient profiles matching realistic UCI dataset patterns
PRESETS: dict[str, dict[str, Any]] = {
    "Lower Risk Profile": {
        "age": 41,
        "sex": 0,
        "cp": 2,
        "trestbps": 130,
        "chol": 204,
        "fbs": 0,
        "restecg": 2,
        "thalach": 172,
        "exang": 0,
        "oldpeak": 1.4,
        "slope": 1,
        "ca": 0.0,
        "thal": 3.0,
    },
    "Borderline / Mixed Profile": {
        "age": 44,
        "sex": 1,
        "cp": 4,
        "trestbps": 110,
        "chol": 197,
        "fbs": 0,
        "restecg": 2,
        "thalach": 177,
        "exang": 0,
        "oldpeak": 0.0,
        "slope": 1,
        "ca": 1.0,
        "thal": 3.0,
    },
    "Higher Risk Profile": {
        "age": 67,
        "sex": 1,
        "cp": 4,
        "trestbps": 160,
        "chol": 286,
        "fbs": 0,
        "restecg": 2,
        "thalach": 108,
        "exang": 1,
        "oldpeak": 1.5,
        "slope": 2,
        "ca": 3.0,
        "thal": 3.0,
    },
}

FRIENDLY_ENCODED_NAMES = {
    "num__age": "Age",
    "num__trestbps": "Resting BP",
    "num__chol": "Cholesterol",
    "num__thalach": "Max Heart Rate",
    "num__oldpeak": "ST Depression (oldpeak)",
    "cat__sex_0": "Sex: Female",
    "cat__sex_1": "Sex: Male",
    "cat__cp_1": "Chest Pain: Typical angina",
    "cat__cp_2": "Chest Pain: Atypical angina",
    "cat__cp_3": "Chest Pain: Non-anginal",
    "cat__cp_4": "Chest Pain: Asymptomatic",
    "cat__fbs_0": "Fasting BS ≤ 120 mg/dL",
    "cat__fbs_1": "Fasting BS > 120 mg/dL",
    "cat__restecg_0": "Resting ECG: Normal",
    "cat__restecg_1": "Resting ECG: ST-T abnormality",
    "cat__restecg_2": "Resting ECG: LV hypertrophy",
    "cat__exang_0": "Exercise Angina: No",
    "cat__exang_1": "Exercise Angina: Yes",
    "cat__slope_1": "ST Slope: Upsloping",
    "cat__slope_2": "ST Slope: Flat",
    "cat__slope_3": "ST Slope: Downsloping",
    "cat__ca_0.0": "Major Vessels: 0",
    "cat__ca_1.0": "Major Vessels: 1",
    "cat__ca_2.0": "Major Vessels: 2",
    "cat__ca_3.0": "Major Vessels: 3",
    "cat__thal_3.0": "Thal: Normal",
    "cat__thal_6.0": "Thal: Fixed defect",
    "cat__thal_7.0": "Thal: Reversible defect",
}


def ensure_artifacts() -> None:
    """Build artifacts automatically if any required file is missing."""
    required = [
        ARTIFACTS_DIR / "preprocessor.json",
        ARTIFACTS_DIR / "ann_weights.npz",
        ARTIFACTS_DIR / "logistic_regression.json",
        ARTIFACTS_DIR / "svm_params.npz",
        ARTIFACTS_DIR / "heart_disease.csv",
        ARTIFACTS_DIR / "metrics_summary.json",
    ]
    if not all(path.exists() for path in required):
        build_all_artifacts()


def load_bundle() -> dict[str, Any]:
    """Load preprocessor, ANN weights, Logistic Regression, SVM, dataset cache, and metadata."""
    ensure_artifacts()

    with open(ARTIFACTS_DIR / "preprocessor.json", "r", encoding="utf-8") as f:
        preprocessor = json.load(f)

    with open(ARTIFACTS_DIR / "logistic_regression.json", "r", encoding="utf-8") as f:
        lr_params = json.load(f)

    with open(ARTIFACTS_DIR / "metrics_summary.json", "r", encoding="utf-8") as f:
        summary = json.load(f)

    ann_npz = np.load(ARTIFACTS_DIR / "ann_weights.npz")
    ann_weights = {k: ann_npz[k] for k in ann_npz.files}

    svm_npz = np.load(ARTIFACTS_DIR / "svm_params.npz")
    svm_params = {k: svm_npz[k] for k in svm_npz.files}

    dataset_df = pd.read_csv(ARTIFACTS_DIR / "heart_disease.csv")

    return {
        "preprocessor": preprocessor,
        "ann_weights": ann_weights,
        "lr_params": lr_params,
        "svm_params": svm_params,
        "dataset": dataset_df,
        "summary": summary,
        "feature_names": preprocessor["feature_names"],
    }


def predict_patient(bundle: dict[str, Any], patient_data: dict[str, Any]) -> dict[str, Any]:
    """Transform a single patient record and predict with ANN, Logistic Regression, and SVM."""
    input_df = pd.DataFrame([{col: patient_data[col] for col in RAW_COLUMN_ORDER}])
    X_vec = transform_features(input_df, bundle["preprocessor"])

    ann_prob = float(predict_ann(X_vec, bundle["ann_weights"])[0])
    lr_prob = float(predict_logistic_regression(X_vec, bundle["lr_params"])[0])
    svm_scores, svm_probs = predict_rbf_svm(X_vec, bundle["svm_params"])
    svm_score = float(svm_scores[0])
    svm_prob = float(svm_probs[0])

    models_output = {
        "ANN": {
            "probability": ann_prob,
            "prediction": int(ann_prob >= 0.5),
            "label": "Heart Disease Likely" if ann_prob >= 0.5 else "No Heart Disease Likely",
        },
        "Logistic Regression": {
            "probability": lr_prob,
            "prediction": int(lr_prob >= 0.5),
            "label": "Heart Disease Likely" if lr_prob >= 0.5 else "No Heart Disease Likely",
        },
        "SVM": {
            "probability": svm_prob,
            "prediction": int(svm_score >= 0.0),
            "label": "Heart Disease Likely" if svm_score >= 0.0 else "No Heart Disease Likely",
        },
    }

    # Linear log-odds contributions from Logistic Regression for transparent interpretability
    coefs = np.asarray(bundle["lr_params"]["coef"], dtype=np.float64)
    raw_values = X_vec[0]
    contributions = []
    for feat_name, value, coef in zip(bundle["feature_names"], raw_values, coefs):
        contrib = float(value * coef)
        if abs(contrib) < 1e-4:
            continue
        contributions.append(
            {
                "Feature": FRIENDLY_ENCODED_NAMES.get(feat_name, feat_name),
                "Encoded Name": feat_name,
                "Transformed Value": float(value),
                "Contribution": contrib,
                "Direction": "Increases Risk" if contrib > 0 else "Decreases Risk",
            }
        )

    contrib_df = pd.DataFrame(contributions)
    if not contrib_df.empty:
        contrib_df = contrib_df.reindex(contrib_df["Contribution"].abs().sort_values(ascending=False).index)

    encoded_df = pd.DataFrame(
        {
            "Encoded Feature": [FRIENDLY_ENCODED_NAMES.get(f, f) for f in bundle["feature_names"]],
            "Raw Column Name": bundle["feature_names"],
            "Value": np.round(raw_values, 4),
        }
    )

    return {
        "models": models_output,
        "contributions": contrib_df,
        "encoded_features": encoded_df,
        "consensus_positive": sum(v["prediction"] for v in models_output.values()),
    }


def risk_band(probability: float) -> tuple[str, str]:
    """Return a qualitative display band and hex color for a predicted probability."""
    if probability < 0.35:
        return "Lower Estimated Risk", "#0F766E"
    if probability < 0.65:
        return "Moderate / Borderline", "#D97706"
    return "Elevated Estimated Risk", "#BE123C"


def load_benchmark_csvs() -> dict[str, pd.DataFrame]:
    """Load the original experiment result CSVs from results/."""
    files = {
        "model_comparison": "model_comparison.csv",
        "final_cv": "final_cross_validation_comparison.csv",
        "stability": "model_stability_results.csv",
        "ann_comparison": "ann_model_comparison.csv",
        "regularized_folds": "regularized_ann_results.csv",
    }
    out = {}
    for key, filename in files.items():
        path = RESULTS_DIR / filename
        if path.exists():
            out[key] = pd.read_csv(path)
    return out
