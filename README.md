# Heart Disease Prediction Using Artificial Neural Networks

## Project Overview
This project uses an Artificial Neural Network (ANN) to predict the presence of heart disease based on patient medical attributes. It also compares ANN performance with Logistic Regression and Support Vector Machine (SVM) models.


## Project Workflow

The following diagram illustrates the complete workflow of the Heart Disease Prediction project, from dataset collection and preprocessing to model training, evaluation, and comparison.

```mermaid
flowchart TD
    A["UCI Heart Disease Dataset"] --> B["Data Loading"]
    B --> C["Data Preprocessing"]
    C --> D["Handle Missing Values"]
    D --> E["Encode Categorical Features"]
    E --> F["Feature Scaling"]
    F --> G["Stratified Train-Test Split"]
    G --> H["Model Training"]
    H --> I["Logistic Regression"]
    H --> J["Support Vector Machine"]
    H --> K["Artificial Neural Network"]
    I --> L["Model Evaluation"]
    J --> L
    K --> L
    L --> M["Accuracy, Precision, Recall, F1-Score"]
    M --> N["5-Fold Stratified Cross-Validation"]
    N --> O["Model Comparison and Stability Analysis"]
    O --> P["Final Results and Report"]
```

## Dataset
- **Source:** UCI Machine Learning Repository
- **Dataset:** Heart Disease (ID: 45)
- **Records:** 303
- **Original input features:** 13
- **Target:** Binary classification
  - 0 – No Heart Disease
  - 1 – Heart Disease

## Technologies Used
- Python
- Google Colab
- TensorFlow / Keras
- Scikit-learn
- Pandas and NumPy
- Matplotlib

## Project Workflow
1. Dataset collection
2. Data exploration
3. Handling missing values
4. Feature preprocessing
5. One-hot encoding of categorical features
6. Feature scaling
7. Train-test splitting
8. ANN model development
9. Model training and evaluation
10. Comparison with Logistic Regression and SVM

## ANN Architecture
- Input layer: 28 features
- Hidden layer 1: 16 neurons (ReLU)
- Hidden layer 2: 8 neurons (ReLU)
- Output layer: 1 neuron (Sigmoid)
- Optimizer: Adam
- Loss function: Binary Crossentropy
- Early stopping to reduce overfitting

## Model Performance
Model                Accuracy
ANN                  90.16%
Logistic Regression  88.52%
SVM                  88.52%

ANN evaluation:
Precision: 89.29%
Recall: 89.29%
F1-score: 89.29%

**5-Fold Cross-Validation Analysis**
Five-fold stratified cross-validation was performed to evaluate the consistency of Logistic Regression, SVM, and ANN models. Logistic Regression achieved the highest average accuracy (85.47%) and F1-score (83.32%). SVM achieved the highest recall (80.56%). Although ANN achieved competitive performance, its average accuracy and F1-score were lower than those of the classical models. ANN also showed greater variation in recall across folds.

## Results

Visual comparisons and confusion matrices are available in the `results/` folder.

## Repository Structure

```text
heart-disease-prediction-ann/
├── notebooks/
│   └── Heart_Disease_ANN.ipynb
├── results/
│   ├── model_comparison.csv
│   ├── model_comparison.png
│   └── confusion_matrices.png
├── heart_disease_ann.keras
├── requirements.txt
├── README.md
└── .gitignore
```

## How to Run
1. Clone this repository.
2. Install dependencies using `pip install -r requirements.txt`.
3. Open `notebooks/Heart_Disease_ANN.ipynb` in Google Colab or Jupyter Notebook.
4. Run the notebook cells in order.

## Limitations
The dataset is relatively small, and the evaluation uses a single train-test split. The results are educational and experimental, not suitable for clinical diagnosis or medical decision-making.

## Author
B.Tech Computer Science and Engineering Student
