# Early Breast Cancer Detection Using Optimization Techniques

A comparative study of machine learning models on the UCTH clinical dataset, with a web app to train, compare and try them.

> Academic project. Not for medical diagnosis.

**Live demo:** https://breast-cancer-app-optimization.onrender.com

## Features
- Six baseline classifiers: SVM (linear and RBF), Random Forest, KNN, Decision Tree, Logistic Regression
- Feature selection with Gray Wolf Optimizer (GWO) and Genetic Algorithm (GA)
- Deep Neural Network
- Accuracy, recall, specificity, precision, F1, RMSE, MSE, MCC, Kappa and AUC
- 2D charts and a 3D patient plot
- Patient prediction form with history
- CSV export and Save as PDF

## Two evaluation methods
| Method | How features are selected |
|---|---|
| Paper | Scored on the test set, so results are optimistic |
| Corrected | 5-fold cross-validation on training data only |

## Tech stack
Python, FastAPI, scikit-learn, TensorFlow, SQLite, HTML, CSS, JavaScript, Plotly

## Run locally
Requires Python 3.10 to 3.12.

```bash
python -m venv .venv
.venv\Scripts\activate        # Mac/Linux: source .venv/bin/activate
pip install -r requirements.txt
uvicorn app:app --reload --reload-exclude data
```

Open http://127.0.0.1:8000, upload the dataset and click **Train models**.

## Dataset
UCTH Breast Cancer Dataset: https://data.mendeley.com/datasets/63fpbc9cm4/2

It is not included in this repository.

## Project structure
```
app.py             API, database and export
ml.py              Preprocessing, GWO, GA and models
static/index.html  Web interface
requirements.txt   Dependencies
```

## Team
Harish Kumar S, Viknesh Kumar S, Lokesh S, Tamizhiniyan K

**Faculty advisor:** Pradeepa, SCORE, Vellore Institute of Technology




# Breast cancer optimization study

Needs Python 3.10 to 3.12 (for TensorFlow) and internet for the chart library.

In the VS Code terminal, inside this folder:

    python -m venv .venv
    .venv\Scripts\activate          (Mac/Linux: source .venv/bin/activate)
    pip install -r requirements.txt
    uvicorn app:app --reload --reload-exclude data

Open http://127.0.0.1:8000, upload the UCTH dataset (Mendeley DOI 10.17632/63fpbc9cm4.2) and click Train models.

Required columns: Age, Menopause, Tumor Size (cm), Inv-Nodes, Breast, Metastasis, Breast Quadrant, History, Diagnosis Result.
Rows with blank or # values are dropped. Text columns are coded in alphabetical order.

"Paper method" selects features on the test set, as in the paper. "Corrected method" uses cross-validation on training data.
Results may differ from the paper.
