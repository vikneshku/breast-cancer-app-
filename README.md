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
