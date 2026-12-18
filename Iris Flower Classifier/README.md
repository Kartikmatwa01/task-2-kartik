# Iris Flower Classifier

A machine-learning project that classifies Iris flowers into setosa, versicolor, or virginica from four measurements. It includes a scikit-learn training pipeline, a FastAPI prediction service, and an interactive browser interface.

## Features
- Logistic Regression classifier with a StandardScaler.
- Stratified 80/20 train-test split.
- FastAPI prediction endpoint and health check.
- Interactive HTML page served by the API.
- Validation for positive, finite measurements.

## Requirements
- Python 3.10 or newer.
- Dependencies listed in `requirements.txt`.

## Setup (Windows PowerShell)
From the repository root:
```powershell
cd "Iris Flower Classifier"
py -m venv .venv
.venv\Scripts\Activate.ps1
python -m pip install --upgrade pip
pip install -r requirements.txt
```
On macOS or Linux, activate with `source .venv/bin/activate`.

## Train the model
```bash
python train_model.py
```
Artifacts are saved in the project-local `model/` directory. The script prints the current test accuracy and classification report; refer to that output rather than assuming a score from an earlier run.

## Start the API and browser interface
Run from the `Iris Flower Classifier` directory:
```bash
uvicorn main:app --reload --host 127.0.0.1 --port 8000
```
- Web interface: http://127.0.0.1:8000/
- API documentation: http://127.0.0.1:8000/docs
- Health check: http://127.0.0.1:8000/health

The API loads `model/iris_model.pkl` and `model/scaler.pkl` at startup. Run the training command first if they are missing.

## Prediction API
Send JSON to `POST /predict`:
```json
{"sepal_length":5.1,"sepal_width":3.5,"petal_length":1.4,"petal_width":0.2}
```
The response includes the predicted species, confidence, and probabilities for all three species. Inputs must be positive finite numbers; unknown fields are rejected.

## Project structure
```
Iris Flower Classifier/
├── main.py
├── train_model.py
├── week2.py
├── iris_classifier_standalone.html
├── iris_classification_report.png
├── model/
│   ├── iris_model.pkl
│   └── scaler.pkl
├── tests/
│   └── test_api.py
├── requirements.txt
└── README.md
```

## Run with Docker

From the repository root:

```bash
docker build -t iris-classifier -f "Iris Flower Classifier/Dockerfile" "Iris Flower Classifier"
docker run --rm -p 8000:8000 iris-classifier
```

Open http://localhost:8000. The image installs dependencies and trains the model during build.

## Compare classifiers

Run the leakage-safe 5-fold stratified comparison of Logistic Regression, Support Vector Machine, K-Nearest Neighbors, and Random Forest:

\`\`\`bash
python evaluate_models.py
\`\`\`

Each preprocessing pipeline is fit independently inside each cross-validation fold. Results report the mean and standard deviation of accuracy; they are comparisons, not a replacement for a held-out final evaluation.

## Run tests
After installing dependencies and generating model artifacts:
```bash
python -m unittest discover -s tests -v
```

## Notes
The HTML file retains a local JavaScript preview, but its Predict action calls the Python `/predict` endpoint when served by FastAPI. This is an educational baseline; useful future experiments include Support Vector Machine, Random Forest, K-Nearest Neighbors, and stratified cross-validation.
