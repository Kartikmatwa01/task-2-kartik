# 🌸 Iris Flower Classification — Machine Learning Pipeline

> **Internship Project | DecodeLabs**
> Built by a Machine Learning Intern as part of the DecodeLabs learning track.

---

## 👋 About This Project

Hey there! This is one of the first ML projects I built during my internship at **DecodeLabs**. The goal was to get hands-on with a complete machine learning pipeline — from loading a dataset all the way to evaluating a trained model and interpreting the results.

I used the classic **Iris flower dataset** and applied **Logistic Regression** to classify flowers into three species based on their measurements. It sounds simple, but building this taught me a lot about how real-world ML workflows are structured.

---

## 📌 What This Project Does

Given four physical measurements of an iris flower:
- Sepal Length
- Sepal Width
- Petal Length
- Petal Width

...the model predicts which of the three species it belongs to:

| Label | Species |
|-------|--------------|
| 0 | *Iris setosa* |
| 1 | *Iris versicolor* |
| 2 | *Iris virginica* |

---

## 🗂️ Project Structure

```
iris-classification/
│├── iris_classifier_standalone.html  ← Open directly in browser, no server needed
├── iris_classifier.py          # Main script — full ML pipeline
├── confusion_matrix.png        # Saved confusion matrix heatmap
├── iris_classification_report.png  # Multi-panel visual summary
└── README.md                   # You're reading it!
```

---

## 🧰 Tech Stack

| Tool | Purpose |
|------|---------|
| Python 3.x | Core language |
| pandas | Data loading & manipulation |
| NumPy | Numerical operations |
| scikit-learn | ML model, preprocessing, evaluation |
| Matplotlib | Plotting |
| Seaborn | Heatmap visualization |

---

## ⚙️ Setup & Installation

### 1. Clone or download this repo

```bash
git clone https://github.com/your-username/iris-classification.git
cd iris-classification
```

### 2. (Optional) Create a virtual environment

```bash
python -m venv venv
source venv/bin/activate        # On Windows: venv\Scripts\activate
```

### 3. Install dependencies

```bash
pip install pandas numpy scikit-learn matplotlib seaborn
```

### 4. Run the script

```bash
python iris_classifier.py
```

---

## 🔬 How It Works — Step by Step

### Step 1 — Load & Explore the Data
The Iris dataset is built into `scikit-learn`, so no external file is needed. The dataset has **150 samples** and **4 features**, with **50 samples per class** (perfectly balanced).

### Step 2 — Split into Train & Test Sets
I split the data using an **80/20 train-test split** and used `stratify=y` to make sure each class is proportionally represented in both sets. This prevents skewed evaluation.

### Step 3 — Feature Scaling
Applied `StandardScaler` to normalize the features. Importantly, I only **fit the scaler on training data** and then applied it to test data — this avoids **data leakage**, which is a common beginner mistake I learned about here at DecodeLabs.

### Step 4 — Train a Logistic Regression Model
Logistic Regression is a simple but powerful linear classifier. I used `max_iter=200` to make sure the optimizer fully converges on the scaled data.

### Step 5 — Evaluate the Model
Used the following metrics:
- **Accuracy** — overall correct predictions
- **Precision, Recall, F1-score** — per-class breakdown
- **Confusion Matrix** — to visualize where the model makes mistakes

---

## 📊 Results

| Metric | Training Set | Test Set |
|--------|-------------|----------|
| Accuracy | 95.83% | 93.33% |

### Classification Report (Test Set)

```
              precision    recall  f1-score   support

      setosa       1.00      1.00      1.00        10
  versicolor       0.90      0.90      0.90        10
   virginica       0.90      0.90      0.90        10

    accuracy                           0.93        30
```

### Confusion Matrix

```
Actual \ Predicted   setosa  versicolor  virginica
setosa                  10           0          0
versicolor               0           9          1
virginica                0           1          9
```

**Key takeaway:** *Setosa* is perfectly classified every time — it's linearly separable from the other two. The 2 misclassifications happen between *versicolor* and *virginica*, which have overlapping features. This is a known limitation of this dataset with linear models.

---

## 💡 What I Learned

This project was a big step forward for me. Here's what I picked up:

- **End-to-end ML pipeline** — data → preprocess → train → evaluate isn't just theory anymore
- **Why scaling matters** — especially for distance/gradient-based algorithms
- **Data leakage** — fitting the scaler on test data too is a silent bug that inflates results
- **Reading a classification report** — precision vs recall isn't just terminology
- **Confusion matrices** — much more informative than a single accuracy number

---

## 🔭 What I'd Improve Next

- [ ] Try other classifiers — SVM, Random Forest, KNN — and compare them
- [ ] Add cross-validation (`cross_val_score`) for a more reliable accuracy estimate
- [ ] Explore feature importance to see which measurements matter most
- [ ] Build a small interactive demo using Streamlit

---

## 🙏 Acknowledgements

Big thanks to my mentors at **DecodeLabs** for walking me through the fundamentals and reviewing my code. The structured internship program made it easy to learn by doing, not just reading.

Dataset credit: R.A. Fisher (1936) — *The use of multiple measurements in taxonomic problems*. Available via [UCI ML Repository](https://archive.ics.uci.edu/ml/datasets/iris).

---

## 📬 Contact

**Intern @ DecodeLabs**
Feel free to connect or reach out if you have suggestions or questions!

---

*Made with 💙 during my internship at DecodeLabs*
