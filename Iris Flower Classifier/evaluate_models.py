"""Compare Iris classifiers using leakage-safe stratified cross-validation."""
from sklearn.datasets import load_iris
from sklearn.ensemble import RandomForestClassifier
from sklearn.linear_model import LogisticRegression
from sklearn.model_selection import StratifiedKFold, cross_val_score
from sklearn.neighbors import KNeighborsClassifier
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler
from sklearn.svm import SVC

def main():
    X, y = load_iris(return_X_y=True)
    cv = StratifiedKFold(n_splits=5, shuffle=True, random_state=42)
    models = {
        "Logistic Regression": make_pipeline(StandardScaler(), LogisticRegression(max_iter=500)),
        "Support Vector Machine": make_pipeline(StandardScaler(), SVC()),
        "K-Nearest Neighbors": make_pipeline(StandardScaler(), KNeighborsClassifier(n_neighbors=5)),
        "Random Forest": RandomForestClassifier(n_estimators=300, random_state=42),
    }
    print("5-fold stratified cross-validation (accuracy)")
    print("-" * 60)
    for name, model in models.items():
        scores = cross_val_score(model, X, y, cv=cv, scoring="accuracy")
        print(f"{name:24} mean={scores.mean():.3f}  std={scores.std():.3f}  folds={scores.round(3)}")

if __name__ == "__main__":
    main()
