"""Train the Iris Logistic Regression model and save project-local artifacts."""
from pathlib import Path
import joblib
from sklearn.datasets import load_iris
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import accuracy_score, classification_report
from sklearn.model_selection import train_test_split
from sklearn.preprocessing import StandardScaler

BASE_DIR=Path(__file__).resolve().parent
MODEL_DIR=BASE_DIR/"model"

def train():
    iris=load_iris()
    X_train,X_test,y_train,y_test=train_test_split(iris.data,iris.target,test_size=0.2,
        random_state=42,stratify=iris.target)
    scaler=StandardScaler()
    X_train_scaled=scaler.fit_transform(X_train)
    X_test_scaled=scaler.transform(X_test)
    model=LogisticRegression(max_iter=500,random_state=42).fit(X_train_scaled,y_train)
    predictions=model.predict(X_test_scaled)
    print(f"Test accuracy: {accuracy_score(y_test,predictions)*100:.2f}%")
    print(classification_report(y_test,predictions,target_names=iris.target_names))
    MODEL_DIR.mkdir(parents=True,exist_ok=True)
    joblib.dump(model,MODEL_DIR/"iris_model.pkl")
    joblib.dump(scaler,MODEL_DIR/"scaler.pkl")
    print(f"Saved model artifacts to: {MODEL_DIR}")

if __name__=="__main__":
    train()
