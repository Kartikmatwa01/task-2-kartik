# Import necessary libraries
import pandas as pd
import numpy as np
from sklearn.datasets import load_iris
from sklearn.model_selection import train_test_split
from sklearn.preprocessing import StandardScaler
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import accuracy_score, classification_report, confusion_matrix
import matplotlib.pyplot as plt
import seaborn as sns

# Step 1: Load and understand the dataset
print("=" * 50)
print("STEP 1: Loading and Understanding the Dataset")
print("=" * 50)

# Load the Iris dataset
iris = load_iris()
X = iris.data  # Features
y = iris.target  # Target labels

# Create a DataFrame for better visualization
df = pd.DataFrame(X, columns=iris.feature_names)
df['species'] = y
df['species_name'] = df['species'].map({0: 'setosa', 1: 'versicolor', 2: 'virginica'})

print("\nDataset Shape:", df.shape)
print("\nFirst 5 rows:")
print(df.head())

print("\nDataset Info:")
print(df.info())

print("\nBasic Statistics:")
print(df.describe())

print("\nClass Distribution:")
print(df['species_name'].value_counts())

# Step 2: Split data into training and testing sets
print("\n" + "=" * 50)
print("STEP 2: Splitting Data")
print("=" * 50)

X_train, X_test, y_train, y_test = train_test_split(
    X, y, 
    test_size=0.2,  # 80% training, 20% testing
    random_state=42,  # For reproducibility
    stratify=y  # Maintain class proportions
)

print(f"\nTraining set size: {X_train.shape[0]} samples")
print(f"Testing set size: {X_test.shape[0]} samples")
print(f"Number of features: {X_train.shape[1]}")

# Optional: Feature scaling (good practice for many algorithms)
scaler = StandardScaler()
X_train_scaled = scaler.fit_transform(X_train)
X_test_scaled = scaler.transform(X_test)

# Step 3: Apply a simple classification algorithm
print("\n" + "=" * 50)
print("STEP 3: Training the Model")
print("=" * 50)

# Using Logistic Regression as our classification algorithm
model = LogisticRegression(max_iter=200, random_state=42)

# Train the model
model.fit(X_train_scaled, y_train)
print("\nModel training completed!")

# Step 4: Evaluate the model
print("\n" + "=" * 50)
print("STEP 4: Model Evaluation")
print("=" * 50)

# Make predictions
y_pred_train = model.predict(X_train_scaled)
y_pred_test = model.predict(X_test_scaled)

# Calculate accuracy
train_accuracy = accuracy_score(y_train, y_pred_train)
test_accuracy = accuracy_score(y_test, y_pred_test)

print(f"\nTraining Accuracy: {train_accuracy:.4f} ({train_accuracy*100:.2f}%)")
print(f"Testing Accuracy: {test_accuracy:.4f} ({test_accuracy*100:.2f}%)")

# Detailed classification report
print("\nClassification Report:")
print(classification_report(y_test, y_pred_test, target_names=iris.target_names))

# Confusion Matrix
print("\nConfusion Matrix:")
cm = confusion_matrix(y_test, y_pred_test)
print(cm)

# Visualize the confusion matrix
plt.figure(figsize=(8, 6))
sns.heatmap(cm, annot=True, fmt='d', cmap='Blues', 
            xticklabels=iris.target_names, 
            yticklabels=iris.target_names)
plt.title('Confusion Matrix')
plt.ylabel('Actual')
plt.xlabel('Predicted')
plt.tight_layout()
plt.savefig('confusion_matrix.png')
print("\nConfusion matrix saved as 'confusion_matrix.png'")

# Step 5: Test with a sample prediction
print("\n" + "=" * 50)
print("STEP 5: Sample Prediction")
print("=" * 50)

# Take a random sample from test set
sample_idx = 0
sample = X_test_scaled[sample_idx].reshape(1, -1)
prediction = model.predict(sample)
actual = y_test[sample_idx]

print(f"\nSample features: {X_test[sample_idx]}")
print(f"Predicted species: {iris.target_names[prediction[0]]}")
print(f"Actual species: {iris.target_names[actual]}")
print(f"Prediction correct: {prediction[0] == actual}")