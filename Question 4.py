import pandas as pd
from sklearn.model_selection import train_test_split
from sklearn.neighbors import KNeighborsClassifier
from sklearn.metrics import confusion_matrix, accuracy_score, precision_score, recall_score, f1_score
# Load data
df = pd.read_csv("kidney_disease.csv")
# Replace '?' with NaN (many kidney datasets have this)
df = df.replace("?", pd.NA)
# Drop rows with missing values (simple beginner-friendly)
df = df.dropna()
# Split X and y
X = df.drop("classification", axis=1)
y = df["classification"]
# Convert categorical text columns in X into numbers (one-hot)
X = pd.get_dummies(X, drop_first=True)
# Make y numeric (0/1)
# If your y has values like 'ckd' and 'notckd', this will work:
y = y.astype(str).str.strip().str.lower()
y = y.map({"ckd": 1, "notckd": 0})
# Drop any rows where y became NaN (just in case labels are weird)
mask = y.notna()
X = X[mask]
y = y[mask]
# Train/test split
X_train, X_test, y_train, y_test = train_test_split(
    X, y, test_size=0.3, random_state=42
)
# Train KNN
model = KNeighborsClassifier(n_neighbors=5)
model.fit(X_train, y_train)
# Predict + metrics
y_pred = model.predict(X_test)
print("Confusion Matrix:")
print(confusion_matrix(y_test, y_pred))
print("Accuracy:", accuracy_score(y_test, y_pred))
print("Precision:", precision_score(y_test, y_pred))
print("Recall:", recall_score(y_test, y_pred))
print("F1 Score:", f1_score(y_test, y_pred))

# The confusion matrix shows correct and incorrect predictions.
# True Positive means correctly predicting kidney disease.
# True Negative means correctly predicting no disease.
# False Positive means predicting disease when the patient is healthy.
# False Negative means missing a real disease case.
# Accuracy shows overall performance, but recall is very important
# because missing a sick patient can be very serious.
