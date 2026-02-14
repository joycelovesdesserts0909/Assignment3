import pandas as pd
from sklearn.model_selection import train_test_split
from sklearn.neighbors import KNeighborsClassifier
# Load the dataset
df = pd.read_csv("kidney_disease.csv")
# Preprocess the data
df = df.dropna()
# Select only numeric columns for features
# This removes columns like 'rbc' or 'pc' that contain strings like 'normal'
numeric_df = df.select_dtypes(include=['number'])
# Create feature matrix X and target vector y
# Ensure 'classification' is our label and X contains only numeric features
X = numeric_df
y = df['classification']
# Split the dataset (70% Train, 30% Test)
X_train, X_test, y_train, y_test = train_test_split(X, y, test_size=0.3, random_state=42)
# Train multiple KNN models with different k values
k_values = [1, 3, 5, 7, 9]
accuracies = []
print("K-Value | Test Accuracy")
print("-----------------------")

for k in k_values:
    # Initialize and train the model
    knn = KNeighborsClassifier(n_neighbors=k)
    knn.fit(X_train, y_train)
    # Compute accuracy
    acc = knn.score(X_test, y_test)
    accuracies.append(acc)
    print(f"k = {k}   | {acc:.4f}")
# Identify the best k value
best_acc = max(accuracies)
best_k = k_values[accuracies.index(best_acc)]
print(f"\nThe highest test accuracy is {best_acc:.4f} at k = {best_k}.")

# Changing the value of k changes how flexible the model is.
# A very small k (like k = 1) may cause overfitting,
# because the model becomes too sensitive to individual data points.
# A very large k may cause underfitting,
# because the model becomes too smooth and ignores local patterns.
# Choosing an appropriate k helps balance bias and variance.

