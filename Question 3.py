import pandas as pd
from sklearn.model_selection import train_test_split
# Load the dataset
df = pd.read_csv("kidney_disease.csv")
# Create feature matrix X (all columns except 'classification')
X = df.drop('classification', axis=1)
# Create target vector y (only the 'classification' column)
y = df['classification']
# Split the dataset into training (70%) and testing (30%) sets
# random_state ensures reproducibility
X_train, X_test, y_train, y_test = train_test_split(
    X, y, test_size=0.3, random_state=42
)
# Print sizes to verify
print(f"Training set size: {len(X_train)}")
print(f"Testing set size: {len(X_test)}")

# Why should we not train and test a model on the same data?
# If we train and test on the same dataset, the model may overfit.
# This means it memorizes the training data instead of learning
# general patterns, leading to unrealistic performance results.

# What is the purpose of the testing set?
# The testing set is used to evaluate the model's performance
# on unseen data. It helps us measure how well the model
# generalizes to new real-world data.
