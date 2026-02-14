import pandas as pd
# Load the dataset
df = pd.read_csv("crime.csv")
# Select the column we care about
x = df["ViolentCrimesPerPop"]
# If there are missing values, drop them so stats don't break
x = x.dropna()
# Compute statistics
mean_val = x.mean()
median_val = x.median()
std_val = x.std()         # sample standard deviation (default in pandas)
min_val = x.min()
max_val = x.max()
# Print results
print("ViolentCrimesPerPop statistics:")
print(f"Mean:   {mean_val}")
print(f"Median: {median_val}")
print(f"Std:    {std_val}")
print(f"Min:    {min_val}")
print(f"Max:    {max_val}")
# Compare mean and median:
# In this dataset, the mean is slightly higher than the median.
# This suggests the distribution is right-skewed.
# That means most communities have lower crime rates,
# but a small number of communities have much higher crime rates.

# Extreme values:
# The mean is more affected by extreme values because it uses every value in the calculation.
# The median is less affected because it only depends on the middle position.
# This is why the median is more robust when outliers are present.

