import pandas as pd
import matplotlib.pyplot as plt
# Load the dataset
df = pd.read_csv("crime.csv")
# Use the same column from Question 1
column_data = df["ViolentCrimesPerPop"].dropna()
# Histogram
plt.figure()
plt.hist(column_data, bins=20)
plt.title("Histogram of ViolentCrimesPerPop")
plt.xlabel("ViolentCrimesPerPop")
plt.ylabel("Frequency")
plt.show()
# Box Plot
plt.figure()
plt.boxplot(column_data)
plt.title("Box Plot of ViolentCrimesPerPop")
plt.ylabel("ViolentCrimesPerPop")
plt.show()
# Histogram Explanation: The histogram shows how crime rates are distributed.
# Most communities have lower crime rates.
# There are fewer communities with very high crime rates.
# The distribution appears to be right-skewed.
# Box Plot Explanation:
# The box plot shows the median and spread of the data.
# The median is closer to the lower values.
# There are some outliers on the higher end, which suggests a few areas have very high crime rates.