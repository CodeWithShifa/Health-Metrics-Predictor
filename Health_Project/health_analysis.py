import pandas as pd
import matplotlib.pyplot as plt

# ==============================
# Data Load
# ==============================
df = pd.read_csv("heart.csv")

# ==============================
# Data Check
# ==============================
print("First 5 rows:")
print(df.head())

print("\nDataset Info:")
print(df.info())

# ==============================
# Correlation Analysis
# ==============================
correlation = df["age"].corr(df["target"])
print("\nAge aur Disease ka Correlation:", correlation)

# ==============================
# Scatter Plot: Age vs Disease
# ==============================
plt.figure(figsize=(6,4))
plt.scatter(df["age"], df["target"], alpha=0.5)
plt.xlabel("Age")
plt.ylabel("Disease (0 = No, 1 = Yes)")
plt.title("Age vs Heart Disease")
plt.show()

# ==============================
# Age Groups
# ==============================
df["Age_Group"] = pd.cut(
    df["age"],
    bins=[0, 30, 45, 60, 100],
    labels=["Young", "Adult", "Middle", "Senior"]
)

# ==============================
# Bar Chart: Disease Rate by Age Group
# ==============================
plt.figure(figsize=(6,4))
df.groupby("Age_Group")["target"].mean().plot(kind="bar")
plt.xlabel("Age Group")
plt.ylabel("Disease Rate")
plt.title("Disease Rate by Age Group")
plt.show()
