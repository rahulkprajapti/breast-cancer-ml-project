import pandas as pd
from pathlib import Path #for handling file paths
from sklearn.datasets import load_breast_cancer
from sklearn.model_selection import train_test_split
from sklearn.feature_selection import mutual_info_classif
import matplotlib.pyplot as plt
import seaborn as sns
from statsmodels.stats.outliers_influence import variance_inflation_factor

from statsmodels.tools.tools import add_constant

# load_breast_cancer()
#          │
#          ▼
#    Pandas DataFrame
#          │
#          ▼
#    Add Target Column
#          │
#          ▼
#    Remap Target Labels
#          │
#          ▼
#    Display Data
#          │
#          ▼
#data/breast_cancer.csv

# Step 1: Load Dataset
dataset = load_breast_cancer()
# Step 2: Create DataFrame
df = pd.DataFrame(dataset.data, columns=dataset.feature_names)
# Step 3: Add Target Column
df["target"] = dataset.target

# Step 4: Remap Target
# 0 = Benign
# 1 = Malignant

df["target"] = 1 - df["target"]
# Step 5: Display Dataset
#print(df.head())
#print("Dataset Shape:", df.shape)

#print("Class Distribution:")
#print(df["target"].value_counts())



#      Original Data
#             569 Rows
#                 │
#          Train-Test Split
#                 │
#        ┌────────┴────────┐
#        ▼                 ▼
#  Training Data       Test Data
#    455 Rows          114 Rows
#        │                 │
#       EDA              Reserved
#  Preprocessing       Final Evaluation
#  Model Training

# Step 6: Set Project Path
project_root = Path(__file__).resolve().parent.parent

data_path = project_root / "data" / "breast_cancer.csv"

# Step 7: Save Dataset
df.to_csv(data_path, index=False)

#print("Dataset saved successfully:", data_path)

# Separate Features and Target
X = df.drop("target", axis=1)
y = df["target"]

# Split Dataset
X_train, X_test, y_train, y_test = train_test_split(
    X,
    y,
    test_size=0.2,
    random_state=42,
    stratify=y
)
# Combine Training Data for EDA
train_df = X_train.copy()
train_df["target"] = y_train

#print("Training Shape:", train_df.shape)
#print("Testing Shape:", X_test.shape)

#print("\n===== DATASET INFORMATION =====")

#train_df.info()

#Data Types Check
#print("\n===== DATA TYPES =====")

#print(train_df.dtypes)

#print("\nData Type Counts:")

#print(train_df.dtypes.value_counts())

# find columns names
#print("\n===== COLUMN NAMES =====")

for index, column in enumerate(train_df.columns, start=1):
    #print(index, column)
    pass

# First & Last records
#print("\n===== FIRST FIVE RECORDS =====")
#print(train_df.head())

#print("\n===== LAST FIVE RECORDS =====")
#print(train_df.tail())

# Check random records
#print("\n===== RANDOM FIVE RECORDS =====")

#print(train_df.sample(5, random_state=42))

#Statistical Summary
# Descriptive Statistics
#print("\n===== DESCRIPTIVE STATISTICS =====")
# Drop 'target' because we only need statistical analysis of the 30 input features
features = train_df.drop("target", axis=1)
#print(features.describe().T)

#Complete Statistical Analysis
#print("\n===== COMPLETE FEATURE ANALYSIS =====")

summary = pd.DataFrame({
    "Mean": features.mean(),
    "Median": features.median(),
    "Std": features.std(),
    "Variance": features.var(),
    "Min": features.min(),
    "Max": features.max(),
    "Range": features.max() - features.min(),
    "Q1": features.quantile(0.25),
    "Q3": features.quantile(0.75),
    "Skewness": features.skew(),
    "Kurtosis": features.kurtosis()
})

summary["IQR"] = summary["Q3"] - summary["Q1"]

#print(summary.round(4))

#Statistical Report Save
# Save Statistical Summary

summary_path = project_root / "data" / "statistical_summary.csv"

summary.to_csv(summary_path)

#print("Statistical Summary Saved:", summary_path)

#Missing Value Detection & Handling
#We check for missing values because they can cause errors during training or reduce the performance of many ML algorithms.

# Step 3.3: Missing Value Analysis

print("\n===== MISSING VALUE ANALYSIS =====")

missing_summary = pd.DataFrame({
    "Missing_Count": train_df.isnull().sum(),
    "Missing_Percentage": train_df.isnull().mean() * 100
})

#print(missing_summary)
total_missing = train_df.isnull().sum().sum()

print("Total Missing Values:", total_missing)

if total_missing == 0:
    print("No missing values found.")
else:
    print("Missing values need to be handled.")

# Missing Values Heatmap

#plt.figure(figsize=(14, 5))

sns.heatmap(
    train_df.isnull(),
    cbar=False,
    cmap="viridis"
)

#plt.title("Missing Values Heatmap")
#plt.tight_layout()
# #plt.show()


#Duplicate Records Detection
# Duplicate records can cause the following problems:

# The model may give too much importance to certain patterns.
# Having the same records in both the training and testing sets can cause data leakage.
# The model's evaluation can be misleading.
# Training time may increase.
# Step 3.4: Duplicate Records Analysis

print("\n===== DUPLICATE RECORDS ANALYSIS =====")

duplicate_count = train_df.duplicated().sum()

duplicate_percentage = (
    duplicate_count / len(train_df)
) * 100

#print("Total Duplicate Records:", duplicate_count)
#print("Duplicate Percentage:", duplicate_percentage)

if duplicate_count > 0:
    print("\nDuplicate Records:")

    print(train_df[train_df.duplicated(keep=False)])

else:
    print("No duplicate records found.")

#Data Leakage Check
#print("\n===== FEATURE OVERLAP CHECK =====")

overlap = X_train.merge(
    X_test,
    how="inner"
)

#print("Matching Feature Rows:", len(overlap))

#Class Imbalance Analysis
# Step 3.5: Class Imbalance Analysis

print("\n===== CLASS IMBALANCE ANALYSIS =====")

class_counts = train_df["target"].value_counts()

class_percentage = train_df["target"].value_counts(
    normalize=True
) * 100

class_summary = pd.DataFrame({
    "Count": class_counts,
    "Percentage": class_percentage
})

class_summary.index = class_summary.index.map({
    0: "Benign",
    1: "Malignant"
})

print(class_summary.round(2))

# Calculate Imbalance Ratio

imbalance_ratio = class_counts.max() / class_counts.min()

print("Imbalance Ratio:", round(imbalance_ratio, 2))

#Class Distribution Visualization Graphical Analysis
#plt.figure(figsize=(7, 5))

ax = sns.countplot(
    x="target",
    data=train_df,
    color="steelblue"
)

ax.bar_label(ax.containers[0])

#plt.xticks([0, 1], ["Benign", "Malignant"])
#plt.title("Training Data - Class Distribution")
#plt.xlabel("Class")
#plt.ylabel("Number of Records")
#plt.tight_layout()
##plt.show()

#We can see that the dataset is imbalanced, with more benign cases than malignant cases.
#  This imbalance can affect the performance of machine learning models, 
# so we may need to consider techniques to address this issue during model training. 
#But we will not use SMOTE we use below technique to handle class imbalance in our model training phase.
# Original Training Data
#          ↓
# Baseline Model Training
#          ↓
# Precision, Recall, F1, PR-AUC
#          ↓
# Is the minority class performance poor?
#          │
#      ┌───┴───┐
#      ▼       ▼
#     Yes      No
#      │       │
#  Class Weight  Continue
#  or SMOTE
#      │
#      ▼
# Validation Performance Comparison

#Histogram & Distribution Analysis Now we will look at
#  the distribution of all 30 features and understand which features may need transformation or scaling.
print("\n===== DISTRIBUTION ANALYSIS =====")

#plt.figure(figsize=(8, 5))

sns.histplot(
    data=train_df,
    x="mean radius",
    bins=30,
    kde=True
)

#plt.title("Mean Radius Distribution")
#plt.xlabel("Mean Radius")
#plt.ylabel("Frequency")
#plt.tight_layout()
##plt.show()

# Distribution of All Numerical Features

features.hist(
    bins=30,
    figsize=(22, 20),
    color="steelblue",
    edgecolor="black"
)

# plt.suptitle(
#     "Distribution of All 30 Features",
#     fontsize=20
# )

#plt.tight_layout()
##plt.show()

# Comparing the Distribution of Benign and Malignant

# This is an important part of our classification project.

# Class-wise Feature Distribution

#plt.figure(figsize=(10, 6))

sns.histplot(
    data=train_df,
    x="mean radius",
    hue="target",
    bins=30,
    kde=True,
    palette={0: "green", 1: "red"},
    alpha=0.4
)

#plt.title("Mean Radius - Benign vs Malignant")
#plt.xlabel("Mean Radius")
#plt.tight_layout()
##plt.show()

# What to Identify from a Histogram

# Distribution	Visual Shape	Possible Action
# Normal	Bell-shaped	StandardScaler
# Right-skewed	Long tail on the right	Evaluate log transformation
# Left-skewed	Long tail on the left	Evaluate power transformation
# Uniform	Roughly even spread	Scale based on the algorithm
# Bimodal	Two peaks	Check for separate groups or patterns
# Outliers	Values far from the rest	Analyze using IQR or Z-score

# Summary: A histogram shows the shape of a feature's distribution, which helps us decide whether it may need scaling, 
# transformation or outlier analysis.

# Histogram = Distribution
# KDE = Smooth Distribution
# Class-wise Histogram = Class Separation

# Skewness & Kurtosis Analysis

# In the previous step, we understood the distributions by looking at graphs. Now we will analyze them using numerical values.

# 1. What does skewness tell us?

# Skewness tells us in which direction the data distribution is unevenly spread.

# What does kurtosis tell us?

# Kurtosis helps us understand the extreme values in a distribution and how heavy its tails are.

# Pandas' kurtosis() returns excess kurtosis.

# Kurtosis	Distribution	Meaning
# Around 0	Mesokurtic	Kurtosis similar to a normal distribution
# Positive	Leptokurtic	Relatively heavy tails
# Negative	Platykurtic	Relatively light tails

# Step 3.7: Skewness and Kurtosis Analysis

print("\n===== SKEWNESS AND KURTOSIS =====")

distribution_summary = pd.DataFrame({
    "Skewness": features.skew(),
    "Kurtosis": features.kurtosis()
})

#print(distribution_summary.round(4))

#Recognize Highly Skewed Features
# Identify Highly Skewed Features

highly_skewed = distribution_summary[
    distribution_summary["Skewness"].abs() > 1
]

print("\n===== HIGHLY SKEWED FEATURES =====")

print(highly_skewed)

#Skewness Visualization
#plt.figure(figsize=(10, 10))

distribution_summary["Skewness"].sort_values().plot(
    kind="barh",
    color="steelblue"
)

#plt.axvline(x=0, color="black")

#plt.axvline(x=1, color="red", linestyle="--")

#plt.axvline(x=-1, color="red", linestyle="--")

#plt.title("Feature-wise Skewness")
#plt.xlabel("Skewness")
#plt.tight_layout()
##plt.show()

#Box Plot Analysis

#Now we will use box plots to examine the distribution of the features and identify potential outliers.

# Box Plot Analysis

print("\n===== BOX PLOT ANALYSIS =====")

plt.figure(figsize=(8, 5))

sns.boxplot(
    x=train_df["mean radius"],
    color="skyblue"
)

plt.title("Box Plot - Mean Radius")
plt.xlabel("Mean Radius")
plt.tight_layout()
#plt.show()

# Class-wise Box Plot

plt.figure(figsize=(8, 5))

sns.boxplot(
    data=train_df,
    x="target",
    y="mean radius",
    hue="target",
    palette="Set2",
    legend=False
)

plt.xticks([0, 1], ["Benign", "Malignant"])

plt.title("Mean Radius - Benign vs Malignant")
plt.tight_layout()
#plt.show()

#Box plaot of all features
# Box Plot for All Features

fig, axes = plt.subplots(6, 5, figsize=(20, 18))

for column, ax in zip(features.columns, axes.flatten()):

    sns.boxplot(
        x=features[column],
        ax=ax,
        color="skyblue"
    )

    ax.set_title(column)
    ax.set_xlabel("")

plt.tight_layout()
#plt.show()

#IQR Outlier Detection
# Why do we use IQR?

# To identify outliers in skewed data.
# It is less affected by extreme values than the mean and standard deviation.
# The data does not need to be normally distributed.

# IQR Outlier Detection

print("\n===== IQR OUTLIER DETECTION =====")

Q1 = features.quantile(0.25)
Q3 = features.quantile(0.75)

IQR = Q3 - Q1

lower_bound = Q1 - 1.5 * IQR
upper_bound = Q3 + 1.5 * IQR

# Identify outliers

outliers = (
    (features < lower_bound) |
    (features > upper_bound)
)

# Count outliers per feature

outlier_count = outliers.sum()

# Calculate outlier percentage

outlier_percentage = (
    outlier_count / len(features)
) * 100

#Outlier Summary Report
# Create Outlier Summary

outlier_summary = pd.DataFrame({
    "Q1": Q1,
    "Q3": Q3,
    "IQR": IQR,
    "Lower Bound": lower_bound,
    "Upper Bound": upper_bound,
    "Outlier Count": outlier_count,
    "Outlier Percentage": outlier_percentage
})

outlier_summary = outlier_summary.sort_values(
    by="Outlier Percentage",
    ascending=False
)

print(outlier_summary.round(2).to_string())

# Save Outlier Report

outlier_summary.to_csv(
    project_root / "data" / "iqr_outlier_summary.csv"
)

# Extracting Unique Rows Containing Outliers
# Rows containing at least one outlier

outlier_rows = train_df[outliers.any(axis=1)]

print("Total Training Records:", len(train_df))

print("Rows Containing Outliers:", len(outlier_rows))

print(
    "Affected Rows Percentage:",
    round(len(outlier_rows) / len(train_df) * 100, 2)
)

#So far, we have identified outliers using IQR. Now we will identify outliers using the Z-score and compare both techniques.

# 1. What is a Z-score?

# A Z-score tells us how many standard deviations a value is from its mean.

# Z-Score Outlier Summary

mean = features.mean()
std = features.std()
z_scores = (features - mean) / std
z_outliers = z_scores.abs() > 3
z_outlier_count = z_outliers.sum()
z_outlier_percentage = (z_outlier_count / len(features)) * 100

z_summary = pd.DataFrame({
    "Mean": mean,
    "Standard Deviation": std,
    "Outlier Count": z_outlier_count,
    "Outlier Percentage": z_outlier_percentage
})

z_summary = z_summary.sort_values(
    by="Outlier Percentage",
    ascending=False
)

print(z_summary.round(2).to_string())

z_summary.to_csv(
    project_root / "data" / "zscore_outlier_summary.csv"
)

#Plotting Z-Score Outliers
# Compare Outliers Graphically

comparison = pd.DataFrame({
    "IQR Percentage": outlier_summary["Outlier Percentage"],
    "Z-Score Percentage": z_summary["Outlier Percentage"]
}).fillna(0)

comparison[["IQR Percentage", "Z-Score Percentage"]].plot(
    kind="barh",
    figsize=(12, 12),
    color=["steelblue", "tomato"]
)

plt.title("IQR vs Z-Score Outlier Comparison")
plt.xlabel("Outlier Percentage")
plt.ylabel("Features")
plt.tight_layout()
#plt.show()

#IQR = Distance between the quartiles (Q3 − Q1)
#Z-Score = Distance from the mean (in standard deviations)

# Correlation Matrix & Heatmap Analysis

# Now we will understand how strongly the features in our dataset are related to each other and which features may be useful for predicting the target.

# 1. What is correlation?

# Correlation tells us the direction and strength of the relationship between two variables.
# Pearson Correlation Analysis

print("\n===== PEARSON CORRELATION MATRIX =====")

pearson_corr = features.corr(method="pearson")

print(pearson_corr.round(2))

pearson_corr.to_csv(
    project_root / "data" / "pearson_correlation.csv"
)

# Gharphical Representation of Correlation Matrix in heatmap form
# Pearson Correlation Heatmap

plt.figure(figsize=(18, 14))

sns.heatmap(
    pearson_corr,
    cmap="coolwarm",
    vmin=-1,
    vmax=1,
    center=0,
    annot=False
)

plt.title("Pearson Correlation Heatmap")

plt.tight_layout()

#plt.show()

# Spearman Correlation Analysis

print("\n===== SPEARMAN CORRELATION MATRIX =====")

spearman_corr = features.corr(method="spearman")

print(spearman_corr.round(2))

spearman_corr.to_csv(
    project_root / "data" / "spearman_correlation.csv"
)

#Feature vs Target Correlation

# Now we will see which features have a strong linear relationship with our target.
target_corr = features.corrwith(train_df["target"])

plt.figure(figsize=(10, 12))

target_corr.sort_values().plot(
    kind="barh",
    color="steelblue"
)

plt.axvline(x=0, color="black")

plt.title("Feature Correlation with Target")

plt.xlabel("Correlation")

plt.tight_layout()

# plt.show()
# Short Trick
# Pearson = Line
# Spearman = Rank
# Kendall = Rank Agreement
# Correlation ≠ Causation

# Multicollinearity & VIF Analysis

# Now we will find out which features in our dataset provide similar information and how this affects the ML model.

# 1. What is multicollinearity?

# Multicollinearity occurs when two or more independent features are highly correlated with each other.
# Multicollinearity Analysis

print("\n===== HIGHLY CORRELATED FEATURES =====")

correlation_threshold = 0.90

high_corr_pairs = []

for i in range(len(pearson_corr.columns)):

    for j in range(i + 1, len(pearson_corr.columns)):

        correlation_value = pearson_corr.iloc[i, j]

        if abs(correlation_value) > correlation_threshold:

            high_corr_pairs.append({
                "Feature 1": pearson_corr.columns[i],
                "Feature 2": pearson_corr.columns[j],
                "Correlation": correlation_value
            })

high_corr_df = pd.DataFrame(
    high_corr_pairs,
    columns=["Feature 1", "Feature 2", "Correlation"]
)

print(high_corr_df.round(4).to_string(index=False))

high_corr_df.to_csv(
    project_root / "data" / "highly_correlated_features.csv",
    index=False
)

# VIF: Variance Inflation Factor

# Correlation mainly shows the relationship between two features, while VIF shows how
# strongly one feature is related to the combination of all the other features.
 #. Calculate VIF
 # Variance Inflation Factor Analysis

print("\n===== VIF ANALYSIS =====")

# Add intercept for auxiliary regression

X_vif = add_constant(features)

vif_data = pd.DataFrame()

vif_data["Feature"] = features.columns

vif_data["VIF"] = [
    variance_inflation_factor(X_vif.values, i)
    for i in range(1, X_vif.shape[1])
]

vif_data = vif_data.sort_values(
    by="VIF",
    ascending=False
)

print(vif_data.round(2).to_string(index=False))

vif_data.to_csv(
    project_root / "data" / "vif_analysis.csv",
    index=False
)
# Combined Feature Analysis

mi_summary = pd.DataFrame({
    "Feature": features.columns,
    "MI Score": mutual_info_classif(
        features,
        train_df["target"],
        random_state=42
    )
})

feature_analysis = pd.DataFrame({
    "Pearson Correlation": target_corr,
    "Absolute Correlation": target_corr.abs(),
    "Mutual Information": mi_summary.set_index(
        "Feature"
    )["MI Score"]
})

feature_analysis = feature_analysis.sort_values(
    by="Mutual Information",
    ascending=False
)

print("\n===== FINAL FEATURE ANALYSIS =====")

print(feature_analysis.round(4).to_string())

feature_analysis.to_csv(
    project_root / "data" / "final_feature_analysis.csv"
)

print("\n===== EDA COMPLETED SUCCESSFULLY =====")