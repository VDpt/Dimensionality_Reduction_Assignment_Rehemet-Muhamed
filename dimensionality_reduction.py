# Name: Rehemet Muhamed
# ID: 1618/16

"""
DIMENSIONALITY REDUCTION USING PCA AND LDA
=========================================

Install the required libraries:
    python -m pip install pandas scikit-learn

Run this file:
    python dimensionality_reduction.py

This single Python file demonstrates:
1. PCA (Principal Component Analysis)
2. LDA (Linear Discriminant Analysis)

Both examples print the original dataset, reduced dataset, and results.
"""

import pandas as pd
from sklearn.preprocessing import StandardScaler
from sklearn.decomposition import PCA
from sklearn.discriminant_analysis import LinearDiscriminantAnalysis

pd.set_option("display.width", 120)
pd.set_option("display.max_columns", None)
pd.set_option("display.precision", 3)


# ============================================================
# EXAMPLE 1: PCA - PRINCIPAL COMPONENT ANALYSIS
# ============================================================

print("=" * 65)
print("EXAMPLE 1: PCA - PRINCIPAL COMPONENT ANALYSIS")
print("=" * 65)

# Student marks dataset: three original features
pca_data = {
    "Math": [80, 70, 90, 60, 85],
    "Physics": [85, 72, 92, 65, 88],
    "Chemistry": [82, 68, 95, 62, 90]
}

pca_df = pd.DataFrame(pca_data)

print("\nOriginal Dataset (3 features):")
print(pca_df.to_string(index=False))

# Step 1: Standardize the features
scaler = StandardScaler()
pca_scaled_data = scaler.fit_transform(pca_df)

# Step 2: Reduce 3 features to 2 principal components
pca = PCA(n_components=2)
pca_reduced_data = pca.fit_transform(pca_scaled_data)

# Step 3: Display the reduced dataset
pca_result = pd.DataFrame(
    pca_reduced_data,
    columns=["PC1", "PC2"]
)

print("\nReduced Dataset (2 principal components):")
print(pca_result.to_string(index=False))

# Step 4: Display explained variance
print("\nPCA Explained Variance Ratio:")
for component, ratio in zip(
    ["PC1", "PC2"], pca.explained_variance_ratio_
):
    print(f"{component}: {ratio:.3f} ({ratio * 100:.1f}%)")

print(
    "Total variance retained: "
    f"{pca.explained_variance_ratio_.sum() * 100:.1f}%"
)


# ============================================================
# EXAMPLE 2: LDA - LINEAR DISCRIMINANT ANALYSIS
# ============================================================

print("\n" + "=" * 65)
print("EXAMPLE 2: LDA - LINEAR DISCRIMINANT ANALYSIS")
print("=" * 65)

# Student dataset with three performance classes
lda_data = {
    "Math": [90, 85, 70, 68, 40, 35],
    "English": [85, 80, 65, 70, 45, 40],
    "Science": [92, 88, 72, 65, 42, 38],
    "Performance": [
        "Excellent", "Excellent",
        "Good", "Good",
        "Poor", "Poor"
    ]
}

lda_df = pd.DataFrame(lda_data)

print("\nOriginal Dataset (3 features and 1 class label):")
print(lda_df.to_string(index=False))

# Step 1: Separate input features (X) and class labels (y)
X = lda_df[["Math", "English", "Science"]]
y = lda_df["Performance"]

# Step 2: Standardize the input features
lda_scaler = StandardScaler()
X_scaled = lda_scaler.fit_transform(X)

# Step 3: Apply LDA
# There are 3 classes, so the maximum components = 3 - 1 = 2.
lda = LinearDiscriminantAnalysis(n_components=2)
lda_reduced_data = lda.fit_transform(X_scaled, y)

# Step 4: Display the reduced dataset
lda_result = pd.DataFrame(
    lda_reduced_data,
    columns=["LD1", "LD2"]
)
lda_result["Performance"] = y.to_numpy()

print("\nReduced Dataset (2 discriminant components):")
print(lda_result.to_string(index=False))

# Step 5: Display explained variance
print("\nLDA Explained Variance Ratio:")
for component, ratio in zip(
    ["LD1", "LD2"], lda.explained_variance_ratio_
):
    print(f"{component}: {ratio:.3f} ({ratio * 100:.1f}%)")

print(
    "Total discriminant variance represented: "
    f"{lda.explained_variance_ratio_.sum() * 100:.1f}%"
)


# ============================================================
# FINAL SUMMARY
# ============================================================

print("\n" + "=" * 65)
print("FINAL SUMMARY")
print("=" * 65)
print("PCA: Unsupervised learning; does not use class labels.")
print("PCA objective: Preserve maximum variance in the data.")
print("LDA: Supervised learning; uses class labels.")
print("LDA objective: Maximize separation between known classes.")
print("\nDimensionality Reduction Examples Completed Successfully!")
