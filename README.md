# DIMENSIONALITY REDUCTION USING STUDENT PERFORMANCE PREDICTION

## Student Information

**Name:** Rehemet Muhamed

**ID:** 1618/16

## 1. Introduction

### What is Dimensionality Reduction?

Dimensionality Reduction is a machine learning technique used to reduce the number of features (variables or attributes) in a dataset while preserving as much important information as possible.

In this project, dimensionality reduction is applied to a Student Performance Prediction dataset to reduce unnecessary features and identify the most important information affecting students' academic performance.

### Project Objective

The main objectives are:
- Reduce the number of features in the student performance dataset.
- Identify important factors affecting academic performance.
- Compare different dimensionality reduction algorithms.
- Visualize high-dimensional student data in lower dimensions.
- Understand how dimensionality reduction improves data analysis.

## 2. How Dimensionality Reduction Works

Dimensionality reduction works by transforming or selecting the original features into a smaller set of meaningful features.

The general process includes:
1. Load the student performance dataset.
2. Explore the dataset and identify its features.
3. Clean and preprocess the data.
4. Select important features.
5. Apply dimensionality reduction algorithms.
6. Transform the original dataset into fewer dimensions.
7. Visualize and compare the results.

## 3. Feature Selection Techniques with Examples

Feature Selection selects the most relevant original features without creating new features.

For Student Performance Prediction, possible important features include:

- Study time
- Absences
- Previous grades
- Family educational support
- Internet access
- Parental education
- School support

### Feature Selection Techniques

**1. Filter Method**

Uses statistical measurements to identify relevant features.

Example: Correlation analysis can identify relationships between study time and final grades.

**2. Wrapper Method**

Evaluates different feature combinations using a machine learning model.

Example: Recursive Feature Elimination (RFE) selects features that contribute most to predicting student performance.

**3. Embedded Method**

Performs feature selection during model training.

Example: Random Forest feature importance identifies which student characteristics contribute most to prediction.

## 4. Feature Extraction Algorithms

Feature Extraction transforms original features into a smaller number of new features.

### A. PCA – Principal Component Analysis

**What is PCA?**

PCA is an unsupervised dimensionality reduction algorithm that transforms original features into new principal components.

**How it works:**

1. Standardizes the dataset.
2. Calculates relationships between features.
3. Identifies directions with maximum variance.
4. Selects the principal components.
5. Transforms the original data into fewer dimensions.

**Application:**

PCA can reduce student-related features into two principal components for visualization while preserving as much variance as possible.

### B. LDA – Linear Discriminant Analysis

**What is LDA?**

LDA is a supervised dimensionality reduction technique that finds combinations of features that maximize separation between different classes.

**How it works:**

1. Identifies student performance classes.
2. Calculates differences between class means.
3. Measures variation within each class.
4. Finds projections that maximize class separation.
5. Transforms the data into a lower-dimensional representation.

**Application:**

Students can be classified into performance categories such as Pass and Fail. LDA helps identify combinations of features that distinguish these groups.

### C. t-SNE – t-Distributed Stochastic Neighbor Embedding

**What is t-SNE?**

t-SNE is a nonlinear dimensionality reduction algorithm mainly used for visualizing high-dimensional data.

**How it works:**

1. Measures similarities between data points.
2. Preserves local similarities.
3. Maps the data into a lower-dimensional space.
4. Visualizes similar student records closer together.

**Application:**

t-SNE can visualize groups of students with similar academic performance patterns.

### D. UMAP – Uniform Manifold Approximation and Projection

**What is UMAP?**

UMAP is a nonlinear dimensionality reduction algorithm that preserves local structure and some global structure.

**How it works:**

1. Identifies neighboring data points.
2. Builds a representation of the data structure.
3. Creates a lower-dimensional representation.
4. Preserves important relationships between observations.

**Application:**

UMAP can visualize student groups based on their academic characteristics and performance.

### E. Autoencoder

**What is an Autoencoder?**

An Autoencoder is a neural network that learns compressed representations of input data.

**How it works:**

1. The encoder receives the original student features.
2. It compresses the information into a smaller representation.
3. The decoder reconstructs the original input.
4. The network learns meaningful compressed features.

**Application:**

An Autoencoder can compress student information into a smaller representation while retaining important patterns.

### F. ICA – Independent Component Analysis

**What is ICA?**

ICA is a dimensionality reduction technique that separates data into statistically independent components.

**How it works:**

1. Receives the original dataset.
2. Identifies statistical relationships between variables.
3. Estimates independent components.
4. Transforms the data into independent representations.

**Application:**

ICA can identify independent patterns within student academic and behavioral information.

## 5. Python Implementation

The Python implementation demonstrates all six feature extraction algorithms:

1. PCA
2. LDA
3. t-SNE
4. UMAP
5. Autoencoder
6. ICA

It also demonstrates feature selection using appropriate techniques.

## 6. Results and Discussion

The results section compares the six algorithms based on their dimensionality reduction capabilities.

- PCA: Preserves maximum variance.
- LDA: Maximizes class separation.
- t-SNE: Preserves local similarities.
- UMAP: Preserves local and some global structure.
- Autoencoder: Learns compressed representations.
- ICA: Separates statistically independent components.

The visualizations help explain how each algorithm represents student performance data.

## 7. Conclusion

This project demonstrates how dimensionality reduction techniques can be applied to Student Performance Prediction.

Feature selection identifies the most relevant original features, while feature extraction transforms the original dataset into lower-dimensional representations.

By implementing PCA, LDA, t-SNE, UMAP, Autoencoder, and ICA, the project demonstrates different approaches to reducing dimensionality and understanding student performance data.

## 8. How to Run the Project

### Step 1: Install Python

Install Python on your computer.

### Step 2: Install Required Libraries

Run:

```bash
pip install pandas numpy matplotlib seaborn scikit-learn umap-learn tensorflow
```

### Step 3: Run the Python File

```bash
python dimensionality_reduction.py
```

### Step 4: View Results

The program displays the results and visualizations generated by the dimensionality reduction algorithms.

## 9. Required Libraries

- pandas
- numpy
- matplotlib
- seaborn
- scikit-learn
- umap-learn
- tensorflow


