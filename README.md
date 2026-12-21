# DIMENSIONALITY REDUCTION USING STUDENT PERFORMANCE PREDICTION

## Student Information

**Name:** Rehemet Muhamed

**ID:** 1618/16

---

# 1. Project Overview

This project demonstrates Dimensionality Reduction techniques using the Student Performance Prediction dataset.

The dataset contains student-related information such as study time, absences, previous grades, family support, school support, and other academic characteristics.

The main purpose of this project is to reduce the number of features while preserving important information and identifying patterns in student performance data.

This project demonstrates three feature selection methods and six feature extraction algorithms:

1. PCA – Principal Component Analysis
2. LDA – Linear Discriminant Analysis
3. t-SNE – t-Distributed Stochastic Neighbor Embedding
4. UMAP – Uniform Manifold Approximation and Projection
5. Autoencoder – Neural Network Compression
6. ICA – Independent Component Analysis

# 2. What Is Dimensionality Reduction?

Dimensionality Reduction is a machine learning technique used to reduce the number of features (variables or attributes) in a dataset while preserving as much important information as possible.

In simple terms, it transforms a dataset with many features into a dataset with fewer features.

### Importance of Dimensionality Reduction

- Reduces data complexity.
- Removes irrelevant or redundant information.
- Helps visualize high-dimensional data.
- Reduces computational requirements.
- Helps identify important patterns in datasets.

# 3. How Dimensionality Reduction Works

Dimensionality Reduction works by selecting important original features or transforming existing features into a smaller number of new features.

The general process includes:

1. Load the Student Performance dataset.
2. Explore the dataset and identify its features.
3. Handle missing values.
4. Convert categorical features into numerical representations.
5. Standardize numerical features.
6. Apply feature selection techniques.
7. Apply feature extraction algorithms.
8. Visualize and compare the results.

There are two main approaches:

**Feature Selection:** Selects the most important original features without creating new features.

**Feature Extraction:** Transforms the original features into a smaller number of new features.

# 4. Feature Selection Techniques with Examples

Feature Selection is a dimensionality reduction approach that selects the most relevant original features from a dataset.

In Student Performance Prediction, possible important features include:

- Study time
- Absences
- Previous grades
- Number of failures
- Age
- School support
- Internet access

This project demonstrates three feature selection techniques.

## 4.1 Filter Method – SelectKBest

**What is it?**

The Filter Method selects important features using statistical measurements without depending on a machine learning model.

**How it works:**

1. Calculates statistical scores for each feature.
2. Measures the relationship between features and the target.
3. Ranks features based on their scores.
4. Selects the highest-scoring features.

**Example:**

SelectKBest with the ANOVA F-test identifies student characteristics that have statistical relationships with Pass and Fail outcomes.

## 4.2 Wrapper Method – Recursive Feature Elimination (RFE)

**What is it?**

The Wrapper Method evaluates different combinations of features using a machine learning model.

**How it works:**

1. Trains a machine learning model using the available features.
2. Ranks features based on their importance.
3. Removes less important features.
4. Repeats the process until the required number of features remains.

**Example:**

Recursive Feature Elimination (RFE) uses Logistic Regression to select important student-related features.

## 4.3 Embedded Method – Random Forest Feature Importance

**What is it?**

The Embedded Method performs feature selection during the training process of a machine learning model.

**How it works:**

1. Trains a Random Forest model.
2. Calculates feature importance.
3. Ranks the features.
4. Identifies the most important features.

**Example:**

Random Forest identifies which student characteristics contribute most to predicting academic performance.

# 5. Feature Extraction Algorithms

Feature Extraction transforms original features into a smaller number of new features.

This project implements six feature extraction algorithms.

## A. PCA – Principal Component Analysis

**What is PCA?**

PCA is an unsupervised dimensionality reduction algorithm that transforms original features into new principal components.

**How it works:**

1. Standardizes the dataset.
2. Identifies directions with maximum variance.
3. Calculates principal components.
4. Selects the most important components.
5. Transforms the original data into fewer dimensions.

**Application in this project:**

PCA reduces student performance features into two principal components for visualization.

The program also displays the explained variance ratio to show how much information is represented by the selected components.

**Main Purpose:** Preserves maximum variance.

## B. LDA – Linear Discriminant Analysis

**What is LDA?**

LDA is a supervised dimensionality reduction technique that identifies combinations of features that maximize separation between different classes.

**How it works:**

1. Identifies the different classes.
2. Calculates differences between class means.
3. Measures variation within each class.
4. Finds projections that maximize class separation.
5. Transforms the original data into lower dimensions.

**Application in this project:**

LDA uses student performance classes:

- Pass
- Fail

It identifies combinations of student features that help distinguish between these two classes.

Because there are two classes, LDA produces at most one discriminant component.

**Main Purpose:** Maximizes class separation.

## C. t-SNE – t-Distributed Stochastic Neighbor Embedding

**What is t-SNE?**

t-SNE is a nonlinear dimensionality reduction algorithm mainly used for visualizing high-dimensional datasets.

**How it works:**

1. Measures similarities between data points.
2. Identifies neighboring data points.
3. Preserves local similarities.
4. Maps the data into a lower-dimensional space.
5. Visualizes similar data points closer together.

**Application in this project:**

t-SNE visualizes student records in two dimensions and helps identify groups of students with similar performance patterns.

**Main Purpose:** Preserves local similarities.

## D. UMAP – Uniform Manifold Approximation and Projection

**What is UMAP?**

UMAP is a nonlinear dimensionality reduction algorithm that preserves local structure and some global structure of the dataset.

**How it works:**

1. Identifies neighboring data points.
2. Builds a representation of the data structure.
3. Creates a lower-dimensional representation.
4. Preserves important relationships between observations.

**Application in this project:**

UMAP reduces student performance data into two dimensions for visualization and helps explore similarities between student groups.

**Main Purpose:** Preserves local and some global structure.

## E. Autoencoder

**What is an Autoencoder?**

An Autoencoder is a neural network that learns compressed representations of input data.

It consists of two main parts:

- Encoder: Compresses the original input data.
- Decoder: Reconstructs the original input from the compressed representation.

**How it works:**

1. Receives the original student features.
2. The encoder compresses the information.
3. Stores the compressed representation.
4. The decoder reconstructs the original information.
5. The network learns meaningful compressed features by minimizing reconstruction error.

**Application in this project:**

The Autoencoder compresses student performance features into two values and uses the compressed representation for visualization.

**Main Purpose:** Learns compressed representations using neural networks.

## F. ICA – Independent Component Analysis

**What is ICA?**

ICA is a statistical technique that separates data into components that are as statistically independent as possible.

**How it works:**

1. Receives the original dataset.
2. Identifies statistical relationships between variables.
3. Estimates independent components.
4. Transforms the original data into independent representations.

**Application in this project:**

ICA transforms student performance data into two estimated independent components for visualization.

**Main Purpose:** Separates statistically independent components.

# 6. Python Implementation

The project is implemented using Python.

The Python file is:

`dimensionality_reduction.py`

It performs the following tasks:

1. Loads the Student Performance dataset.
2. Separates input features and target variables.
3. Handles missing values.
4. Converts categorical features into numerical values.
5. Standardizes numerical features.
6. Applies Filter, Wrapper, and Embedded feature selection.
7. Implements PCA.
8. Implements LDA.
9. Implements t-SNE.
10. Implements UMAP.
11. Implements Autoencoder.
12. Implements ICA.
13. Evaluates a baseline Student Performance classification model.
14. Generates and saves visualizations.

# 7. Dataset Description

This project uses the UCI Student Performance dataset.

The dataset contains information about students' academic performance and personal, social, and school-related characteristics.

### Target Variable

The target variable is `G3`, which represents the final student grade.

For this project, the final grade is converted into two classes:

- Pass: G3 >= 10
- Fail: G3 < 10

The G3 column is removed from the input features after creating the target classes.

The dataset includes features such as:

- Study time
- Absences
- Failures
- Age
- Previous grades
- School support
- Internet access
- Family information

### Dataset Files

You can use either:

- student-mat.csv
- student-por.csv

The dataset is available from the UCI Machine Learning Repository.

# 8. Results and Discussion

The program generates visualizations for the different dimensionality reduction algorithms.

### Expected Results

| Algorithm | Expected Result |
|---|---|
| PCA | Two principal components representing maximum variance |
| LDA | Projection that maximizes Pass/Fail separation |
| t-SNE | Two-dimensional visualization preserving local similarities |
| UMAP | Two-dimensional representation preserving local and some global structure |
| Autoencoder | Two-dimensional compressed representation |
| ICA | Two estimated independent components |

The program also displays:

- Selected features from feature selection methods.
- PCA explained variance ratio.
- Classification accuracy.
- Classification report.
- Autoencoder reconstruction loss.
- Visualizations of the reduced student data.

The visualizations help explore similarities and differences between students in the Pass and Fail classes.

# 9. Conclusion

This project demonstrates the application of Dimensionality Reduction techniques using Student Performance Prediction as a practical use case.

Feature Selection identifies important original features using Filter, Wrapper, and Embedded methods.

Feature Extraction transforms the original student information into smaller representations using PCA, LDA, t-SNE, UMAP, Autoencoder, and ICA.

Each algorithm has a different purpose. PCA preserves maximum variance, LDA maximizes class separation, t-SNE preserves local similarities, UMAP preserves local and some global structure, Autoencoder learns compressed representations, and ICA estimates statistically independent components.

Through this project, different dimensionality reduction techniques can be understood and compared using a student performance dataset.

# 10. How to Run the Project

## Step 1: Install Python

Install Python on your computer.

## Step 2: Prepare the Project Folder

Create a folder named:

`Dimensionality_Reduction_Student_Performance`

Place the following files inside it:

- dimensionality_reduction.py
- README.md
- requirements.txt
- student-mat.csv or student-por.csv

## Step 3: Install Required Libraries

Open the VS Code terminal and run:

```bash
pip install -r requirements.txt
```

## Step 4: Run the Python Program

To automatically detect the dataset:

```bash
python dimensionality_reduction.py
```

Or specify the dataset:

```bash
python dimensionality_reduction.py --data student-mat.csv
```

For testing only, the program also supports artificial demonstration data:

```bash
python dimensionality_reduction.py --demo
```

Use the real UCI dataset for your final assignment results.

## Step 5: View the Results

After running the program, the generated visualizations are saved inside the `results` folder.

# 11. Required Libraries

The project uses the following Python libraries:

1. **Pandas:** Used for loading and manipulating datasets.
2. **NumPy:** Used for numerical calculations.
3. **Matplotlib:** Used for creating visualizations.
4. **Scikit-learn:** Used for preprocessing, feature selection, classification, and dimensionality reduction.
5. **UMAP-learn:** Used for implementing UMAP.
6. **TensorFlow:** Used for implementing the Autoencoder neural network.

Install all dependencies using:

```bash
pip install -r requirements.txt
```

# 12. Project Folder Structure

```text
Dimensionality_Reduction_Student_Performance/
│
├── dimensionality_reduction.py
│
├── README.md
│
├── requirements.txt
│
├── student-mat.csv
│
└── results/
    ├── feature_selection_random_forest.png
    ├── pca.png
    ├── lda.png
    ├── tsne.png
    ├── umap.png
    ├── autoencoder.png
    └── ica.png
```

# 13. References

1. UCI Machine Learning Repository – Student Performance Dataset.
2. Scikit-learn Documentation – Machine Learning and Dimensionality Reduction.
3. UMAP Documentation – Uniform Manifold Approximation and Projection.
4. TensorFlow Documentation – Neural Networks and Autoencoders.
