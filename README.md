# ASSIGNMENT 6: DIMENSIONALITY REDUCTION

## Student Information

- **Name:** Rehemet Muhamed
- **ID:** 1618/16
- **Assignment:** Assignment 6 – Dimensionality Reduction
- **Project Use Case:** Student Performance Prediction
- **Programming Language:** Python

---

## 1. Project Overview

This project demonstrates dimensionality reduction techniques using the UCI Student Performance Dataset. The main goal is to study how a dataset with many input features can be simplified while preserving useful information for analysis and machine learning.

The project covers two main approaches:

1. **Feature Selection:** selecting a smaller subset of the original input features.
2. **Feature Extraction:** transforming the original input features into a smaller number of new components.

The project also uses the processed student data to build a machine learning model that predicts whether a student will pass or fail based on the available student information.

The program demonstrates three feature-selection techniques and six feature-extraction techniques, as required by the assignment.

---

## 2. Dataset Description

### 2.1 Dataset Name

**UCI Student Performance Dataset**

Official dataset page:

[UCI Student Performance Dataset](https://archive.ics.uci.edu/dataset/320/student+performance)

The dataset was collected to study student achievement in secondary education. It contains student demographic, social, school-related, and academic information.

The UCI dataset provides two subject files:

- `student-mat.csv` – Mathematics student performance.
- `student-por.csv` – Portuguese language student performance.

This project uses **`student-mat.csv`**, the Mathematics dataset.

### 2.2 Dataset Download

The Python program automatically downloads the official UCI dataset ZIP file when `student-mat.csv` is not already available in the project's `data` folder.

Therefore, an internet connection is required the first time the program runs. After the file has been downloaded, the program can use the local copy.

### 2.3 Dataset Features

The dataset contains different types of information about students.

Examples include:

| Feature | Description |
|---|---|
| school | Student's school |
| sex | Student's sex as recorded in the dataset |
| age | Student's age |
| address | Type of home address |
| famsize | Family size category |
| Pstatus | Parents' cohabitation status |
| Medu | Mother's education |
| Fedu | Father's education |
| studytime | Weekly study-time category |
| failures | Number of past class failures |
| schoolsup | Whether the student receives extra educational support |
| internet | Whether the student has internet access |
| absences | Number of school absences |
| G1 | First-period grade |
| G2 | Second-period grade |
| G3 | Final grade |

The original dataset contains additional columns. The program uses the available columns as input features, except for `G3`, which is used to create the prediction target.

---

## 3. Problem Definition and Target Variable

The use case is **Student Performance Prediction**.

The purpose is to predict whether a student passes or fails based on student information and earlier academic performance.

The original dataset contains a final-grade column named `G3`. The program converts this numerical grade into a binary target:

- **Fail (0):** final grade `G3` is less than 10.
- **Pass (1):** final grade `G3` is 10 or greater.

In the program, the target is created using the following rule:

```python
y = (df["G3"] >= 10).astype(int)
```

The `G3` column is then removed from the input features:

```python
X = df.drop(columns=["G3"])
```

### Why is G3 removed?

`G3` is the final grade used to determine whether the student passes or fails. If it were also included as an input feature, the model would receive the answer it is expected to predict. This is called **target leakage**.

Therefore, `G3` must not be included in the input data.

### Why are G1 and G2 retained?

`G1` and `G2` represent grades from earlier periods. They are retained because they can provide useful information for predicting the final grade.

**Important limitation:** Because G1 and G2 are available as input features, this experiment predicts final performance after earlier grades have been recorded. It does not represent a prediction made at the beginning of the school year before any grades are available.

---

## 4. What Is Dimensionality Reduction?

Dimensionality reduction is a machine learning and data-processing technique used to reduce the number of input features or dimensions in a dataset while preserving as much important information as possible.

A dataset may contain many features. Some features may be irrelevant, redundant, or strongly related to other features. Having too many features can increase computation time, make analysis more difficult, and sometimes reduce model performance.

Dimensionality reduction addresses this problem by simplifying the dataset.

### Main Benefits

1. **Reduces complexity:** It decreases the number of features that must be processed.
2. **Improves visualization:** It can represent high-dimensional data in two or three dimensions.
3. **Reduces computation:** Fewer dimensions can make some machine learning operations faster.
4. **Removes redundancy:** It can reduce repeated or highly correlated information.
5. **Supports analysis:** It can make patterns and relationships in data easier to explore.

### Two Main Approaches

- **Feature Selection:** Chooses some of the existing features and removes the others.
- **Feature Extraction:** Creates new, lower-dimensional features by transforming the original features.

---

## 5. How Dimensionality Reduction Works

A typical dimensionality-reduction process follows these steps:

### Step 1: Collect the Dataset

Load the student information from the UCI Student Performance Dataset.

### Step 2: Identify the Target

Use the final grade `G3` to create the Pass/Fail target.

### Step 3: Prepare the Input Features

Remove `G3` from the input data. Separate numerical and categorical columns.

### Step 4: Handle Missing Values

The program uses median imputation for numerical features and most-frequent-value imputation for categorical features.

### Step 5: Convert Categorical Features

Machine learning algorithms require numerical input. The program uses One-Hot Encoding to convert categorical values into numerical columns.

### Step 6: Scale Numerical Features

StandardScaler transforms numerical features so that they have a comparable scale. This is important for methods such as PCA, LDA, t-SNE, ICA, and neural networks.

### Step 7: Apply Dimensionality Reduction

Apply feature-selection methods to select useful original features and feature-extraction methods to create lower-dimensional representations.

### Step 8: Train and Evaluate a Model

Train a Random Forest classifier to predict Pass/Fail and evaluate its predictions on a held-out test set.

---

## 6. Feature Selection Techniques

Feature selection chooses a subset of the original features. It does not create new features. The selected features keep their original meaning.

This project demonstrates three feature-selection approaches.

### 6.1 Filter Method – SelectKBest with ANOVA F-test

The Filter Method selects features using statistical measures. It evaluates the relationship between each feature and the target without repeatedly training a machine learning model.

In this project, `SelectKBest` with the ANOVA F-test is used.

**How it works:**

1. Calculate an ANOVA F-score for each feature in relation to the Pass/Fail target.
2. Rank the features according to their scores.
3. Select the features with the highest scores.

The program selects up to 10 features, depending on the number of available input features.

**Example from this project:** The method evaluates student features such as study time, absences, earlier grades, and other encoded information to identify features that are statistically associated with Pass/Fail.

**Advantages:**
- Simple and fast.
- Does not require training a separate model for every feature subset.
- Useful for reducing a large number of features.

**Limitation:**
- Evaluates features individually and may not identify useful combinations of features.

### 6.2 Wrapper Method – Recursive Feature Elimination (RFE)

The Wrapper Method evaluates feature subsets by repeatedly training a machine learning estimator.

This project uses Recursive Feature Elimination (RFE) with Logistic Regression.

**How it works:**

1. Start with the available input features.
2. Train the Logistic Regression estimator.
3. Use the estimator's feature coefficients to rank features.
4. Remove the least important feature or features.
5. Repeat until the requested number of features remains.

The program selects up to 10 features.

**Example from this project:** RFE repeatedly evaluates the student features and removes features that contribute less to the Logistic Regression model until the selected subset remains.

**Advantages:**
- Evaluates features in the context of a learning model.
- Can find useful feature subsets.

**Limitations:**
- Usually takes more computation than a simple filter method.
- Results depend on the selected estimator.

### 6.3 Embedded Method – Random Forest Feature Importance

The Embedded Method performs feature selection as part of model training.

This project uses Random Forest feature importance.

**How it works:**

1. Train a Random Forest classifier using the training data.
2. Calculate the importance score of each input feature.
3. Rank the features by importance.
4. Identify the highest-ranked features.

The program displays up to 10 top-ranked features.

**Example from this project:** Random Forest evaluates the contribution of student information, including earlier grades and other features, when building its decision trees.

**Advantages:**
- Feature evaluation is integrated into model training.
- Can capture some nonlinear relationships.
- Can be more efficient than evaluating many subsets separately.

**Limitation:**
- Importance scores can be affected by the data and the model settings. They should not automatically be interpreted as proof of causation.

---

## 7. Feature Extraction Techniques

Feature extraction transforms the original features into a smaller number of new features, often called components or representations.

Unlike feature selection, the resulting components may combine information from several original features.

This project demonstrates six feature-extraction methods.

### 7.1 Principal Component Analysis (PCA)

**PCA** is an unsupervised dimensionality-reduction technique that transforms the original features into new components.

PCA finds directions that preserve as much variance in the data as possible.

**How it works:**

1. Prepare and scale the input features.
2. Calculate the directions of greatest variance.
3. Rank the directions according to the variance they explain.
4. Select the first components.
5. Transform the original data into the selected components.

**Use in this project:** PCA reduces the processed student data to two components for visualization.

**Main idea:** Maximum variance.

**Limitation:** PCA does not use Pass/Fail labels when finding its components, so the components are not necessarily the best ones for separating the two classes.

### 7.2 Linear Discriminant Analysis (LDA)

**LDA** is a supervised dimensionality-reduction technique. It uses known class labels to find directions that separate classes.

In this project, the classes are Fail and Pass.

**How it works:**

1. Use the input features and their class labels.
2. Calculate information about variation within each class and between classes.
3. Find directions that increase class separation.
4. Transform the data into discriminant components.

For a two-class problem, LDA can produce at most one discriminant component.

**Use in this project:** LDA transforms the training data into one component that aims to separate Fail and Pass students. The program displays it in a two-dimensional plot by adding a zero-valued second plotting coordinate.

**Main idea:** Class separation.

### 7.3 t-Distributed Stochastic Neighbor Embedding (t-SNE)

**t-SNE** is a nonlinear dimensionality-reduction technique mainly used to visualize high-dimensional data.

It attempts to preserve local similarities. Points that are close to one another in the original high-dimensional space are encouraged to remain close in the lower-dimensional representation.

**How it works:**

1. Measure similarities between data points in the original feature space.
2. Represent those similarities in a lower-dimensional space.
3. Optimize the lower-dimensional representation so that local neighborhood relationships are represented as well as possible.

**Use in this project:** t-SNE transforms the training data into two dimensions for visualization.

**Main idea:** Local similarities.

**Limitation:** t-SNE plots are primarily visualization tools. Distances between far-apart clusters should not automatically be interpreted as meaningful global distances.

### 7.4 Uniform Manifold Approximation and Projection (UMAP)

**UMAP** is a nonlinear dimensionality-reduction technique used for visualization and other lower-dimensional representations.

It aims to preserve local structure and can retain some aspects of global structure.

**How it works:**

1. Identify neighborhoods among data points.
2. Build a representation of the relationships between neighboring points.
3. Find a lower-dimensional arrangement that preserves important relationships.

**Use in this project:** UMAP reduces the training data to two dimensions for visualization.

**Main idea:** Local structure and some global structure.

**Limitation:** The result can depend on parameters such as the number of neighbors and minimum distance.

### 7.5 Autoencoder

An **Autoencoder** is a neural-network approach that learns a compressed representation of input data and attempts to reconstruct the original input from that representation.

It has two main parts:

- **Encoder:** Compresses the original input into a smaller representation.
- **Decoder:** Reconstructs the input from the compressed representation.

**How it works:**

1. Give the original input features to the encoder.
2. Compress the input through hidden layers.
3. Store the compressed representation in a bottleneck layer.
4. Use the decoder layers to reconstruct the original input.
5. Train the network to reduce reconstruction error.

**Use in this project:** The program uses scikit-learn's `MLPRegressor` as a feed-forward neural network trained to reconstruct its own input. Its two-neuron bottleneck layer is used as the compressed representation.

**Main idea:** Neural compressed representation.

**Implementation note:** This is a neural-network autoencoder-style demonstration implemented with `MLPRegressor`; it does not use TensorFlow or Keras.

### 7.6 Independent Component Analysis (ICA)

**ICA** is a feature-extraction technique that attempts to separate a multivariate signal into statistically independent components.

It is often used when observed data is considered to be a mixture of underlying independent sources.

**How it works:**

1. Start with the original numerical input features.
2. Estimate statistically independent directions.
3. Transform the original data into independent components.

**Use in this project:** FastICA transforms the processed student data into two components for visualization.

**Main idea:** Independent components.

**Limitation:** ICA assumes a suitable independent-source structure. Its components may not necessarily correspond to meaningful student characteristics.

---

## 8. Machine Learning Model: Pass/Fail Prediction

After preparing the data, the project trains a Random Forest classifier.

### Why Random Forest?

Random Forest is an ensemble learning algorithm that combines predictions from multiple decision trees. It can model nonlinear relationships and is suitable for classification tasks.

### Training Process

1. Split the dataset into training and testing sets.
2. Use 75% of the data for training.
3. Use 25% of the data for testing.
4. Preserve the Pass/Fail class proportions with stratified splitting.
5. Train the Random Forest classifier using the training data.
6. Predict Pass/Fail labels for the test data.

The program uses a fixed random state (`42`) so that the split and randomized model steps can be reproduced under the same software environment.

### Evaluation

The program reports:

- **Accuracy:** The proportion of test examples classified correctly.
- **Precision:** Of the examples predicted as a class, the proportion that truly belong to that class.
- **Recall:** Of the actual examples in a class, the proportion correctly identified.
- **F1-score:** The harmonic mean of precision and recall.
- **Confusion Matrix:** A table comparing actual and predicted classes.

The actual metric values are produced when the program runs. They should be reported from the user's own execution rather than guessed in advance.

---

## 9. Data Preprocessing Details

The program prepares the dataset before applying the feature-selection and feature-extraction methods.

### Numerical Features

- Missing numerical values are replaced with the median.
- Numerical values are standardized using `StandardScaler`.

### Categorical Features

- Missing categorical values are replaced with the most frequent value.
- Categorical values are converted into numerical columns using One-Hot Encoding.

### Train/Test Split

The data is divided into training and testing subsets using stratified sampling.

**Implementation note:** In this version, preprocessing is fitted before the train/test split. For a stricter machine-learning evaluation, the preprocessing transformer should be fitted on the training data only and then applied to the test data. The final classification metrics may therefore be affected by preprocessing information from the full dataset. This is a limitation to disclose or improve before treating the evaluation as a fully leakage-free estimate.

---

## 10. Project Folder Structure

After running the program, the project folder should look similar to this:

```text
Dimensionality_Reduction_Project/
│
├── dimensionality_reduction.py
├── README.md
│
├── data/
│   ├── student-mat.csv
│   └── student-performance.zip
│
└── results/
    ├── 01_pca.png
    ├── 02_lda.png
    ├── 03_tsne.png
    ├── 04_umap.png
    ├── 05_autoencoder.png
    ├── 06_ica.png
    ├── 07_confusion_matrix.png
    └── model_evaluation.txt
```

The `data` and `results` folders are created automatically by the program when needed.

---

## 11. Software and Libraries

### Software

- Python 3.10 or newer is recommended.
- Visual Studio Code, PyCharm, or another Python editor can be used.
- An internet connection is needed for the first dataset download and any missing package installation.

### Python Libraries

| Library | Purpose |
|---|---|
| NumPy | Numerical arrays and mathematical operations |
| pandas | Loading and handling the dataset |
| Matplotlib | Creating and saving plots |
| scikit-learn | Preprocessing, feature selection, dimensionality reduction, neural network, and classification |
| umap-learn | UMAP dimensionality reduction |

The Python program checks for required packages and installs missing packages using pip. TensorFlow is not required by this implementation.

---

## 12. How to Install and Run the Project on Windows

### Step 1: Create a Project Folder

Create a folder, for example:

```text
Dimensionality_Reduction_Project
```

### Step 2: Save the Files

Place these two files inside the folder:

```text
dimensionality_reduction.py
README.md
```

Rename this README file to `README.md` if necessary.

### Step 3: Open the Folder in Visual Studio Code

1. Open Visual Studio Code.
2. Select **File → Open Folder**.
3. Select `Dimensionality_Reduction_Project`.
4. Open the terminal using **Terminal → New Terminal**.

### Step 4: Check Python

Run:

```powershell
python --version
```

If that command is not recognized, try:

```powershell
py --version
```

### Step 5: Run the Program

If Python is available through `python`, run:

```powershell
python dimensionality_reduction.py
```

Otherwise, run:

```powershell
py dimensionality_reduction.py
```

### Step 6: Wait for Execution

On the first run, the program may:

1. Download the UCI dataset.
2. Install missing Python packages.
3. Load and preprocess the dataset.
4. Perform feature selection.
5. Run the six feature-extraction demonstrations.
6. Train and evaluate the Random Forest classifier.
7. Save plots and the evaluation report in the `results` folder.

Do not close the terminal while the program is running.

---

## 13. Expected Outputs

The program saves the following output files in the `results` folder:

| File | Purpose |
|---|---|
| `01_pca.png` | Two-dimensional PCA visualization |
| `02_lda.png` | LDA class-separation visualization |
| `03_tsne.png` | t-SNE local-similarity visualization |
| `04_umap.png` | UMAP visualization |
| `05_autoencoder.png` | Autoencoder compressed representation |
| `06_ica.png` | ICA independent-component visualization |
| `07_confusion_matrix.png` | Random Forest confusion matrix |
| `model_evaluation.txt` | Accuracy, classification report, and confusion matrix values |

The terminal also displays the selected features and model evaluation information.

---

## 14. Interpretation of the Results

The generated plots provide visual demonstrations of how each method transforms the student data into a lower-dimensional representation.

- **PCA:** Shows directions that preserve high variance.
- **LDA:** Shows a projection designed to separate Pass and Fail classes.
- **t-SNE:** Shows local neighborhood relationships.
- **UMAP:** Shows a lower-dimensional representation intended to preserve local and some global structure.
- **Autoencoder:** Shows a compressed representation learned by a neural network.
- **ICA:** Shows estimated independent components.

The plots are not, by themselves, proof that one method is better than another. Their purpose is to demonstrate the different dimensionality-reduction approaches. The classification report and confusion matrix provide the model's prediction evaluation.

---

## 15. Limitations

1. The project uses the Mathematics dataset only; it does not combine the Mathematics and Portuguese files.
2. The Pass/Fail target is created from the final grade `G3` using the threshold of 10.
3. Earlier grades `G1` and `G2` are included as predictors, so the task is not an early-year prediction.
4. PCA, t-SNE, UMAP, ICA, and the autoencoder are demonstrated as transformations and visualizations; their plots do not directly establish improved classification accuracy.
5. t-SNE and UMAP visualizations can change with parameter settings and random initialization.
6. ICA results depend on the suitability of the independent-component assumptions.
7. The preprocessing in this script is fitted before the train/test split. A stricter evaluation should fit preprocessing only on the training data.
8. The program requires compatible Python packages and an internet connection for initial setup.

---

## 16. Conclusion

This project demonstrates how dimensionality reduction can be applied to the UCI Student Performance Dataset.

It explains and implements three feature-selection techniques:

- Filter Method using SelectKBest and ANOVA F-test.
- Wrapper Method using Recursive Feature Elimination.
- Embedded Method using Random Forest feature importance.

It also demonstrates six feature-extraction methods:

- PCA for maximum variance.
- LDA for class separation.
- t-SNE for local similarities.
- UMAP for local and some global structure.
- Autoencoder for neural compressed representation.
- ICA for independent components.

Finally, a Random Forest classifier is trained to predict whether a student passes or fails. The project produces visualizations and evaluation results to support understanding of dimensionality reduction and student-performance prediction.

---

## 17. Dataset Reference

Cortez, P. (2008). *Student Performance* [Dataset]. UCI Machine Learning Repository.

Official dataset page:  
https://archive.ics.uci.edu/dataset/320/student+performance

DOI:  
https://doi.org/10.24432/C5TG7T

License: CC BY 4.0.
