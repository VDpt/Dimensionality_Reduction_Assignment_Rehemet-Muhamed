DIMENSIONALITY REDUCTION USING PCA AND LDA
===========================================

STUDENT INFORMATION
-------------------
Name: **Rehemet Muhamed**
ID:   **1618/16**


1. PROJECT OVERVIEW
-------------------
This project demonstrates two common dimensionality reduction algorithms
in machine learning:

1. PCA - Principal Component Analysis
2. LDA - Linear Discriminant Analysis

Dimensionality reduction is the process of reducing the number of features
(columns or variables) in a dataset while keeping as much useful information
as possible.

The Python program demonstrates both algorithms using small student
performance datasets. It prints the original datasets, the reduced datasets,
and the explained variance results.


2. PROJECT OBJECTIVES
---------------------
The objectives of this project are to:

- Understand the meaning of dimensionality reduction.
- Demonstrate how PCA reduces the number of features.
- Demonstrate how LDA transforms data using known class labels.
- Compare the main purposes of PCA and LDA.
- Display the results produced by both algorithms.


3. PROJECT FILE
---------------
dimensionality_reduction.py

This is the main Python program. It contains the implementation and examples
for both PCA and LDA. The program displays its results in the terminal.

README.txt

This file explains the project, the algorithms, the examples, the required
libraries, and how to run the program.


4. REQUIREMENTS
---------------
You need:

- Python 3 installed on your computer.
- pandas
- scikit-learn

The program uses the following Python libraries:

- pandas: creates and displays the example datasets.
- StandardScaler from scikit-learn: standardizes feature values.
- PCA from scikit-learn: performs Principal Component Analysis.
- LinearDiscriminantAnalysis from scikit-learn: performs Linear
  Discriminant Analysis.


5. INSTALLATION
---------------
Open a terminal (Command Prompt, PowerShell, or the VS Code terminal).

Install the required libraries by running:

    python -m pip install pandas scikit-learn

Wait until the installation is completed.


6. HOW TO RUN THE PROGRAM
-------------------------
1. Save dimensionality_reduction.py and README.txt in the same folder.
2. Open that folder in VS Code, or open a terminal in that folder.
3. Run the following command:

    python dimensionality_reduction.py

The program will execute the PCA example first and then the LDA example.
The results will be displayed in the terminal.


7. EXAMPLE 1:PCA (PRINCIPAL COMPONENT ANALYSIS)
------------------------------------------------
Definition:
PCA is an unsupervised dimensionality reduction algorithm. It transforms
features into new variables called principal components. The first principal
component captures the greatest possible variance in the data. The next
component captures as much remaining variance as possible while being
uncorrelated with the previous component.

Does PCA use class labels?
No. PCA does not need class labels to perform dimensionality reduction.

Example used in the Python program:
The PCA example uses student marks in three subjects:

- Math
- Physics
- Chemistry

These are the original three features. The program reduces them to two
principal components:

- PC1 (Principal Component 1)
- PC2 (Principal Component 2)

How PCA works in this example:
1. The program creates a dataset containing the three subject marks.
2. StandardScaler standardizes the feature values.
3. PCA is applied with n_components=2.
4. The three original features are transformed into two components.
5. The program prints the reduced dataset and the explained variance ratio.

Scientific idea behind PCA:
PCA examines the variation and relationships among the features. It finds
new directions (principal components) that capture the greatest variance.
The components are based on the mathematical properties of the data,
including eigenvectors and eigenvalues of the covariance structure.

Meaning of explained variance:
The explained variance ratio indicates how much of the dataset's variation
is represented by each principal component. For example, if PC1 explains
80% of the variance and PC2 explains 15%, the two components together
represent 95% of the original variance.


8. EXAMPLE 2: LDA (LINEAR DISCRIMINANT ANALYSIS)
------------------------------------------------
Definition:
LDA is a supervised dimensionality reduction algorithm. It uses known
class labels and finds directions that separate the classes as clearly
as possible.

Does LDA use class labels?
Yes. LDA uses the class labels when finding the discriminant components.

Example used in the Python program:
The LDA example uses student marks in three subjects:

- Math
- English
- Science

The students are assigned to three performance classes:

- Excellent
- Good
- Poor

The program reduces the three original features to two discriminant
components:

- LD1 (Linear Discriminant 1)
- LD2 (Linear Discriminant 2)

How LDA works in this example:
1. The program creates a dataset containing subject marks and performance
   labels.
2. The subject marks are separated from the performance labels.
3. StandardScaler standardizes the input features.
4. LDA uses the feature values and their class labels.
5. The program transforms the three features into two discriminant
   components.
6. The reduced dataset is printed together with each student's class label.
7. The program prints the explained variance ratio for the discriminant
   components.

Scientific idea behind LDA:
LDA calculates how the classes differ from one another. It considers:

- Within-class variation: how spread out the data points are inside each
  class.
- Between-class variation: how far apart the class means are.

LDA searches for directions that make the classes well separated. In simple
terms, it tries to keep members of the same class close together while
making different classes far apart.

Important rule:
The maximum number of LDA components is the smaller of:
    number of features
    number of classes minus 1

In this example there are three classes, so the maximum number of components
is 3 - 1 = 2. Therefore, the program uses n_components=2.


9. PCA AND LDA: MAIN DIFFERENCES
--------------------------------
PCA:
- Full name: Principal Component Analysis.
- Learning type: Unsupervised.
- Uses class labels: No.
- Main objective: Preserve as much data variance as possible.
- Example in this project: Reduce Math, Physics, and Chemistry marks to
  PC1 and PC2.

LDA:
- Full name: Linear Discriminant Analysis.
- Learning type: Supervised.
- Uses class labels: Yes.
- Main objective: Find directions that separate known classes.
- Example in this project: Reduce Math, English, and Science marks while
  considering Excellent, Good, and Poor performance classes.


10. EXPECTED PROGRAM OUTPUT
---------------------------
When you run the Python file, the terminal displays:

PCA section:
- A heading for Principal Component Analysis.
- The original student marks dataset with three features.
- The reduced dataset with PC1 and PC2.
- The explained variance ratio for PC1 and PC2.
- The total variance retained by the selected components.

LDA section:
- A heading for Linear Discriminant Analysis.
- The original student dataset and performance labels.
- The reduced dataset with LD1 and LD2.
- The performance class for each student.
- The explained variance ratio for LD1 and LD2.
- The total discriminant variance represented.

Final summary:
- PCA is unsupervised and does not use class labels.
- PCA aims to preserve maximum variance.
- LDA is supervised and uses class labels.
- LDA aims to separate known classes.

The exact numerical values are calculated by the program when it runs.

11. CONCLUSION
--------------
PCA and LDA are both dimensionality reduction techniques, but they have
different goals.

PCA reduces the number of features by preserving the greatest possible
variance in the data. It does not require class labels.

LDA uses class labels and finds new directions that help separate the
different classes.

This project demonstrates both algorithms with student-mark examples and
shows their reduced datasets and results in the terminal.



