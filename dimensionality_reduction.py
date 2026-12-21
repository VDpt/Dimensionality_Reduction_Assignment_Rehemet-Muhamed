"""
Assignment 6: Dimensionality Reduction
Use case: Student Performance Prediction
Student: Rehemet Muhamed
ID: 1618/16

Dataset:
UCI Student Performance Dataset
https://archive.ics.uci.edu/dataset/320/student+performance

This program:
1. Downloads the real UCI Mathematics student dataset when it is not available locally.
2. Splits the data, then preprocesses numeric and categorical features using training data only.
3. Demonstrates Filter, Wrapper, and Embedded feature selection.
4. Demonstrates PCA, LDA, t-SNE, UMAP, Autoencoder, and ICA.
5. Trains a Random Forest model to predict Pass/Fail.
6. Saves plots and a text report in the results folder.

Run:
    python dimensionality_reduction.py

Internet is required on the first run to download the dataset and, if needed,
install the UMAP package. The autoencoder uses scikit-learn's neural network
implementation, so TensorFlow is not required.
"""

import importlib.util
import subprocess
import sys
import urllib.request
import zipfile
from pathlib import Path
import warnings

warnings.filterwarnings("ignore")

# ---------------------------------------------------------------------
# 1. Install/import required packages
# ---------------------------------------------------------------------

def ensure_package(import_name, package_name=None):
    """Install a package only if its import module is not available."""
    package_name = package_name or import_name
    if importlib.util.find_spec(import_name) is None:
        print(f"Installing required package: {package_name}")
        subprocess.check_call(
            [sys.executable, "-m", "pip", "install", package_name]
        )

ensure_package("numpy")
ensure_package("pandas")
ensure_package("matplotlib")
ensure_package("sklearn", "scikit-learn")

import numpy as np
import pandas as pd
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

from sklearn.compose import ColumnTransformer
from sklearn.preprocessing import StandardScaler, OneHotEncoder
from sklearn.impute import SimpleImputer
from sklearn.pipeline import Pipeline
from sklearn.model_selection import train_test_split
from sklearn.feature_selection import SelectKBest, f_classif, RFE
from sklearn.linear_model import LogisticRegression
from sklearn.ensemble import RandomForestClassifier
from sklearn.metrics import accuracy_score, classification_report, confusion_matrix
from sklearn.decomposition import PCA, FastICA
from sklearn.discriminant_analysis import LinearDiscriminantAnalysis
from sklearn.manifold import TSNE
from sklearn.neural_network import MLPRegressor

# ---------------------------------------------------------------------
# 2. Paths and settings
# ---------------------------------------------------------------------

BASE_DIR = Path(__file__).resolve().parent
DATA_DIR = BASE_DIR / "data"
RESULTS_DIR = BASE_DIR / "results"
DATA_DIR.mkdir(exist_ok=True)
RESULTS_DIR.mkdir(exist_ok=True)

DATASET_ZIP_URL = (
    "https://archive.ics.uci.edu/static/public/320/student+performance.zip"
)
DATA_FILE = DATA_DIR / "student-mat.csv"
RANDOM_STATE = 42

# ---------------------------------------------------------------------
# 3. Download and load the UCI dataset
# ---------------------------------------------------------------------

def load_dataset():
    """Load the UCI Mathematics student dataset, downloading it if necessary."""
    if not DATA_FILE.exists():
        print("Downloading the UCI Student Performance dataset...")
        zip_path = DATA_DIR / "student-performance.zip"
        try:
            urllib.request.urlretrieve(DATASET_ZIP_URL, zip_path)
            with zipfile.ZipFile(zip_path, "r") as archive:
                member = next(
                    (name for name in archive.namelist()
                     if name.lower().endswith("student-mat.csv")),
                    None
                )
                if member is None:
                    raise FileNotFoundError(
                        "student-mat.csv was not found inside the downloaded ZIP."
                    )
                with archive.open(member) as source, open(DATA_FILE, "wb") as target:
                    target.write(source.read())
        except Exception as exc:
            raise RuntimeError(
                "Could not download the dataset. Check your internet connection. "
                "You can also download the UCI ZIP manually and place "
                "student-mat.csv inside the data folder."
            ) from exc

    print(f"Loading dataset: {DATA_FILE}")
    return pd.read_csv(DATA_FILE, sep=";")

# ---------------------------------------------------------------------
# 4. Preprocessing
# ---------------------------------------------------------------------

def prepare_raw_data(df):
    """
    Create the Pass/Fail target and return raw input features.

    G3 is removed from X because it is used to create y.
    G1 and G2 are retained as earlier-period grades.
    """
    if "G3" not in df.columns:
        raise ValueError("The dataset must contain the final grade column G3.")

    y = (df["G3"] >= 10).astype(int)
    X = df.drop(columns=["G3"]).copy()
    return X, y.to_numpy()


def build_preprocessor(X):
    """
    Build preprocessing pipelines.

    IMPORTANT: This preprocessor is fitted only on the training data.
    The fitted transformer is then used to transform the test data.
    This prevents preprocessing data leakage.
    """
    numeric_columns = X.select_dtypes(include=["number"]).columns.tolist()
    categorical_columns = X.select_dtypes(exclude=["number"]).columns.tolist()

    numeric_pipeline = Pipeline(steps=[
        ("imputer", SimpleImputer(strategy="median")),
        ("scaler", StandardScaler())
    ])

    # Support both newer and older scikit-learn versions.
    try:
        encoder = OneHotEncoder(handle_unknown="ignore", sparse_output=False)
    except TypeError:
        encoder = OneHotEncoder(handle_unknown="ignore", sparse=False)

    categorical_pipeline = Pipeline(steps=[
        ("imputer", SimpleImputer(strategy="most_frequent")),
        ("onehot", encoder)
    ])

    return ColumnTransformer(transformers=[
        ("numeric", numeric_pipeline, numeric_columns),
        ("categorical", categorical_pipeline, categorical_columns)
    ])

# ---------------------------------------------------------------------
# 5. Feature Selection
# ---------------------------------------------------------------------

def feature_selection(X_train, y_train, feature_names):
    print("\n" + "=" * 65)
    print("FEATURE SELECTION")
    print("=" * 65)

    number_to_select = min(10, X_train.shape[1])

    # A. Filter method: SelectKBest with ANOVA F-test
    filter_selector = SelectKBest(score_func=f_classif, k=number_to_select)
    filter_selector.fit(X_train, y_train)
    filter_features = feature_names[filter_selector.get_support()]
    print("\nA. Filter Method - SelectKBest (ANOVA F-test)")
    print("Selected features:", list(filter_features))

    # B. Wrapper method: Recursive Feature Elimination
    estimator = LogisticRegression(max_iter=3000, solver="liblinear")
    rfe = RFE(estimator=estimator, n_features_to_select=number_to_select)
    rfe.fit(X_train, y_train)
    wrapper_features = feature_names[rfe.get_support()]
    print("\nB. Wrapper Method - Recursive Feature Elimination (RFE)")
    print("Selected features:", list(wrapper_features))

    # C. Embedded method: Random Forest feature importance
    forest = RandomForestClassifier(
        n_estimators=300,
        random_state=RANDOM_STATE,
        class_weight="balanced"
    )
    forest.fit(X_train, y_train)
    indices = np.argsort(forest.feature_importances_)[::-1][:number_to_select]
    embedded_features = feature_names[indices]
    print("\nC. Embedded Method - Random Forest Feature Importance")
    print("Selected features:", list(embedded_features))

    return forest

# ---------------------------------------------------------------------
# 6. Plot helper
# ---------------------------------------------------------------------

def save_scatter(reduced, y, title, filename):
    """Save a 2D plot of reduced data, colored by Pass/Fail class."""
    reduced = np.asarray(reduced)
    if reduced.shape[1] == 1:
        reduced = np.column_stack([reduced[:, 0], np.zeros(len(reduced))])

    plt.figure(figsize=(8, 6))
    scatter = plt.scatter(
        reduced[:, 0], reduced[:, 1],
        c=y, cmap="viridis", alpha=0.75, edgecolors="none"
    )
    plt.title(title)
    plt.xlabel("Component 1")
    plt.ylabel("Component 2")
    plt.colorbar(scatter, label="Class (0 = Fail, 1 = Pass)")
    plt.tight_layout()
    plt.savefig(RESULTS_DIR / filename, dpi=300)
    plt.close()

# ---------------------------------------------------------------------
# 7. Feature Extraction methods
# ---------------------------------------------------------------------

def feature_extraction(X_train, y_train):
    print("\n" + "=" * 65)
    print("FEATURE EXTRACTION")
    print("=" * 65)

    n_samples, n_features = X_train.shape
    if n_samples < 4 or n_features < 2:
        raise ValueError(
            "At least 4 training rows and 2 input features are needed "
            "for the dimensionality-reduction demonstrations."
        )

    # A. PCA: finds directions that preserve maximum variance.
    pca = PCA(n_components=2, random_state=RANDOM_STATE)
    pca_result = pca.fit_transform(X_train)
    print("\nA. PCA - Explained variance ratio:",
          np.round(pca.explained_variance_ratio_, 4))
    save_scatter(pca_result, y_train, "PCA - Maximum Variance",
                 "01_pca.png")

    # B. LDA: finds directions that best separate known classes.
    lda = LinearDiscriminantAnalysis(n_components=1)
    lda_result = lda.fit_transform(X_train, y_train)
    print("B. LDA - Class separation demonstrated.")
    save_scatter(lda_result, y_train, "LDA - Class Separation",
                 "02_lda.png")

    # C. t-SNE: preserves local neighborhood similarities.
    perplexity = min(30, max(2, (n_samples - 1) // 3))
    tsne = TSNE(
        n_components=2,
        perplexity=perplexity,
        init="pca",
        learning_rate="auto",
        random_state=RANDOM_STATE
    )
    tsne_result = tsne.fit_transform(X_train)
    print("C. t-SNE - Local similarities demonstrated.")
    save_scatter(tsne_result, y_train, "t-SNE - Local Similarities",
                 "03_tsne.png")

    # D. UMAP: preserves local structure and some global structure.
    print("Preparing UMAP...")
    ensure_package("umap", "umap-learn")
    try:
        import umap
        neighbors = min(15, n_samples - 1)
        umap_model = umap.UMAP(
            n_components=2,
            n_neighbors=neighbors,
            min_dist=0.1,
            random_state=RANDOM_STATE
        )
        umap_result = umap_model.fit_transform(X_train)
    except Exception as exc:
        raise RuntimeError(
            "UMAP could not run. Try: python -m pip install --upgrade umap-learn"
        ) from exc

    print("D. UMAP - Local and some global structure demonstrated.")
    save_scatter(umap_result, y_train, "UMAP - Local and Global Structure",
                 "04_umap.png")

    # E. Autoencoder: neural network learns a compressed representation.
    # MLPRegressor is used as a feed-forward neural network to reconstruct
    # its own input. Its 2-neuron hidden layer is the compressed code.
    print("Training neural-network autoencoder...")
    autoencoder = MLPRegressor(
        hidden_layer_sizes=(16, 8, 2, 8, 16),
        activation="relu",
        solver="adam",
        max_iter=1200,
        random_state=RANDOM_STATE,
        early_stopping=False,
        tol=1e-4
    )
    autoencoder.fit(X_train, X_train)

    # Calculate activations through the first three hidden layers.
    encoded = X_train
    for layer_index in range(3):
        encoded = encoded @ autoencoder.coefs_[layer_index]
        encoded = encoded + autoencoder.intercepts_[layer_index]
        encoded = np.maximum(encoded, 0)  # ReLU activation

    print("E. Autoencoder - Neural compressed representation demonstrated.")
    save_scatter(encoded, y_train, "Autoencoder - Compressed Representation",
                 "05_autoencoder.png")

    # F. ICA: separates statistically independent components.
    ica = FastICA(
        n_components=2,
        random_state=RANDOM_STATE,
        max_iter=2000,
        tol=0.001
    )
    ica_result = ica.fit_transform(X_train)
    print("F. ICA - Independent components demonstrated.")
    save_scatter(ica_result, y_train, "ICA - Independent Components",
                 "06_ica.png")

# ---------------------------------------------------------------------
# 8. Classification and evaluation
# ---------------------------------------------------------------------

def train_and_evaluate(X_train, X_test, y_train, y_test):
    model = RandomForestClassifier(
        n_estimators=300,
        random_state=RANDOM_STATE,
        class_weight="balanced"
    )
    model.fit(X_train, y_train)
    predictions = model.predict(X_test)

    accuracy = accuracy_score(y_test, predictions)
    report = classification_report(
        y_test, predictions,
        target_names=["Fail", "Pass"],
        zero_division=0
    )
    matrix = confusion_matrix(y_test, predictions)

    print("\n" + "=" * 65)
    print("STUDENT PERFORMANCE PREDICTION")
    print("=" * 65)
    print(f"Accuracy: {accuracy:.4f} ({accuracy * 100:.2f}%)")
    print("\nClassification Report:")
    print(report)
    print("Confusion Matrix:")
    print(matrix)

    report_path = RESULTS_DIR / "model_evaluation.txt"
    with open(report_path, "w", encoding="utf-8") as file:
        file.write("Student Performance Prediction - Model Evaluation\n")
        file.write(f"Accuracy: {accuracy:.4f} ({accuracy * 100:.2f}%)\n\n")
        file.write("Classification Report:\n")
        file.write(report)
        file.write("\nConfusion Matrix:\n")
        file.write(np.array2string(matrix))

    plt.figure(figsize=(6, 5))
    plt.imshow(matrix)
    plt.title("Random Forest Confusion Matrix")
    plt.xlabel("Predicted label")
    plt.ylabel("Actual label")
    plt.xticks([0, 1], ["Fail", "Pass"])
    plt.yticks([0, 1], ["Fail", "Pass"])
    for row in range(matrix.shape[0]):
        for col in range(matrix.shape[1]):
            plt.text(col, row, str(matrix[row, col]),
                     ha="center", va="center")
    plt.tight_layout()
    plt.savefig(RESULTS_DIR / "07_confusion_matrix.png", dpi=300)
    plt.close()

# ---------------------------------------------------------------------
# 9. Main program
# ---------------------------------------------------------------------

def main():
    print("=" * 65)
    print("ASSIGNMENT 6: DIMENSIONALITY REDUCTION")
    print("Use Case: Student Performance Prediction")
    print("Student: Rehemet Muhamed | ID: 1618/16")
    print("=" * 65)

    df = load_dataset()
    print(f"\nDataset shape: {df.shape}")
    print("\nFirst five rows:")
    print(df.head())

    X_raw, y = prepare_raw_data(df)
    print("\nTarget distribution (0 = Fail, 1 = Pass):")
    print(pd.Series(y).value_counts().sort_index())

    # Split the raw data BEFORE fitting imputers, encoders, or scalers.
    X_train_raw, X_test_raw, y_train, y_test = train_test_split(
        X_raw, y,
        test_size=0.25,
        random_state=RANDOM_STATE,
        stratify=y
    )

    # Fit preprocessing only on training data, then transform both sets.
    preprocessor = build_preprocessor(X_train_raw)
    X_train = preprocessor.fit_transform(X_train_raw)
    X_test = preprocessor.transform(X_test_raw)

    X_train = np.asarray(X_train, dtype=np.float64)
    X_test = np.asarray(X_test, dtype=np.float64)

    feature_names = np.asarray(preprocessor.get_feature_names_out())

    # Feature selection is fitted using only the training data.
    feature_selection(X_train, y_train, feature_names)

    # Feature extraction demonstrations use the training data.
    feature_extraction(X_train, y_train)

    # Evaluate prediction on the held-out test data.
    train_and_evaluate(X_train, X_test, y_train, y_test)

    print("\n" + "=" * 65)
    print("PROGRAM COMPLETED SUCCESSFULLY")
    print(f"Plots and evaluation report saved in: {RESULTS_DIR}")
    print("=" * 65)

if __name__ == "__main__":
    try:
        main()
    except Exception as error:
        print("\nPROGRAM STOPPED:")
        print(error)
        sys.exit(1)
