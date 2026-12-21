"""
DIMENSIONALITY REDUCTION USING UCI STUDENT PERFORMANCE DATASET
Name: Rehemet Muhamed
ID: 1618/16

Run:
    python dimensionality_reduction.py

The script automatically:
1. Installs missing Python packages (where installation is supported).
2. Downloads the official UCI Student Performance ZIP if the CSV is missing.
3. Extracts student-mat.csv.
4. Runs feature selection, classification, PCA, LDA, t-SNE, UMAP, Autoencoder, and ICA.
5. Saves plots in the results/ folder.

Dataset:
https://archive.ics.uci.edu/dataset/320/student+performance

Note:
- Uses the real UCI Mathematics dataset (student-mat.csv), not artificial demo data.
- G3 is the final-grade target: Fail < 10, Pass >= 10.
- G3 is removed from input features. G1 and G2 remain as predictors.
"""

from pathlib import Path
import sys
import subprocess
import importlib.util
import urllib.request
import zipfile
import warnings

# -------------------- AUTOMATIC PACKAGE SETUP --------------------

PACKAGE_IMPORTS = {
    "numpy": "numpy",
    "pandas": "pandas",
    "matplotlib": "matplotlib",
    "sklearn": "scikit-learn",
    "umap": "umap-learn",
    "tensorflow": "tensorflow",
}

def install_missing_packages():
    """Install missing packages automatically using the current Python interpreter."""
    missing = []
    for module_name, package_name in PACKAGE_IMPORTS.items():
        if importlib.util.find_spec(module_name) is None:
            missing.append(package_name)

    if not missing:
        print("All required packages are already installed.")
        return

    print("\nInstalling missing packages:", ", ".join(missing))
    print("This may take several minutes, especially for TensorFlow.")
    try:
        subprocess.check_call(
            [sys.executable, "-m", "pip", "install", "--upgrade"] + missing
        )
    except subprocess.CalledProcessError:
        print("\nAutomatic package installation was not completed.")
        print("Try this command manually:")
        print(
            f'"{sys.executable}" -m pip install numpy pandas matplotlib '
            "scikit-learn umap-learn tensorflow"
        )
        raise SystemExit(1)


install_missing_packages()

# Imports are done after package installation.
import numpy as np
import pandas as pd
import matplotlib
matplotlib.use("Agg")  # Save plots without requiring an interactive display.
import matplotlib.pyplot as plt

from sklearn.compose import ColumnTransformer
from sklearn.preprocessing import OneHotEncoder, StandardScaler
from sklearn.impute import SimpleImputer
from sklearn.pipeline import Pipeline
from sklearn.model_selection import train_test_split
from sklearn.feature_selection import SelectKBest, f_classif, RFE
from sklearn.ensemble import RandomForestClassifier
from sklearn.linear_model import LogisticRegression
from sklearn.decomposition import PCA, FastICA
from sklearn.discriminant_analysis import LinearDiscriminantAnalysis
from sklearn.manifold import TSNE
from sklearn.metrics import accuracy_score, classification_report
from sklearn.exceptions import ConvergenceWarning

warnings.filterwarnings("ignore", category=ConvergenceWarning)

RANDOM_STATE = 42
BASE_DIR = Path(__file__).resolve().parent
DATA_DIR = BASE_DIR / "data"
OUTPUT_DIR = BASE_DIR / "results"
DATASET_URL = "https://archive.ics.uci.edu/static/public/320/student+performance.zip"
ZIP_PATH = DATA_DIR / "student+performance.zip"
CSV_PATH = DATA_DIR / "student-mat.csv"


# -------------------- DOWNLOAD REAL UCI DATASET --------------------

def get_uci_dataset():
    """Find the Mathematics CSV or download and extract it from UCI."""
    DATA_DIR.mkdir(exist_ok=True)

    # Prefer the CSV beside the script or in the data folder.
    possible_files = [
        BASE_DIR / "student-mat.csv",
        DATA_DIR / "student-mat.csv",
    ]
    for path in possible_files:
        if path.is_file():
            print(f"Using existing UCI dataset: {path}")
            return path

    print("\nDownloading the official UCI Student Performance dataset...")
    try:
        request = urllib.request.Request(
            DATASET_URL,
            headers={"User-Agent": "Mozilla/5.0"}
        )
        with urllib.request.urlopen(request, timeout=60) as response:
            ZIP_PATH.write_bytes(response.read())

        with zipfile.ZipFile(ZIP_PATH, "r") as archive:
            member = next(
                (name for name in archive.namelist()
                 if name.lower().endswith("student-mat.csv")),
                None
            )
            if member is None:
                raise FileNotFoundError(
                    "student-mat.csv was not found inside the downloaded UCI ZIP."
                )
            extracted = archive.read(member)
            CSV_PATH.write_bytes(extracted)

        print(f"Dataset downloaded and extracted to: {CSV_PATH}")
        return CSV_PATH

    except Exception as error:
        raise RuntimeError(
            "Could not download the UCI dataset automatically.\n"
            "Check your internet connection, then download the ZIP from:\n"
            "https://archive.ics.uci.edu/dataset/320/student+performance\n"
            "Extract student-mat.csv into this folder:\n"
            f"{DATA_DIR}\n"
            f"Download error: {error}"
        )


# -------------------- DATA PREPARATION --------------------

def load_and_prepare_data(csv_path):
    data = pd.read_csv(csv_path, sep=";")

    if "G3" not in data.columns:
        raise ValueError(
            "The CSV does not contain G3. Please use the official "
            "UCI student-mat.csv or student-por.csv file."
        )

    data["G3"] = pd.to_numeric(data["G3"], errors="coerce")
    data = data.dropna(subset=["G3"]).copy()

    # Binary classification target: 0 = Fail, 1 = Pass.
    y = (data["G3"] >= 10).astype(int)
    X = data.drop(columns=["G3"])

    if y.nunique() != 2 or y.value_counts().min() < 2:
        raise ValueError("The dataset must contain enough Pass and Fail records.")

    numeric_columns = X.select_dtypes(include=["number"]).columns.tolist()
    categorical_columns = X.select_dtypes(exclude=["number"]).columns.tolist()

    transformers = []
    if numeric_columns:
        numeric_pipeline = Pipeline([
            ("imputer", SimpleImputer(strategy="median")),
            ("scaler", StandardScaler()),
        ])
        transformers.append(("numeric", numeric_pipeline, numeric_columns))

    if categorical_columns:
        categorical_pipeline = Pipeline([
            ("imputer", SimpleImputer(strategy="most_frequent")),
            ("onehot", OneHotEncoder(handle_unknown="ignore")),
        ])
        transformers.append(("categorical", categorical_pipeline, categorical_columns))

    preprocessor = ColumnTransformer(transformers=transformers)

    X_train_raw, X_test_raw, y_train, y_test = train_test_split(
        X, y,
        test_size=0.25,
        random_state=RANDOM_STATE,
        stratify=y
    )

    X_train = preprocessor.fit_transform(X_train_raw)
    X_test = preprocessor.transform(X_test_raw)

    if hasattr(X_train, "toarray"):
        X_train = X_train.toarray()
        X_test = X_test.toarray()

    feature_names = preprocessor.get_feature_names_out()

    return (
        np.asarray(X_train, dtype=float),
        np.asarray(X_test, dtype=float),
        y_train.to_numpy(),
        y_test.to_numpy(),
        feature_names,
        data,
    )


# -------------------- PLOTTING --------------------

def save_embedding_plot(embedding, labels, title, filename, xlabel, ylabel):
    plt.figure(figsize=(8, 6))
    labels = np.asarray(labels)

    for class_value, class_name in [(0, "Fail"), (1, "Pass")]:
        mask = labels == class_value
        if np.any(mask):
            plt.scatter(
                embedding[mask, 0],
                embedding[mask, 1],
                label=class_name,
                alpha=0.7,
                s=28
            )

    plt.title(title)
    plt.xlabel(xlabel)
    plt.ylabel(ylabel)
    plt.legend()
    plt.grid(alpha=0.25)
    plt.tight_layout()

    output_path = OUTPUT_DIR / filename
    plt.savefig(output_path, dpi=300)
    plt.close()
    print(f"Saved: {output_path}")


# -------------------- FEATURE SELECTION --------------------

def run_feature_selection(X_train, y_train, feature_names):
    print("\n" + "=" * 65)
    print("FEATURE SELECTION")
    print("=" * 65)

    k = min(10, X_train.shape[1])

    # Filter: SelectKBest with ANOVA F-test.
    selector = SelectKBest(score_func=f_classif, k=k)
    selector.fit(X_train, y_train)
    print("\n1. FILTER METHOD - SelectKBest (ANOVA F-test)")
    for index in selector.get_support(indices=True):
        print("  ", feature_names[index])

    # Wrapper: Recursive Feature Elimination.
    estimator = LogisticRegression(max_iter=2000, random_state=RANDOM_STATE)
    rfe = RFE(estimator=estimator, n_features_to_select=k)
    rfe.fit(X_train, y_train)
    print("\n2. WRAPPER METHOD - Recursive Feature Elimination (RFE)")
    for index in np.where(rfe.support_)[0]:
        print("  ", feature_names[index])

    # Embedded: Random Forest feature importance.
    forest = RandomForestClassifier(
        n_estimators=250,
        random_state=RANDOM_STATE,
        class_weight="balanced"
    )
    forest.fit(X_train, y_train)
    importance = forest.feature_importances_
    top_indices = np.argsort(importance)[::-1][:k]

    print("\n3. EMBEDDED METHOD - Random Forest Feature Importance")
    for index in top_indices:
        print(f"  {feature_names[index]}: {importance[index]:.4f}")

    chart_indices = np.argsort(importance)[::-1][:min(15, len(importance))]
    plt.figure(figsize=(10, 6))
    plt.barh(
        feature_names[chart_indices][::-1],
        importance[chart_indices][::-1]
    )
    plt.title("Random Forest Feature Importance")
    plt.xlabel("Importance")
    plt.tight_layout()
    path = OUTPUT_DIR / "feature_selection_random_forest.png"
    plt.savefig(path, dpi=300)
    plt.close()
    print(f"Saved: {path}")


# -------------------- CLASSIFICATION --------------------

def evaluate_classifier(X_train, X_test, y_train, y_test):
    print("\n" + "=" * 65)
    print("STUDENT PERFORMANCE PREDICTION")
    print("=" * 65)

    model = RandomForestClassifier(
        n_estimators=250,
        random_state=RANDOM_STATE,
        class_weight="balanced"
    )
    model.fit(X_train, y_train)
    predictions = model.predict(X_test)

    print("Target: Fail = G3 below 10; Pass = G3 at least 10")
    print("Accuracy:", round(accuracy_score(y_test, predictions), 4))
    print("\nClassification report:")
    print(classification_report(
        y_test,
        predictions,
        labels=[0, 1],
        target_names=["Fail", "Pass"],
        zero_division=0
    ))


# -------------------- FEATURE EXTRACTION METHODS --------------------

def run_pca(X, labels):
    print("\nA. PCA - PRINCIPAL COMPONENT ANALYSIS")
    reduced = PCA(n_components=2, random_state=RANDOM_STATE).fit_transform(X)
    print("Explained variance ratio:", np.round(
        PCA(n_components=2, random_state=RANDOM_STATE).fit(X).explained_variance_ratio_, 4
    ))
    save_embedding_plot(
        reduced, labels, "PCA - Student Performance", "pca.png",
        "Principal Component 1", "Principal Component 2"
    )


def run_lda(X, labels):
    print("\nB. LDA - LINEAR DISCRIMINANT ANALYSIS")
    components = min(len(np.unique(labels)) - 1, X.shape[1])
    model = LinearDiscriminantAnalysis(n_components=components)
    reduced = model.fit_transform(X, labels)

    # Binary classification gives one LDA component; add a zero axis for plotting.
    if reduced.shape[1] == 1:
        reduced = np.column_stack((reduced[:, 0], np.zeros(len(reduced))))

    print(f"LDA component count: {components}")
    print("For two classes, LDA can produce at most one discriminant component.")
    save_embedding_plot(
        reduced, labels, "LDA - Student Performance", "lda.png",
        "Linear Discriminant 1", "Second axis (zero for binary LDA)"
    )


def run_tsne(X, labels):
    print("\nC. t-SNE - LOCAL SIMILARITY VISUALIZATION")
    perplexity = min(30, max(2, (len(X) - 1) // 3))
    model = TSNE(
        n_components=2,
        perplexity=perplexity,
        init="pca",
        learning_rate="auto",
        random_state=RANDOM_STATE
    )
    reduced = model.fit_transform(X)
    print(f"t-SNE completed with perplexity={perplexity}.")
    save_embedding_plot(
        reduced, labels, "t-SNE - Student Performance", "tsne.png",
        "t-SNE Dimension 1", "t-SNE Dimension 2"
    )


def run_umap(X, labels):
    print("\nD. UMAP - LOCAL AND SOME GLOBAL STRUCTURE")
    import umap

    model = umap.UMAP(
        n_components=2,
        n_neighbors=min(15, max(2, len(X) - 1)),
        min_dist=0.1,
        random_state=RANDOM_STATE
    )
    reduced = model.fit_transform(X)
    save_embedding_plot(
        reduced, labels, "UMAP - Student Performance", "umap.png",
        "UMAP Dimension 1", "UMAP Dimension 2"
    )


def run_autoencoder(X, labels):
    print("\nE. AUTOENCODER - NEURAL NETWORK COMPRESSION")
    import tensorflow as tf

    tf.keras.utils.set_random_seed(RANDOM_STATE)
    input_size = X.shape[1]

    inputs = tf.keras.Input(shape=(input_size,))
    hidden = tf.keras.layers.Dense(16, activation="relu")(inputs)
    hidden = tf.keras.layers.Dense(8, activation="relu")(hidden)
    compressed = tf.keras.layers.Dense(
        2, activation="linear", name="compressed_representation"
    )(hidden)
    hidden = tf.keras.layers.Dense(8, activation="relu")(compressed)
    hidden = tf.keras.layers.Dense(16, activation="relu")(hidden)
    outputs = tf.keras.layers.Dense(input_size, activation="linear")(hidden)

    autoencoder = tf.keras.Model(inputs, outputs)
    encoder = tf.keras.Model(inputs, compressed)
    autoencoder.compile(optimizer="adam", loss="mse")

    history = autoencoder.fit(
        X, X,
        epochs=60,
        batch_size=32,
        shuffle=True,
        validation_split=0.15,
        verbose=0
    )

    reduced = encoder.predict(X, verbose=0)
    print("Autoencoder learned a two-feature compressed representation.")
    print("Final reconstruction loss:", round(float(history.history["loss"][-1]), 5))
    save_embedding_plot(
        reduced, labels, "Autoencoder - Student Performance", "autoencoder.png",
        "Encoded Feature 1", "Encoded Feature 2"
    )


def run_ica(X, labels):
    print("\nF. ICA - INDEPENDENT COMPONENT ANALYSIS")
    model = FastICA(
        n_components=2,
        random_state=RANDOM_STATE,
        max_iter=2000,
        tol=0.001
    )
    reduced = model.fit_transform(X)
    print("ICA estimated two independent components.")
    save_embedding_plot(
        reduced, labels, "ICA - Student Performance", "ica.png",
        "Independent Component 1", "Independent Component 2"
    )


# -------------------- MAIN PROGRAM --------------------

def main():
    print("=" * 70)
    print("DIMENSIONALITY REDUCTION - UCI STUDENT PERFORMANCE")
    print("Name: Rehemet Muhamed")
    print("ID: 1618/16")
    print("=" * 70)

    csv_path = get_uci_dataset()
    print("\nLoading real UCI dataset...")
    X_train, X_test, y_train, y_test, feature_names, data = load_and_prepare_data(csv_path)

    OUTPUT_DIR.mkdir(exist_ok=True)

    print("\nDataset file:", csv_path)
    print("Dataset shape:", data.shape)
    print("\nFirst five records:")
    print(data.head().to_string(index=False))
    print("\nFinal grade (G3) summary:")
    print(data["G3"].describe())
    print("\nTraining shape:", X_train.shape)
    print("Testing shape:", X_test.shape)
    print("Training target distribution:")
    print(pd.Series(y_train).map({0: "Fail", 1: "Pass"}).value_counts())

    run_feature_selection(X_train, y_train, feature_names)
    evaluate_classifier(X_train, X_test, y_train, y_test)

    # Run all six feature-extraction techniques.
    run_pca(X_train, y_train)
    run_lda(X_train, y_train)
    run_tsne(X_train, y_train)
    run_umap(X_train, y_train)
    run_autoencoder(X_train, y_train)
    run_ica(X_train, y_train)

    print("\n" + "=" * 70)
    print("PROGRAM FINISHED SUCCESSFULLY")
    print("All generated plots are saved in:", OUTPUT_DIR.resolve())
    print("=" * 70)


if __name__ == "__main__":
    try:
        main()
    except Exception as error:
        print("\nPROGRAM STOPPED:")
        print(error)
        print(
            "\nIf the problem is package installation, run:\n"
            "python -m pip install numpy pandas matplotlib scikit-learn "
            "umap-learn tensorflow"
        )
        raise





