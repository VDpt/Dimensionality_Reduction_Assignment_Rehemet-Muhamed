"""
DIMENSIONALITY REDUCTION USING STUDENT PERFORMANCE PREDICTION
============================================================
 Name: Rehemet Muhamed
 ID:   1618/16

This program demonstrates:
1. Feature selection (Filter, Wrapper/RFE, and Embedded/Random Forest)
2. PCA  - preserves maximum variance
3. LDA  - maximizes class separation
4. t-SNE - preserves local similarities for visualization
5. UMAP - preserves local and some global structure (optional package)
6. Autoencoder - learns compressed representations using a neural network
7. ICA  - separates statistically independent components

DATASET
-------
Recommended dataset: UCI Student Performance dataset.

Download either student-mat.csv or student-por.csv and place it in the
same folder as this Python file. The dataset uses semicolon-separated values.

The program first looks for:
    student-mat.csv
    student-por.csv

If neither file is found, it creates a clearly labelled demonstration
dataset so that the program can still run. For assignment submission,
use the real UCI CSV file and mention which file you used.

INSTALLATION
------------
Required:
    pip install pandas numpy matplotlib scikit-learn

Optional:
    pip install umap-learn
    pip install tensorflow

RUN
---
    python dimensionality_reduction.py

NOTE
----
The target is G3 (final grade). For the classification demonstrations,
students with G3 >= 10 are labelled Pass; otherwise they are labelled Fail.
The target column G3 is not included among the input features.
"""

from pathlib import Path
import warnings

import numpy as np
import pandas as pd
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
OUTPUT_DIR = Path("results")
OUTPUT_DIR.mkdir(exist_ok=True)


def load_student_data():
    """Load a local UCI Student Performance CSV, or create demo data."""
    candidates = [Path("student-mat.csv"), Path("student-por.csv")]

    for csv_path in candidates:
        if csv_path.exists():
            print(f"\nDataset loaded from: {csv_path.resolve()}")
            data = pd.read_csv(csv_path, sep=";")
            if "G3" not in data.columns:
                raise ValueError(f"{csv_path.name} does not contain the required G3 column.")
            return data, True

    print("\nWARNING: student-mat.csv / student-por.csv was not found.")
    print("A synthetic demonstration dataset will be used for this run.")
    print("For your final assignment, put the real UCI CSV beside this Python file.\n")
    return create_demo_data(), False


def create_demo_data(n=500):
    """Create illustrative student records when the real CSV is unavailable."""
    rng = np.random.default_rng(RANDOM_STATE)

    studytime = rng.integers(1, 5, n)
    absences = np.clip(rng.poisson(4, n), 0, 25)
    failures = rng.integers(0, 3, n)
    goout = rng.integers(1, 6, n)
    freetime = rng.integers(1, 6, n)
    health = rng.integers(1, 6, n)
    age = rng.integers(15, 23, n)
    internet = rng.choice(["yes", "no"], n, p=[0.85, 0.15])
    schoolsup = rng.choice(["yes", "no"], n, p=[0.25, 0.75])
    higher = rng.choice(["yes", "no"], n, p=[0.9, 0.1])
    activities = rng.choice(["yes", "no"], n)

    noise = rng.normal(0, 2.0, n)
    g3 = (
        7.0 + studytime * 1.25 - absences * 0.16 - failures * 1.7
        - goout * 0.25 + (internet == "yes") * 0.4
        + (higher == "yes") * 0.6 + noise
    )
    g3 = np.clip(np.rint(g3), 0, 20).astype(int)

    return pd.DataFrame({
        "studytime": studytime,
        "absences": absences,
        "failures": failures,
        "goout": goout,
        "freetime": freetime,
        "health": health,
        "age": age,
        "internet": internet,
        "schoolsup": schoolsup,
        "higher": higher,
        "activities": activities,
        "G3": g3
    })


def prepare_data(data):
    """Separate predictors and target; build a preprocessing pipeline."""
    data = data.copy()
    data = data.dropna(subset=["G3"])
    data["G3"] = pd.to_numeric(data["G3"], errors="coerce")
    data = data.dropna(subset=["G3"])

    # Pass = final grade 10 or above; Fail = below 10.
    y = (data["G3"] >= 10).astype(int)
    X = data.drop(columns=["G3"])

    numeric_columns = X.select_dtypes(include=["number"]).columns.tolist()
    categorical_columns = X.select_dtypes(exclude=["number"]).columns.tolist()

    numeric_pipeline = Pipeline([
        ("imputer", SimpleImputer(strategy="median")),
        ("scaler", StandardScaler())
    ])

    categorical_pipeline = Pipeline([
        ("imputer", SimpleImputer(strategy="most_frequent")),
        ("onehot", OneHotEncoder(handle_unknown="ignore"))
    ])

    preprocessor = ColumnTransformer([
        ("numeric", numeric_pipeline, numeric_columns),
        ("categorical", categorical_pipeline, categorical_columns)
    ])

    X_train_raw, X_test_raw, y_train, y_test = train_test_split(
        X, y, test_size=0.25, random_state=RANDOM_STATE, stratify=y
    )

    X_train = preprocessor.fit_transform(X_train_raw)
    X_test = preprocessor.transform(X_test_raw)

    # Convert sparse matrices to dense arrays for PCA/t-SNE/ICA/autoencoder.
    if hasattr(X_train, "toarray"):
        X_train = X_train.toarray()
        X_test = X_test.toarray()

    feature_names = preprocessor.get_feature_names_out()
    return (
        X_train.astype(float), X_test.astype(float),
        y_train.to_numpy(), y_test.to_numpy(),
        feature_names, preprocessor
    )


def plot_scatter(embedding, labels, title, filename, xlabel="Component 1",
                 ylabel="Component 2"):
    """Save a 2D scatter plot, with Pass/Fail labels."""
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
    plt.show()
    plt.close()
    print(f"Plot saved: {output_path}")


def run_feature_selection(X_train, X_test, y_train, y_test, feature_names):
    """Demonstrate Filter, Wrapper (RFE), and Embedded feature selection."""
    print("\n" + "=" * 65)
    print("FEATURE SELECTION")
    print("=" * 65)

    k = min(10, X_train.shape[1])
    filter_selector = SelectKBest(score_func=f_classif, k=k)
    filter_selector.fit(X_train, y_train)
    filter_indices = filter_selector.get_support(indices=True)

    print("\n1. FILTER METHOD - SelectKBest with ANOVA F-test")
    print("Selected features:")
    for idx in filter_indices:
        print(f"  - {feature_names[idx]}")

    # RFE uses a Logistic Regression estimator.
    wrapper_model = LogisticRegression(max_iter=2000, random_state=RANDOM_STATE)
    rfe = RFE(estimator=wrapper_model, n_features_to_select=k)
    rfe.fit(X_train, y_train)
    rfe_indices = np.where(rfe.support_)[0]

    print("\n2. WRAPPER METHOD - Recursive Feature Elimination (RFE)")
    print("Selected features:")
    for idx in rfe_indices:
        print(f"  - {feature_names[idx]}")

    # Embedded method: Random Forest feature importance.
    forest = RandomForestClassifier(
        n_estimators=250, random_state=RANDOM_STATE, class_weight="balanced"
    )
    forest.fit(X_train, y_train)
    importance = forest.feature_importances_
    embedded_indices = np.argsort(importance)[::-1][:k]

    print("\n3. EMBEDDED METHOD - Random Forest feature importance")
    print("Top features:")
    for idx in embedded_indices:
        print(f"  - {feature_names[idx]} (importance={importance[idx]:.4f})")

    # Save feature importance chart.
    order = np.argsort(importance)[::-1][:min(15, len(importance))]
    plt.figure(figsize=(10, 6))
    plt.barh(feature_names[order][::-1], importance[order][::-1])
    plt.title("Random Forest Feature Importance")
    plt.xlabel("Importance")
    plt.tight_layout()
    path = OUTPUT_DIR / "feature_selection_random_forest.png"
    plt.savefig(path, dpi=300)
    plt.show()
    plt.close()
    print(f"Feature-selection chart saved: {path}")


def run_pca(X, y):
    print("\n" + "=" * 65)
    print("A. PCA - PRINCIPAL COMPONENT ANALYSIS")
    print("=" * 65)
    model = PCA(n_components=2, random_state=RANDOM_STATE)
    reduced = model.fit_transform(X)
    print("PCA reduces the data to two principal components.")
    print("Explained variance ratio:", np.round(model.explained_variance_ratio_, 4))
    print("Total variance preserved:", round(model.explained_variance_ratio_.sum(), 4))
    plot_scatter(reduced, y, "PCA - Student Performance",
                 "pca.png", "Principal Component 1", "Principal Component 2")


def run_lda(X, y):
    print("\n" + "=" * 65)
    print("B. LDA - LINEAR DISCRIMINANT ANALYSIS")
    print("=" * 65)
    class_count = len(np.unique(y))
    n_components = min(2, class_count - 1, X.shape[1])

    if n_components < 1:
        print("LDA skipped: at least two target classes are required.")
        return

    model = LinearDiscriminantAnalysis(n_components=n_components)
    reduced = model.fit_transform(X, y)

    if reduced.shape[1] == 1:
        reduced = np.column_stack([reduced[:, 0], np.zeros(len(reduced))])

    print(f"LDA created {n_components} discriminant component(s).")
    print("For two classes, LDA can produce at most one component.")
    plot_scatter(reduced, y, "LDA - Student Performance",
                 "lda.png", "Linear Discriminant 1", "Linear Discriminant 2 (zero)")


def run_tsne(X, y):
    print("\n" + "=" * 65)
    print("C. t-SNE - T-DISTRIBUTED STOCHASTIC NEIGHBOR EMBEDDING")
    print("=" * 65)
    # Keep perplexity smaller than the number of observations.
    perplexity = min(30, max(5, (len(X) - 1) // 3))
    perplexity = min(perplexity, len(X) - 1)
    model = TSNE(
        n_components=2,
        perplexity=perplexity,
        init="pca",
        learning_rate="auto",
        random_state=RANDOM_STATE
    )
    reduced = model.fit_transform(X)
    print(f"t-SNE produced a two-dimensional visualization (perplexity={perplexity}).")
    print("t-SNE is mainly used for visualization; its axes do not have direct meanings.")
    plot_scatter(reduced, y, "t-SNE - Student Performance",
                 "tsne.png", "t-SNE Dimension 1", "t-SNE Dimension 2")


def run_umap(X, y):
    print("\n" + "=" * 65)
    print("D. UMAP - UNIFORM MANIFOLD APPROXIMATION AND PROJECTION")
    print("=" * 65)
    try:
        import umap
    except ImportError:
        print("UMAP skipped because umap-learn is not installed.")
        print("Install it with: pip install umap-learn")
        return

    model = umap.UMAP(
        n_components=2,
        n_neighbors=15,
        min_dist=0.1,
        random_state=RANDOM_STATE
    )
    reduced = model.fit_transform(X)
    print("UMAP produced a two-dimensional representation.")
    plot_scatter(reduced, y, "UMAP - Student Performance",
                 "umap.png", "UMAP Dimension 1", "UMAP Dimension 2")


def run_autoencoder(X, y):
    print("\n" + "=" * 65)
    print("E. AUTOENCODER - NEURAL NETWORK COMPRESSION")
    print("=" * 65)
    try:
        import tensorflow as tf
    except ImportError:
        print("Autoencoder skipped because TensorFlow is not installed.")
        print("Install it with: pip install tensorflow")
        return

    tf.keras.utils.set_random_seed(RANDOM_STATE)
    input_size = X.shape[1]
    encoded_size = 2

    inputs = tf.keras.Input(shape=(input_size,))
    encoded = tf.keras.layers.Dense(16, activation="relu")(inputs)
    encoded = tf.keras.layers.Dense(8, activation="relu")(encoded)
    latent = tf.keras.layers.Dense(encoded_size, activation="linear",
                                   name="compressed_representation")(encoded)
    decoded = tf.keras.layers.Dense(8, activation="relu")(latent)
    decoded = tf.keras.layers.Dense(16, activation="relu")(decoded)
    outputs = tf.keras.layers.Dense(input_size, activation="linear")(decoded)

    autoencoder = tf.keras.Model(inputs, outputs)
    encoder = tf.keras.Model(inputs, latent)
    autoencoder.compile(optimizer="adam", loss="mse")

    history = autoencoder.fit(
        X, X,
        epochs=60,
        batch_size=32,
        shuffle=True,
        validation_split=0.15,
        verbose=0
    )

    compressed = encoder.predict(X, verbose=0)
    print("Autoencoder trained to reconstruct input features.")
    print("Compressed representation shape:", compressed.shape)
    print("Final training reconstruction loss:",
          round(float(history.history["loss"][-1]), 5))

    plot_scatter(compressed, y, "Autoencoder - Student Performance",
                 "autoencoder.png", "Encoded Feature 1", "Encoded Feature 2")


def run_ica(X, y):
    print("\n" + "=" * 65)
    print("F. ICA - INDEPENDENT COMPONENT ANALYSIS")
    print("=" * 65)
    model = FastICA(
        n_components=2,
        random_state=RANDOM_STATE,
        max_iter=1000,
        tol=0.001
    )
    reduced = model.fit_transform(X)
    print("ICA transformed the original features into two estimated independent components.")
    print("ICA components are intended to be statistically independent.")
    plot_scatter(reduced, y, "ICA - Student Performance",
                 "ica.png", "Independent Component 1", "Independent Component 2")


def evaluate_example_classifier(X_train, X_test, y_train, y_test):
    """Simple baseline classification to show the student-performance target."""
    print("\n" + "=" * 65)
    print("SIMPLE STUDENT PERFORMANCE CLASSIFICATION")
    print("=" * 65)
    classifier = RandomForestClassifier(
        n_estimators=250, random_state=RANDOM_STATE, class_weight="balanced"
    )
    classifier.fit(X_train, y_train)
    predictions = classifier.predict(X_test)
    print("Target classes: 0 = Fail (G3 < 10), 1 = Pass (G3 >= 10)")
    print("Accuracy:", round(accuracy_score(y_test, predictions), 4))
    print("\nClassification report:")
    print(classification_report(
        y_test, predictions, labels=[0, 1],
        target_names=["Fail", "Pass"], zero_division=0
    ))


def main():
    print("=" * 65)
    print("DIMENSIONALITY REDUCTION - STUDENT PERFORMANCE PREDICTION")
    print("Name: Rehemet Muhamed | ID: 1618/16")
    print("=" * 65)

    data, is_real_dataset = load_student_data()
    print("\nDataset shape:", data.shape)
    print("First five rows:")
    print(data.head())
    print("\nFinal grade (G3) summary:")
    print(data["G3"].describe())

    X_train, X_test, y_train, y_test, feature_names, _ = prepare_data(data)
    print("\nPreprocessed training data shape:", X_train.shape)
    print("Preprocessed testing data shape:", X_test.shape)
    print("Number of input features after preprocessing:", len(feature_names))
    print("Pass/Fail class distribution in training data:")
    print(pd.Series(y_train).map({0: "Fail", 1: "Pass"}).value_counts())

    run_feature_selection(X_train, X_test, y_train, y_test, feature_names)
    evaluate_example_classifier(X_train, X_test, y_train, y_test)

    # Apply feature extraction algorithms to the training data.
    # The training labels are used only by supervised LDA and for plot colors.
    run_pca(X_train, y_train)
    run_lda(X_train, y_train)
    run_tsne(X_train, y_train)
    run_umap(X_train, y_train)
    run_autoencoder(X_train, y_train)
    run_ica(X_train, y_train)

    print("\n" + "=" * 65)
    print("PROGRAM FINISHED")
    print("=" * 65)
    print(f"Results and plots are saved in: {OUTPUT_DIR.resolve()}")
    if not is_real_dataset:
        print("REMINDER: This run used synthetic demonstration data.")
        print("Use student-mat.csv or student-por.csv for your final assignment.")


if __name__ == "__main__":
    main()

