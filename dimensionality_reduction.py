"""
DIMENSIONALITY REDUCTION USING STUDENT PERFORMANCE PREDICTION
============================================================

Name: Rehemet Muhamed
 ID:   1618/16

Assignment demonstrations:
1. Feature Selection:
   - Filter: SelectKBest with ANOVA F-test
   - Wrapper: Recursive Feature Elimination (RFE)
   - Embedded: Random Forest feature importance
2. PCA: preserves as much variance as possible.
3. LDA: finds projections that maximize class separation.
4. t-SNE: preserves local similarities for visualization.
5. UMAP: preserves local structure and some global structure.
6. Autoencoder: learns compressed representations using a neural network.
7. ICA: estimates statistically independent components.

DATASET
-------
Use the UCI Student Performance dataset. Download student-mat.csv or
student-por.csv and put it in the same folder as this Python file.

The CSV file is semicolon-separated. The program uses G3 (final grade)
to create the target classes:
    Pass = G3 >= 10
    Fail = G3 < 10

G3 is removed from the input features to avoid directly using the target
as an input. Other available columns, including G1 and G2, remain inputs.

INSTALL
-------
    pip install -r requirements.txt

RUN WITH REAL DATA
------------------
    python dimensionality_reduction.py
or:
    python dimensionality_reduction.py --data student-por.csv

OPTIONAL DEMONSTRATION DATA
---------------------------
For testing only (not for final assignment results):
    python dimensionality_reduction.py --demo

OUTPUT
------
The program saves plots in the results/ folder.
"""

from pathlib import Path
import argparse
import sys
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


def create_demo_data(n=500):
    """Create artificial data only when the user explicitly requests --demo."""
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
    grade = (
        7.0 + studytime * 1.25 - absences * 0.16 - failures * 1.7
        - goout * 0.25 + (internet == "yes") * 0.4
        + (higher == "yes") * 0.6 + noise
    )
    grade = np.clip(np.rint(grade), 0, 20).astype(int)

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
        "G3": grade
    })


def load_data(csv_path):
    """Load a real UCI CSV file, or create demo data when --demo is selected."""
    if csv_path is None:
        candidates = [Path("student-mat.csv"), Path("student-por.csv")]
        for candidate in candidates:
            if candidate.is_file():
                csv_path = candidate
                break

    if csv_path is None:
        raise FileNotFoundError(
            "Student dataset was not found. Put student-mat.csv or "
            "student-por.csv beside this script, or run with --data FILE."
        )

    csv_path = Path(csv_path)
    if not csv_path.is_file():
        raise FileNotFoundError(f"Dataset file does not exist: {csv_path}")

    data = pd.read_csv(csv_path, sep=";")
    if "G3" not in data.columns:
        raise ValueError(
            "The dataset must contain the 'G3' final-grade column. "
            "Check that you downloaded the UCI Student Performance CSV."
        )

    print(f"Real dataset loaded: {csv_path.resolve()}")
    return data, True


def prepare_data(data):
    """Split data first, then fit preprocessing only on training predictors."""
    data = data.copy()
    data["G3"] = pd.to_numeric(data["G3"], errors="coerce")
    data = data.dropna(subset=["G3"])

    if len(data) < 10:
        raise ValueError("The dataset has too few valid rows for this demonstration.")

    # Binary target: 0 = Fail, 1 = Pass.
    y = (data["G3"] >= 10).astype(int)
    X = data.drop(columns=["G3"])

    if y.nunique() != 2:
        raise ValueError(
            "The target contains only one class after applying the Pass/Fail rule. "
            "The dataset must contain both Pass and Fail records."
        )
    if y.value_counts().min() < 2:
        raise ValueError("Each target class needs at least two records for stratified splitting.")

    numeric_columns = X.select_dtypes(include=["number"]).columns.tolist()
    categorical_columns = X.select_dtypes(exclude=["number"]).columns.tolist()

    transformers = []
    if numeric_columns:
        numeric_pipeline = Pipeline([
            ("imputer", SimpleImputer(strategy="median")),
            ("scaler", StandardScaler())
        ])
        transformers.append(("numeric", numeric_pipeline, numeric_columns))

    if categorical_columns:
        categorical_pipeline = Pipeline([
            ("imputer", SimpleImputer(strategy="most_frequent")),
            ("onehot", OneHotEncoder(handle_unknown="ignore"))
        ])
        transformers.append(("categorical", categorical_pipeline, categorical_columns))

    preprocessor = ColumnTransformer(transformers=transformers)

    X_train_raw, X_test_raw, y_train, y_test = train_test_split(
        X, y, test_size=0.25, random_state=RANDOM_STATE, stratify=y
    )

    X_train = preprocessor.fit_transform(X_train_raw)
    X_test = preprocessor.transform(X_test_raw)

    # Convert sparse matrices to dense arrays for the algorithms used here.
    if hasattr(X_train, "toarray"):
        X_train = X_train.toarray()
        X_test = X_test.toarray()

    feature_names = preprocessor.get_feature_names_out()
    return (
        np.asarray(X_train, dtype=float),
        np.asarray(X_test, dtype=float),
        y_train.to_numpy(),
        y_test.to_numpy(),
        feature_names
    )


def plot_embedding(embedding, labels, title, filename, xlabel, ylabel):
    """Save and display a two-dimensional embedding plot."""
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
    print(f"Saved plot: {output_path}")


def run_feature_selection(X_train, y_train, feature_names):
    """Demonstrate filter, wrapper, and embedded feature selection methods."""
    print("\n" + "=" * 65)
    print("FEATURE SELECTION")
    print("=" * 65)

    k = min(10, X_train.shape[1])

    # 1. Filter method.
    filter_selector = SelectKBest(score_func=f_classif, k=k)
    filter_selector.fit(X_train, y_train)
    filter_indices = filter_selector.get_support(indices=True)

    print("\n1. FILTER METHOD - SelectKBest with ANOVA F-test")
    for index in filter_indices:
        print(f"   {feature_names[index]}")

    # 2. Wrapper method.
    wrapper_estimator = LogisticRegression(
        max_iter=2000, random_state=RANDOM_STATE
    )
    rfe = RFE(estimator=wrapper_estimator, n_features_to_select=k)
    rfe.fit(X_train, y_train)
    rfe_indices = np.where(rfe.support_)[0]

    print("\n2. WRAPPER METHOD - Recursive Feature Elimination (RFE)")
    for index in rfe_indices:
        print(f"   {feature_names[index]}")

    # 3. Embedded method.
    forest = RandomForestClassifier(
        n_estimators=250,
        random_state=RANDOM_STATE,
        class_weight="balanced"
    )
    forest.fit(X_train, y_train)
    importance = forest.feature_importances_
    top_indices = np.argsort(importance)[::-1][:k]

    print("\n3. EMBEDDED METHOD - Random Forest feature importance")
    for index in top_indices:
        print(f"   {feature_names[index]} (importance={importance[index]:.4f})")

    # Save feature importance chart.
    chart_indices = np.argsort(importance)[::-1][:min(15, len(importance))]
    plt.figure(figsize=(10, 6))
    plt.barh(
        feature_names[chart_indices][::-1],
        importance[chart_indices][::-1]
    )
    plt.title("Random Forest Feature Importance")
    plt.xlabel("Importance")
    plt.tight_layout()
    chart_path = OUTPUT_DIR / "feature_selection_random_forest.png"
    plt.savefig(chart_path, dpi=300)
    plt.show()
    plt.close()
    print(f"Saved plot: {chart_path}")


def run_pca(X, labels):
    print("\nA. PCA - PRINCIPAL COMPONENT ANALYSIS")
    if min(X.shape) < 2:
        print("PCA skipped: at least two samples and two features are required.")
        return

    model = PCA(n_components=2, random_state=RANDOM_STATE)
    reduced = model.fit_transform(X)
    variance = model.explained_variance_ratio_
    print("Explained variance ratio:", np.round(variance, 4))
    print("Total variance preserved by two components:", round(variance.sum(), 4))
    plot_embedding(
        reduced, labels, "PCA - Student Performance", "pca.png",
        "Principal Component 1", "Principal Component 2"
    )


def run_lda(X, labels):
    print("\nB. LDA - LINEAR DISCRIMINANT ANALYSIS")
    number_of_classes = len(np.unique(labels))
    components = min(number_of_classes - 1, X.shape[1])

    if components < 1:
        print("LDA skipped: at least two classes are required.")
        return

    model = LinearDiscriminantAnalysis(n_components=components)
    reduced = model.fit_transform(X, labels)

    # Binary LDA produces one component; pad with zeros for a 2D plot.
    if reduced.shape[1] == 1:
        reduced = np.column_stack((reduced[:, 0], np.zeros(len(reduced))))

    print(f"Number of LDA component(s): {components}")
    print("With two classes, LDA can produce at most one component.")
    plot_embedding(
        reduced, labels, "LDA - Student Performance", "lda.png",
        "Linear Discriminant 1", "Second axis (zero for binary LDA)"
    )


def run_tsne(X, labels):
    print("\nC. t-SNE - T-DISTRIBUTED STOCHASTIC NEIGHBOR EMBEDDING")
    if len(X) < 3:
        print("t-SNE skipped: at least three samples are required.")
        return

    perplexity = min(30, max(2, (len(X) - 1) // 3))
    model = TSNE(
        n_components=2,
        perplexity=perplexity,
        init="pca",
        learning_rate="auto",
        random_state=RANDOM_STATE
    )
    reduced = model.fit_transform(X)
    print(f"Created a 2D visualization using perplexity={perplexity}.")
    print("t-SNE is mainly for visualization; its axes have no direct meaning.")
    plot_embedding(
        reduced, labels, "t-SNE - Student Performance", "tsne.png",
        "t-SNE Dimension 1", "t-SNE Dimension 2"
    )


def run_umap(X, labels):
    print("\nD. UMAP - UNIFORM MANIFOLD APPROXIMATION AND PROJECTION")
    try:
        import umap
    except ImportError:
        print("UMAP not run: install it using: pip install umap-learn")
        return

    model = umap.UMAP(
        n_components=2,
        n_neighbors=min(15, max(2, len(X) - 1)),
        min_dist=0.1,
        random_state=RANDOM_STATE
    )
    reduced = model.fit_transform(X)
    print("UMAP created a two-dimensional representation.")
    plot_embedding(
        reduced, labels, "UMAP - Student Performance", "umap.png",
        "UMAP Dimension 1", "UMAP Dimension 2"
    )


def run_autoencoder(X, labels):
    print("\nE. AUTOENCODER - NEURAL NETWORK COMPRESSION")
    try:
        import tensorflow as tf
    except ImportError:
        print("Autoencoder not run: install it using: pip install tensorflow")
        return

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
    print("Final training reconstruction loss:",
          round(float(history.history["loss"][-1]), 5))
    plot_embedding(
        reduced, labels, "Autoencoder - Student Performance", "autoencoder.png",
        "Encoded Feature 1", "Encoded Feature 2"
    )


def run_ica(X, labels):
    print("\nF. ICA - INDEPENDENT COMPONENT ANALYSIS")
    if min(X.shape) < 2:
        print("ICA skipped: at least two samples and two features are required.")
        return

    model = FastICA(
        n_components=2,
        random_state=RANDOM_STATE,
        max_iter=2000,
        tol=0.001
    )
    reduced = model.fit_transform(X)
    print("ICA estimated two statistically independent components.")
    plot_embedding(
        reduced, labels, "ICA - Student Performance", "ica.png",
        "Independent Component 1", "Independent Component 2"
    )


def evaluate_classifier(X_train, X_test, y_train, y_test):
    """Evaluate a simple Random Forest Pass/Fail baseline classifier."""
    print("\n" + "=" * 65)
    print("STUDENT PERFORMANCE CLASSIFICATION (BASELINE)")
    print("=" * 65)

    classifier = RandomForestClassifier(
        n_estimators=250,
        random_state=RANDOM_STATE,
        class_weight="balanced"
    )
    classifier.fit(X_train, y_train)
    predictions = classifier.predict(X_test)

    print("Target: 0 = Fail (G3 < 10), 1 = Pass (G3 >= 10)")
    print("Accuracy:", round(accuracy_score(y_test, predictions), 4))
    print("\nClassification report:")
    print(classification_report(
        y_test,
        predictions,
        labels=[0, 1],
        target_names=["Fail", "Pass"],
        zero_division=0
    ))


def main():
    parser = argparse.ArgumentParser(
        description="Dimensionality reduction using Student Performance data."
    )
    parser.add_argument(
        "--data",
        type=str,
        default=None,
        help="Path to student-mat.csv or student-por.csv."
    )
    parser.add_argument(
        "--demo",
        action="store_true",
        help="Use artificial demonstration data (not for final assignment results)."
    )
    args = parser.parse_args()

    print("=" * 65)
    print("DIMENSIONALITY REDUCTION - STUDENT PERFORMANCE PREDICTION")
    print("Name: Rehemet Muhamed")
    print("ID: 1618/16")
    print("=" * 65)

    try:
        if args.demo:
            data = create_demo_data()
            print("DEMO MODE: artificial data is being used for testing only.")
        else:
            data, _ = load_data(args.data)

        OUTPUT_DIR.mkdir(exist_ok=True)
        print("\nDataset shape:", data.shape)
        print("\nFirst five records:")
        print(data.head())
        print("\nFinal grade (G3) summary:")
        print(data["G3"].describe())

        X_train, X_test, y_train, y_test, feature_names = prepare_data(data)

        print("\nTraining data shape after preprocessing:", X_train.shape)
        print("Testing data shape after preprocessing:", X_test.shape)
        print("Pass/Fail distribution in training data:")
        print(pd.Series(y_train).map({0: "Fail", 1: "Pass"}).value_counts())

        run_feature_selection(X_train, y_train, feature_names)
        evaluate_classifier(X_train, X_test, y_train, y_test)

        # All extraction methods are demonstrated on the training predictors.
        run_pca(X_train, y_train)
        run_lda(X_train, y_train)
        run_tsne(X_train, y_train)
        run_umap(X_train, y_train)
        run_autoencoder(X_train, y_train)
        run_ica(X_train, y_train)

        print("\n" + "=" * 65)
        print("PROGRAM FINISHED")
        print("=" * 65)
        print(f"Plots are saved in: {OUTPUT_DIR.resolve()}")
        if args.demo:
            print("Reminder: rerun with the real UCI CSV before submitting.")

    except (FileNotFoundError, ValueError) as error:
        print(f"\nERROR: {error}")
        sys.exit(1)


if __name__ == "__main__":
    main()

