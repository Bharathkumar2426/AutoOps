"""evaluation_fundamentals.py - Core ML/DL Evaluation Principles & Demonstrations.

AutoOps AI – Model Evaluation and Optimization

This script provides practical numerical demonstrations covering:
1. Training, Validation, and Test Partitioning (25 Train / 6 Val / 8 Test).
2. Generalization, Underfitting, and Overfitting.
3. The Bias-Variance Tradeoff (with diagnostic visualization).
4. Data Leakage: Quantifying optimistic bias when fitting vectorizers on all data vs. train-only.
5. Stratified vs. Random Splitting: Demonstrating class skew on small datasets.
6. Cross-Validation on Small Corpora: Demonstrating variance across folds.
7. Reproducibility & Random Seed Control.
"""

from pathlib import Path
import numpy as np
import pandas as pd
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from sklearn.model_selection import train_test_split, StratifiedKFold, KFold
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.naive_bayes import MultinomialNB
from sklearn.metrics import accuracy_score

DATASET_PATH = Path("ml/log_dataset.csv")
OUTPUTS_DIR = Path(__file__).resolve().parent / "outputs"
OUTPUTS_DIR.mkdir(parents=True, exist_ok=True)
PLOT_PATH = OUTPUTS_DIR / "bias_variance_demo.png"


def run_fundamentals_demonstration():
    print("=" * 80)
    print("AUTOOPS AI – PART 1: EVALUATION FUNDAMENTALS DEMONSTRATION")
    print("=" * 80)

    # Load dataset
    df = pd.read_csv(DATASET_PATH)
    X = df["message"]
    y = df["label"]
    total_n = len(df)
    print(f"\n[Dataset]: {total_n} total authentic logs (13 INFO, 13 WARNING, 13 ERROR)")

    # -------------------------------------------------------------------------
    # 1. Stratified vs. Unstratified Splitting
    # -------------------------------------------------------------------------
    print("\n" + "-" * 80)
    print("1. STRATIFIED VS. UNSTRATIFIED DATA SPLITTING")
    print("-" * 80)

    # Random (unstratified) split with arbitrary seed
    X_tr_un, X_te_un, y_tr_un, y_te_un = train_test_split(X, y, test_size=8, random_state=123, stratify=None)
    # Stratified split with standard seed=42
    X_tr_st, X_te_st, y_tr_st, y_te_st = train_test_split(X, y, test_size=8, random_state=42, stratify=y)

    print("Unstratified Test Set Counts (random_state=123):")
    for cls, count in y_te_un.value_counts().items():
        print(f"  • {cls:<7}: {count} samples ({count / len(y_te_un) * 100:.1f}%)")

    print("\nStratified Test Set Counts (random_state=42, stratify=y):")
    for cls, count in y_te_st.value_counts().items():
        print(f"  • {cls:<7}: {count} samples ({count / len(y_te_st) * 100:.1f}%)")
    print("Insight: Stratification guarantees representative class balance across small subsets.")

    # -------------------------------------------------------------------------
    # 2. Data Leakage Demonstration
    # -------------------------------------------------------------------------
    print("\n" + "-" * 80)
    print("2. DATA LEAKAGE: DEMONSTRATING OPTIMISTIC BIAS")
    print("-" * 80)

    # Case A: LEAKY PIPELINE (Vectorizer fitted on ALL 39 records prior to split)
    leaky_vec = TfidfVectorizer()
    X_all_leaky = leaky_vec.fit_transform(X)
    X_tr_leak = X_all_leaky[y_tr_st.index]
    X_te_leak = X_all_leaky[y_te_st.index]

    leaky_model = MultinomialNB()
    leaky_model.fit(X_tr_leak, y_tr_st)
    leaky_test_acc = accuracy_score(y_te_st, leaky_model.predict(X_te_leak)) * 100.0

    # Case B: CLEAN PIPELINE (Vectorizer fitted STRICTLY on 31 training records)
    clean_vec = TfidfVectorizer()
    X_tr_clean = clean_vec.fit_transform(X_tr_st)
    X_te_clean = clean_vec.transform(X_te_st)

    clean_model = MultinomialNB()
    clean_model.fit(X_tr_clean, y_tr_st)
    clean_test_acc = accuracy_score(y_te_st, clean_model.predict(X_te_clean)) * 100.0

    print(f"Leaky Pipeline Test Accuracy  : {leaky_test_acc:.2f}% (Fitted on train + test vocabulary)")
    print(f"Clean Pipeline Test Accuracy  : {clean_test_acc:.2f}% (Fitted strictly on train vocabulary)")
    print(f"Vocabulary Difference         : {len(leaky_vec.vocabulary_)} terms (Leaky) vs. {len(clean_vec.vocabulary_)} terms (Clean)")
    print("Insight: Fitting preprocessors on test data leaks test distribution info, yielding inflated estimates.")

    # -------------------------------------------------------------------------
    # 3. Cross-Validation on Small Corpora
    # -------------------------------------------------------------------------
    print("\n" + "-" * 80)
    print("3. STRATIFIED CROSS-VALIDATION ON SMALL SAMPLES (N=31 Development Set)")
    print("-" * 80)

    skf = StratifiedKFold(n_splits=5, shuffle=True, random_state=42)
    cv_scores = []

    dev_texts = X_tr_st.values
    dev_labels = y_tr_st.values

    for fold, (train_idx, val_idx) in enumerate(skf.split(dev_texts, dev_labels), 1):
        fold_X_tr, fold_X_val = dev_texts[train_idx], dev_texts[val_idx]
        fold_y_tr, fold_y_val = dev_labels[train_idx], dev_labels[val_idx]

        fold_vec = TfidfVectorizer()
        tr_vec = fold_vec.fit_transform(fold_X_tr)
        val_vec = fold_vec.transform(fold_X_val)

        nb = MultinomialNB()
        nb.fit(tr_vec, fold_y_tr)
        acc = accuracy_score(fold_y_val, nb.predict(val_vec)) * 100.0
        cv_scores.append(acc)
        print(f"Fold {fold}: Train={len(train_idx)}, Val={len(val_idx)} -> Validation Accuracy: {acc:.2f}%")

    cv_mean = np.mean(cv_scores)
    cv_std = np.std(cv_scores)
    print(f"\n5-Fold CV Mean Accuracy: {cv_mean:.2f}% (Std Dev: +/- {cv_std:.2f}%)")
    print("Insight: On small datasets, fold accuracy varies widely because 1 sample equals ~14-16% accuracy.")

    # -------------------------------------------------------------------------
    # 4. Bias-Variance Tradeoff Visualization
    # -------------------------------------------------------------------------
    print("\n" + "-" * 80)
    print("4. BIAS-VARIANCE TRADEOFF DEMONSTRATION")
    print("-" * 80)

    # Polynomial model fitting on noisy synthetic log telemetry
    np.random.seed(42)
    n_pts = 35
    x_synth = np.sort(np.random.uniform(0, 10, n_pts))
    # True latent relationship + noise
    y_true_latent = 2.5 * np.sin(x_synth * 0.7) + 0.5 * x_synth
    noise = np.random.normal(0, 1.2, n_pts)
    y_synth = y_true_latent + noise

    # Split into train/validation
    tr_idx = np.random.choice(n_pts, size=24, replace=False)
    val_idx = np.setdiff1d(np.arange(n_pts), tr_idx)

    x_tr, y_tr = x_synth[tr_idx], y_synth[tr_idx]
    x_v, y_v = x_synth[val_idx], y_synth[val_idx]

    # Models: Degree 1 (Underfitting), Degree 3 (Optimal), Degree 15 (Overfitting)
    degrees = [1, 3, 14]
    titles = [
        "High Bias / Underfitting (Degree 1)\nToo simple, high train & val loss",
        "Balanced / Good Generalization (Degree 3)\nCaptures underlying non-linear pattern",
        "High Variance / Overfitting (Degree 14)\nMemorizes noise, diverges on val data"
    ]
    colors = ["#d62728", "#2ca02c", "#ff7f0e"]

    fig, axes = plt.subplots(1, 3, figsize=(15, 4.5), sharey=True)
    x_plot = np.linspace(0, 10, 200)

    for ax, deg, title, col in zip(axes, degrees, titles, colors):
        poly_coefs = np.polyfit(x_tr, y_tr, deg)
        poly_fn = np.poly1d(poly_coefs)

        train_mse = np.mean((y_tr - poly_fn(x_tr)) ** 2)
        val_mse = np.mean((y_v - poly_fn(x_v)) ** 2)

        ax.scatter(x_tr, y_tr, color="#1f77b4", label="Train Points", alpha=0.7, s=40)
        ax.scatter(x_v, y_v, color="#e377c2", marker="^", label="Val Points", s=60)
        ax.plot(x_plot, poly_fn(x_plot), color=col, lw=2.2, label=f"Model (deg={deg})")
        ax.set_title(title, fontsize=10)
        ax.set_xlabel("Log Telemetry Feature (x)")
        if ax == axes[0]:
            ax.set_ylabel("Target Anomaly Signal (y)")
        ax.text(0.05, 0.08, f"Train MSE: {train_mse:.2f}\nVal MSE:   {val_mse:.2f}",
                transform=ax.transAxes, fontsize=9, bbox=dict(boxstyle="round", facecolor="white", alpha=0.85))
        ax.grid(True, linestyle=":", alpha=0.6)
        ax.legend(loc="upper left", fontsize=8)

    plt.tight_layout()
    plt.savefig(PLOT_PATH, dpi=160)
    plt.close(fig)
    print(f"✓ Saved Bias-Variance Tradeoff Visualization to: {PLOT_PATH}")

    # -------------------------------------------------------------------------
    # 5. Reproducibility & Seed Control
    # -------------------------------------------------------------------------
    print("\n" + "-" * 80)
    print("5. REPRODUCIBILITY DEMONSTRATION ACROSS MULTIPLE RUNS")
    print("-" * 80)

    # Test seed consistency
    np.random.seed(42)
    draw1 = np.random.randn(4)
    np.random.seed(42)
    draw2 = np.random.randn(4)
    print(f"Run 1 Random Vector (seed=42): {[round(float(v), 5) for v in draw1]}")
    print(f"Run 2 Random Vector (seed=42): {[round(float(v), 5) for v in draw2]}")
    print(f"Vectors Bit-for-Bit Identical: {np.array_equal(draw1, draw2)}")

    print("\n" + "=" * 80)
    print("EVALUATION FUNDAMENTALS DEMONSTRATION COMPLETE.")
    print("=" * 80)


if __name__ == "__main__":
    run_fundamentals_demonstration()
