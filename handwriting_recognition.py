"""
╔══════════════════════════════════════════════════════╗
║       Handwritten Digit Recognizer                   ║
║       Dataset : sklearn Digits (MNIST-equivalent)    ║
║       Model   : Random Forest + SVM ensemble         ║
║       Library : Scikit-learn, NumPy, Matplotlib      ║
╚══════════════════════════════════════════════════════╝

Run:
    python digit_recognizer.py

Requirements:
    pip install scikit-learn numpy matplotlib
"""

import os
import time
import warnings
warnings.filterwarnings("ignore")

import numpy as np
import matplotlib
matplotlib.use("Agg")          # headless – no display needed
import matplotlib.pyplot as plt
import matplotlib.gridspec as gridspec
from matplotlib.patches import FancyBboxPatch

from sklearn.datasets import load_digits
from sklearn.model_selection import train_test_split, cross_val_score
from sklearn.preprocessing import StandardScaler
from sklearn.ensemble import RandomForestClassifier
from sklearn.svm import SVC
from sklearn.neural_network import MLPClassifier
from sklearn.metrics import (
    accuracy_score, classification_report,
    confusion_matrix, ConfusionMatrixDisplay
)
from sklearn.pipeline import Pipeline

# ─── output directory ────────────────────────────────────────
OUT = "digit_results"
os.makedirs(OUT, exist_ok=True)

# ─── colour palette ──────────────────────────────────────────
BG      = "#0d0e12"
SURFACE = "#141519"
BORDER  = "#22232b"
TEXT    = "#e8e9f0"
MUTED   = "#6b6d7a"
ACCENT  = "#7c6ff7"
GREEN   = "#4ade80"
RED     = "#f87171"
YELLOW  = "#facc15"
CYAN    = "#38bdf8"

DIGIT_COLOURS = [
    "#7c6ff7","#38bdf8","#4ade80","#facc15","#f87171",
    "#fb923c","#e879f9","#34d399","#60a5fa","#a78bfa",
]

def cprint(colour, text):
    codes = {
        "green": "\033[92m", "red": "\033[91m",
        "yellow": "\033[93m", "cyan": "\033[96m",
        "purple": "\033[95m", "bold": "\033[1m", "reset": "\033[0m",
    }
    print(f"{codes.get(colour,'')}{text}{codes['reset']}")


# ══════════════════════════════════════════════════════════════
# 1.  LOAD & EXPLORE DATA
# ══════════════════════════════════════════════════════════════

def load_and_explore():
    cprint("cyan", "\n┌─ 1. Loading Dataset ────────────────────────────────┐")
    digits = load_digits()
    X, y   = digits.data, digits.target          # (1797, 64), (1797,)

    print(f"  Dataset   : sklearn Digits (MNIST-equivalent)")
    print(f"  Samples   : {X.shape[0]:,}")
    print(f"  Features  : {X.shape[1]} pixels (8×8 image flattened)")
    print(f"  Classes   : {digits.target_names.tolist()}  (0–9)")
    print(f"  Pixel range : {X.min():.0f} – {X.max():.0f}")

    # class distribution
    unique, counts = np.unique(y, return_counts=True)
    print(f"\n  Class distribution:")
    for d, c in zip(unique, counts):
        bar = "█" * (c // 10)
        print(f"    Digit {d}: {bar} {c}")

    cprint("green", "  ✔ Data loaded successfully")
    cprint("cyan", "└─────────────────────────────────────────────────────┘")
    return digits, X, y


# ══════════════════════════════════════════════════════════════
# 2.  VISUALISE SAMPLE IMAGES
# ══════════════════════════════════════════════════════════════

def plot_samples(digits, y):
    cprint("cyan", "\n┌─ 2. Saving Sample Images ───────────────────────────┐")

    fig = plt.figure(figsize=(14, 6), facecolor=BG)
    fig.suptitle("Handwritten Digit Samples  (8×8 pixels each)",
                 color=TEXT, fontsize=14, fontweight="bold", y=1.01)

    # show 2 examples of each digit (0-9)
    cols = 10
    rows = 2
    gs   = gridspec.GridSpec(rows, cols, figure=fig,
                              hspace=0.4, wspace=0.3)

    for digit in range(10):
        idxs = np.where(y == digit)[0]
        for row in range(rows):
            ax = fig.add_subplot(gs[row, digit])
            img = digits.images[idxs[row]]
            ax.imshow(img, cmap="inferno", interpolation="nearest")
            ax.set_xticks([]); ax.set_yticks([])
            for spine in ax.spines.values():
                spine.set_edgecolor(DIGIT_COLOURS[digit])
                spine.set_linewidth(2)
            if row == 0:
                ax.set_title(str(digit), color=DIGIT_COLOURS[digit],
                             fontsize=13, fontweight="bold")

    path = f"{OUT}/1_sample_images.png"
    plt.savefig(path, dpi=150, bbox_inches="tight",
                facecolor=BG, edgecolor="none")
    plt.close()
    print(f"  Saved → {path}")
    cprint("green", "  ✔ Sample grid saved")
    cprint("cyan", "└─────────────────────────────────────────────────────┘")


# ══════════════════════════════════════════════════════════════
# 3.  TRAIN THREE MODELS
# ══════════════════════════════════════════════════════════════

def train_models(X_train, X_test, y_train, y_test):
    cprint("cyan", "\n┌─ 3. Training Models ────────────────────────────────┐")

    models = {
        "Random Forest": Pipeline([
            ("scaler", StandardScaler()),
            ("clf",    RandomForestClassifier(
                n_estimators=200, max_depth=None,
                random_state=42, n_jobs=-1)),
        ]),
        "SVM (RBF)": Pipeline([
            ("scaler", StandardScaler()),
            ("clf",    SVC(kernel="rbf", C=10, gamma=0.001,
                          probability=True, random_state=42)),
        ]),
        "Neural Network (MLP)": Pipeline([
            ("scaler", StandardScaler()),
            ("clf",    MLPClassifier(
                hidden_layer_sizes=(256, 128),
                activation="relu", max_iter=300,
                random_state=42, early_stopping=True,
                validation_fraction=0.1)),
        ]),
    }

    results = {}
    for name, pipe in models.items():
        print(f"\n  Training {name} …", end=" ", flush=True)
        t0 = time.time()
        pipe.fit(X_train, y_train)
        elapsed = time.time() - t0

        y_pred = pipe.predict(X_test)
        acc    = accuracy_score(y_test, y_pred)
        results[name] = {
            "model":   pipe,
            "acc":     acc,
            "y_pred":  y_pred,
            "time_s":  elapsed,
        }
        colour = "green" if acc >= 0.97 else "yellow" if acc >= 0.94 else "red"
        cprint(colour, f"done  →  Accuracy: {acc*100:.2f}%  ({elapsed:.1f}s)")

    # pick best
    best_name = max(results, key=lambda k: results[k]["acc"])
    cprint("green", f"\n  ★ Best model: {best_name}  "
                    f"({results[best_name]['acc']*100:.2f}%)")
    cprint("cyan", "└─────────────────────────────────────────────────────┘")
    return results, best_name


# ══════════════════════════════════════════════════════════════
# 4.  CONFUSION MATRIX
# ══════════════════════════════════════════════════════════════

def plot_confusion(results, best_name, y_test):
    cprint("cyan", "\n┌─ 4. Confusion Matrix ───────────────────────────────┐")

    best   = results[best_name]
    cm     = confusion_matrix(y_test, best["y_pred"])

    fig, ax = plt.subplots(figsize=(8, 7), facecolor=BG)
    ax.set_facecolor(SURFACE)
    fig.patch.set_facecolor(BG)

    disp = ConfusionMatrixDisplay(cm, display_labels=range(10))
    disp.plot(ax=ax, colorbar=False, cmap="Blues")

    # re-style
    ax.set_title(f"Confusion Matrix — {best_name}\nAccuracy: {best['acc']*100:.2f}%",
                 color=TEXT, fontsize=12, fontweight="bold", pad=12)
    ax.set_xlabel("Predicted Digit", color=TEXT, fontsize=10)
    ax.set_ylabel("True Digit",      color=TEXT, fontsize=10)
    ax.tick_params(colors=TEXT)
    for spine in ax.spines.values():
        spine.set_edgecolor(BORDER)

    # colour text in cells
    for text_obj in disp.text_.ravel():
        val = int(text_obj.get_text())
        text_obj.set_color("white" if val > cm.max() * 0.5 else TEXT)

    path = f"{OUT}/2_confusion_matrix.png"
    plt.tight_layout()
    plt.savefig(path, dpi=150, bbox_inches="tight",
                facecolor=BG, edgecolor="none")
    plt.close()
    print(f"  Saved → {path}")
    cprint("green", "  ✔ Confusion matrix saved")
    cprint("cyan", "└─────────────────────────────────────────────────────┘")


# ══════════════════════════════════════════════════════════════
# 5.  MODEL COMPARISON CHART
# ══════════════════════════════════════════════════════════════

def plot_comparison(results):
    cprint("cyan", "\n┌─ 5. Model Comparison Chart ─────────────────────────┐")

    names  = list(results.keys())
    accs   = [results[n]["acc"] * 100 for n in names]
    times  = [results[n]["time_s"] for n in names]
    colours = [ACCENT, CYAN, GREEN]

    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(12, 5), facecolor=BG)
    for ax in (ax1, ax2):
        ax.set_facecolor(SURFACE)
        for spine in ax.spines.values():
            spine.set_edgecolor(BORDER)
        ax.tick_params(colors=TEXT)
        ax.yaxis.label.set_color(TEXT)
        ax.xaxis.label.set_color(TEXT)
        ax.title.set_color(TEXT)

    # accuracy bars
    bars = ax1.bar(names, accs, color=colours, width=0.5,
                   zorder=3, edgecolor=BG, linewidth=1.5)
    ax1.set_ylim(90, 101)
    ax1.set_ylabel("Accuracy (%)", fontsize=11)
    ax1.set_title("Test Accuracy by Model", fontsize=12, fontweight="bold")
    ax1.set_xticks(range(len(names)))
    ax1.set_xticklabels(names, rotation=12, ha="right", fontsize=9)
    ax1.yaxis.set_tick_params(labelcolor=TEXT)
    ax1.grid(axis="y", color=BORDER, zorder=0)
    for bar_, acc in zip(bars, accs):
        ax1.text(bar_.get_x() + bar_.get_width() / 2,
                 bar_.get_height() + 0.1,
                 f"{acc:.2f}%", ha="center", va="bottom",
                 color=TEXT, fontsize=10, fontweight="bold")

    # training time bars
    bars2 = ax2.bar(names, times, color=colours, width=0.5,
                    zorder=3, edgecolor=BG, linewidth=1.5)
    ax2.set_ylabel("Training Time (seconds)", fontsize=11)
    ax2.set_title("Training Time by Model", fontsize=12, fontweight="bold")
    ax2.set_xticks(range(len(names)))
    ax2.set_xticklabels(names, rotation=12, ha="right", fontsize=9)
    ax2.yaxis.set_tick_params(labelcolor=TEXT)
    ax2.grid(axis="y", color=BORDER, zorder=0)
    for bar_, t in zip(bars2, times):
        ax2.text(bar_.get_x() + bar_.get_width() / 2,
                 bar_.get_height() + 0.05,
                 f"{t:.1f}s", ha="center", va="bottom",
                 color=TEXT, fontsize=10, fontweight="bold")

    fig.suptitle("Model Performance Comparison",
                 color=TEXT, fontsize=14, fontweight="bold", y=1.02)

    path = f"{OUT}/3_model_comparison.png"
    plt.tight_layout()
    plt.savefig(path, dpi=150, bbox_inches="tight",
                facecolor=BG, edgecolor="none")
    plt.close()
    print(f"  Saved → {path}")
    cprint("green", "  ✔ Comparison chart saved")
    cprint("cyan", "└─────────────────────────────────────────────────────┘")


# ══════════════════════════════════════════════════════════════
# 6.  SAMPLE PREDICTIONS (20 random test images)
# ══════════════════════════════════════════════════════════════

def plot_predictions(digits, X_test, y_test, results, best_name):
    cprint("cyan", "\n┌─ 6. Sample Prediction Results ──────────────────────┐")

    best  = results[best_name]
    model = best["model"]

    np.random.seed(7)
    idxs  = np.random.choice(len(X_test), 20, replace=False)
    imgs  = X_test[idxs].reshape(-1, 8, 8)
    true  = y_test[idxs]
    pred  = model.predict(X_test[idxs])
    proba = model.predict_proba(X_test[idxs])

    fig = plt.figure(figsize=(16, 9), facecolor=BG)
    fig.suptitle(f"Prediction Results — {best_name}",
                 color=TEXT, fontsize=14, fontweight="bold", y=1.01)

    gs = gridspec.GridSpec(4, 5, figure=fig, hspace=0.7, wspace=0.35)

    for i in range(20):
        ax    = fig.add_subplot(gs[i // 5, i % 5])
        correct = (pred[i] == true[i])
        border_col = GREEN if correct else RED

        ax.imshow(imgs[i], cmap="inferno", interpolation="nearest")
        ax.set_xticks([]); ax.set_yticks([])
        for spine in ax.spines.values():
            spine.set_edgecolor(border_col)
            spine.set_linewidth(2.5)

        conf = proba[i][pred[i]] * 100
        mark = "✓" if correct else "✗"
        col  = GREEN if correct else RED

        ax.set_title(
            f"{mark} Pred: {pred[i]}  True: {true[i]}\n{conf:.1f}% conf",
            fontsize=7.5,
            color=col,
            pad=4,
        )

    path = f"{OUT}/4_predictions.png"
    plt.savefig(path, dpi=150, bbox_inches="tight",
                facecolor=BG, edgecolor="none")
    plt.close()
    print(f"  Saved → {path}")
    cprint("green", "  ✔ Prediction grid saved")
    cprint("cyan", "└─────────────────────────────────────────────────────┘")


# ══════════════════════════════════════════════════════════════
# 7.  PER-DIGIT ACCURACY HEATMAP
# ══════════════════════════════════════════════════════════════

def plot_per_digit_accuracy(results, best_name, y_test):
    cprint("cyan", "\n┌─ 7. Per-Digit Accuracy ─────────────────────────────┐")

    best   = results[best_name]
    report = classification_report(y_test, best["y_pred"],
                                   output_dict=True)

    digits_acc = [report[str(d)]["precision"] * 100 for d in range(10)]

    fig, ax = plt.subplots(figsize=(10, 4), facecolor=BG)
    ax.set_facecolor(SURFACE)
    for spine in ax.spines.values():
        spine.set_edgecolor(BORDER)

    bars = ax.bar(range(10), digits_acc,
                  color=DIGIT_COLOURS, width=0.6,
                  zorder=3, edgecolor=BG, linewidth=1)
    ax.set_xticks(range(10))
    ax.set_xticklabels([f"Digit {d}" for d in range(10)],
                       rotation=30, ha="right", color=TEXT, fontsize=9)
    ax.set_ylim(85, 102)
    ax.set_ylabel("Precision (%)", color=TEXT, fontsize=11)
    ax.set_title(f"Per-Digit Precision — {best_name}",
                 color=TEXT, fontsize=12, fontweight="bold")
    ax.tick_params(colors=TEXT)
    ax.grid(axis="y", color=BORDER, zorder=0)

    for bar_, acc in zip(bars, digits_acc):
        ax.text(bar_.get_x() + bar_.get_width() / 2,
                bar_.get_height() + 0.2,
                f"{acc:.1f}%", ha="center", va="bottom",
                color=TEXT, fontsize=9, fontweight="bold")

    path = f"{OUT}/5_per_digit_accuracy.png"
    plt.tight_layout()
    plt.savefig(path, dpi=150, bbox_inches="tight",
                facecolor=BG, edgecolor="none")
    plt.close()
    print(f"  Saved → {path}")
    cprint("green", "  ✔ Per-digit accuracy chart saved")
    cprint("cyan", "└─────────────────────────────────────────────────────┘")


# ══════════════════════════════════════════════════════════════
# 8.  CLASSIFICATION REPORT (console)
# ══════════════════════════════════════════════════════════════

def print_report(results, best_name, y_test):
    cprint("cyan", "\n┌─ 8. Classification Report ──────────────────────────┐")
    best = results[best_name]
    print(f"\n  Model : {best_name}")
    print(f"  Test Accuracy : {best['acc']*100:.2f}%\n")
    rep = classification_report(y_test, best["y_pred"],
                                target_names=[f"Digit {i}" for i in range(10)])
    for line in rep.splitlines():
        print("  " + line)
    cprint("cyan", "└─────────────────────────────────────────────────────┘")


# ══════════════════════════════════════════════════════════════
# 9.  INTERACTIVE SINGLE-DIGIT PREDICTOR (CLI)
# ══════════════════════════════════════════════════════════════

def interactive_predict(digits, X_test, y_test, results, best_name):
    cprint("cyan", "\n┌─ 9. Interactive Digit Predictor ────────────────────┐")
    print("  Type an index (0–359) to predict a test image,")
    print("  or press Enter to pick a random one. Type 'quit' to exit.\n")

    best  = results[best_name]
    model = best["model"]

    while True:
        try:
            raw = input("  Index (or Enter/quit) > ").strip()
        except (EOFError, KeyboardInterrupt):
            break

        if raw.lower() in ("quit", "q", "exit"):
            break

        if raw == "":
            idx = np.random.randint(0, len(X_test))
        elif raw.isdigit() and 0 <= int(raw) < len(X_test):
            idx = int(raw)
        else:
            cprint("red", f"  [!] Enter a number 0–{len(X_test)-1}")
            continue

        sample = X_test[[idx]]
        true   = y_test[idx]
        pred   = model.predict(sample)[0]
        proba  = model.predict_proba(sample)[0]
        conf   = proba[pred] * 100

        # ASCII art of the 8×8 digit
        img = sample.reshape(8, 8)
        print()
        print(f"  ┌──────── Image #{idx} ────────┐")
        chars = " ░▒▓█"
        for row in img:
            line = "  │ "
            for px in row:
                c_idx = int(px / 17)        # 0-16 → 0-4
                line += chars[c_idx] * 2
            line += " │"
            print(line)
        print(f"  └──────────────────────────┘")

        correct = pred == true
        col     = "green" if correct else "red"
        mark    = "✓ CORRECT" if correct else "✗ WRONG"

        print(f"\n  True label  : {true}")
        cprint(col, f"  Prediction  : {pred}  ({mark})")
        print(f"  Confidence  : {conf:.1f}%")
        print(f"\n  Top-3 probabilities:")
        top3 = np.argsort(proba)[::-1][:3]
        for rank, d in enumerate(top3, 1):
            bar = "█" * int(proba[d] * 30)
            print(f"    {rank}. Digit {d}: {bar} {proba[d]*100:.1f}%")
        print()

    cprint("cyan", "└─────────────────────────────────────────────────────┘")


# ══════════════════════════════════════════════════════════════
# MAIN
# ══════════════════════════════════════════════════════════════

def main():
    cprint("bold", """
╔══════════════════════════════════════════════════════╗
║       Handwritten Digit Recognizer                   ║
║       Dataset : sklearn Digits (MNIST-equivalent)    ║
║       Models  : Random Forest │ SVM │ MLP            ║
╚══════════════════════════════════════════════════════╝""")

    # 1. Load
    digits, X, y = load_and_explore()

    # 2. Sample images
    plot_samples(digits, y)

    # 3. Split
    X_train, X_test, y_train, y_test = train_test_split(
        X, y, test_size=0.2, random_state=42, stratify=y
    )
    print(f"\n  Train samples : {len(X_train)}  |  Test samples : {len(X_test)}")

    # 4. Train
    results, best_name = train_models(X_train, X_test, y_train, y_test)

    # 5. Plots
    plot_confusion(results, best_name, y_test)
    plot_comparison(results)
    plot_predictions(digits, X_test, y_test, results, best_name)
    plot_per_digit_accuracy(results, best_name, y_test)

    # 6. Report
    print_report(results, best_name, y_test)

    # 7. Summary
    cprint("bold", f"""
╔══════════════════════════════════════════════════════╗
║  ✔  Training complete!                               ║
║                                                      ║
║  Output files in  ./digit_results/                   ║
║    1_sample_images.png   – dataset samples           ║
║    2_confusion_matrix.png                            ║
║    3_model_comparison.png                            ║
║    4_predictions.png     – 20 test predictions       ║
║    5_per_digit_accuracy.png                          ║
╚══════════════════════════════════════════════════════╝""")

    # 8. Interactive predictor
    interactive_predict(digits, X_test, y_test, results, best_name)


if __name__ == "__main__":
    main()