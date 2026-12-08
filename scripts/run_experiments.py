"""Post-assessment extension of the Keras coursework: baselines, repeated seeds and a CNN.

    python scripts/run_experiments.py              # full run (about 30-60 min on a laptop CPU)
    python scripts/run_experiments.py --quick      # smoke test

The architectures in Part 1 and the MLP in Part 2 are the ones from the submitted
coursework (original/coursework_notebook.ipynb). The baselines, early stopping,
repeated seeds and the CNN are additions made after assessment.
"""
from __future__ import annotations

import argparse
from pathlib import Path

import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parents[1]
OUT = ROOT / "results"


# ---------------------------------------------------------------- Part 1: regression
def make_regression_data(seed: int, n: int = 5000, noise_sd: float = 0.1):
    rng = np.random.default_rng(seed)
    X = rng.uniform(-2, 2, size=(n, 3)).astype("float32")
    y = (np.sin(X[:, 0]) + 0.5 * X[:, 1] ** 2 + 0.3 * X[:, 2] + rng.normal(0, noise_sd, n)).astype("float32")
    idx = rng.permutation(n)
    tr, va, te = idx[:4000], idx[4000:4500], idx[4500:]
    return (X[tr], y[tr]), (X[va], y[va]), (X[te], y[te])


def regression_mlp(seed):
    from tensorflow import keras
    keras.utils.set_random_seed(seed)
    m = keras.Sequential([keras.Input((3,)), keras.layers.Dense(64, activation="relu"),
                          keras.layers.Dense(32, activation="relu"), keras.layers.Dense(1)])
    m.compile(optimizer=keras.optimizers.Adam(1e-3), loss="mse")
    return m


def part1(seeds, epochs):
    from sklearn.linear_model import LinearRegression
    from tensorflow import keras
    rows, curves = [], {}
    for s in seeds:
        (Xtr, ytr), (Xva, yva), (Xte, yte) = make_regression_data(s)
        rmse = lambda p: float(np.sqrt(np.mean((yte - p) ** 2)))
        r2 = lambda p: float(1 - np.sum((yte - p) ** 2) / np.sum((yte - yte.mean()) ** 2))
        rows.append({"seed": s, "model": "mean_baseline", "rmse": rmse(np.full_like(yte, ytr.mean())),
                     "r2": r2(np.full_like(yte, ytr.mean()))})
        lin = LinearRegression().fit(Xtr, ytr)
        rows.append({"seed": s, "model": "linear_regression", "rmse": rmse(lin.predict(Xte)), "r2": r2(lin.predict(Xte))})
        m = regression_mlp(s)
        h = m.fit(Xtr, ytr, validation_data=(Xva, yva), epochs=epochs, batch_size=32, verbose=0,
                  callbacks=[keras.callbacks.EarlyStopping(patience=15, restore_best_weights=True)])
        p = m.predict(Xte, verbose=0).ravel()
        rows.append({"seed": s, "model": "mlp_64_32", "rmse": rmse(p), "r2": r2(p), "epochs": len(h.history["loss"])})
        curves[s] = h.history
    return pd.DataFrame(rows), curves


# ---------------------------------------------------------------- Part 2: Fashion-MNIST
CLASSES = ["T-shirt/top", "Trouser", "Pullover", "Dress", "Coat", "Sandal", "Shirt", "Sneaker", "Bag", "Ankle boot"]


def load_fmnist(val_seed=2025, n_val=10000):
    from tensorflow import keras
    (xtr, ytr), (xte, yte) = keras.datasets.fashion_mnist.load_data()
    xtr, xte = xtr.astype("float32") / 255.0, xte.astype("float32") / 255.0
    idx = np.random.default_rng(val_seed).permutation(len(xtr))
    va, tr = idx[:n_val], idx[n_val:]
    return (xtr[tr], ytr[tr]), (xtr[va], ytr[va]), (xte, yte)


def mlp_classifier(seed):
    from tensorflow import keras
    keras.utils.set_random_seed(seed)
    m = keras.Sequential([keras.Input((28, 28)), keras.layers.Flatten(),
                          keras.layers.Dense(256, activation="relu"), keras.layers.Dense(128, activation="relu"),
                          keras.layers.Dense(64, activation="relu"), keras.layers.Dense(10, activation="softmax")])
    m.compile(optimizer=keras.optimizers.Adam(1e-3), loss="sparse_categorical_crossentropy", metrics=["accuracy"])
    return m


def cnn_classifier(seed):
    """Small CNN extension: two conv blocks, dropout. About 0.4M parameters."""
    from tensorflow import keras
    L = keras.layers
    keras.utils.set_random_seed(seed)
    m = keras.Sequential([keras.Input((28, 28, 1)),
                          L.Conv2D(32, 3, activation="relu", padding="same"), L.MaxPooling2D(),
                          L.Conv2D(64, 3, activation="relu", padding="same"), L.MaxPooling2D(),
                          L.Flatten(), L.Dropout(0.3), L.Dense(128, activation="relu"), L.Dropout(0.3),
                          L.Dense(10, activation="softmax")])
    m.compile(optimizer=keras.optimizers.Adam(1e-3), loss="sparse_categorical_crossentropy", metrics=["accuracy"])
    return m


def part2(seeds, epochs, quick):
    from sklearn.linear_model import LogisticRegression
    from sklearn.metrics import confusion_matrix, f1_score
    from tensorflow import keras
    (xtr, ytr), (xva, yva), (xte, yte) = load_fmnist()
    if quick:
        xtr, ytr = xtr[:5000], ytr[:5000]
    rows, curves, cms, per_class = [], {}, {}, []
    rows.append({"model": "majority_class", "seed": None,
                 "test_accuracy": float(np.mean(yte == np.bincount(ytr).argmax()))})
    lr = LogisticRegression(max_iter=500, C=1.0)
    lr.fit(xtr.reshape(len(xtr), -1), ytr)
    p = lr.predict(xte.reshape(len(xte), -1))
    rows.append({"model": "logistic_regression", "seed": None, "test_accuracy": float(np.mean(p == yte)),
                 "macro_f1": float(f1_score(yte, p, average="macro"))})

    for name, builder, reshape in [("mlp_256_128_64", mlp_classifier, False), ("cnn_2block", cnn_classifier, True)]:
        for s in seeds:
            m = builder(s)
            a, b, c = (xtr[..., None], xva[..., None], xte[..., None]) if reshape else (xtr, xva, xte)
            h = m.fit(a, ytr, validation_data=(b, yva), epochs=epochs, batch_size=64, verbose=0,
                      callbacks=[keras.callbacks.EarlyStopping(monitor="val_loss", patience=4,
                                                               restore_best_weights=True)])
            prob = m.predict(c, verbose=0); pred = prob.argmax(1)
            rows.append({"model": name, "seed": s, "test_accuracy": float(np.mean(pred == yte)),
                         "macro_f1": float(f1_score(yte, pred, average="macro")),
                         "epochs": len(h.history["loss"]),
                         "best_val_accuracy": float(max(h.history["val_accuracy"])),
                         "params": int(m.count_params())})
            curves[f"{name}_seed{s}"] = h.history
            if s == seeds[0]:
                cms[name] = confusion_matrix(yte, pred)
                per_class.append(pd.DataFrame({"model": name, "class": CLASSES,
                                               "f1": f1_score(yte, pred, average=None)}))
            print(name, s, rows[-1], flush=True)
    return pd.DataFrame(rows), curves, cms, pd.concat(per_class)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--quick", action="store_true")
    args = ap.parse_args()
    seeds = [1, 2] if args.quick else [1, 2, 3]
    (OUT / "tables").mkdir(parents=True, exist_ok=True); (OUT / "figures").mkdir(exist_ok=True)

    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    reg, reg_curves = part1(seeds, 20 if args.quick else 200)
    reg.to_csv(OUT / "tables" / "regression_results.csv", index=False)
    clf, clf_curves, cms, per_class = part2(seeds, 2 if args.quick else 40, args.quick)
    clf.to_csv(OUT / "tables" / "classification_results.csv", index=False)
    per_class.to_csv(OUT / "tables" / "per_class_f1.csv", index=False)

    # Figures
    fig, ax = plt.subplots(figsize=(6, 4))
    h = reg_curves[seeds[0]]
    ax.plot(np.sqrt(h["loss"]), label="training"); ax.plot(np.sqrt(h["val_loss"]), label="validation")
    ax.axhline(0.1, ls="--", c="k", lw=1, label="noise floor (σ = 0.1)")
    ax.set(xlabel="Epoch", ylabel="RMSE", yscale="log", title="Regression MLP: learning curve (seed 1)")
    ax.legend(); fig.tight_layout(); fig.savefig(OUT / "figures" / "regression_learning_curve.png", dpi=160); plt.close(fig)

    fig, axes = plt.subplots(1, 2, figsize=(10, 4))
    for name, col in [("mlp_256_128_64", "#7570b3"), ("cnn_2block", "#1b9e77")]:
        h = clf_curves[f"{name}_seed{seeds[0]}"]
        axes[0].plot(h["loss"], c=col, ls="--", label=f"{name} train"); axes[0].plot(h["val_loss"], c=col, label=f"{name} val")
        axes[1].plot(h["accuracy"], c=col, ls="--", label=f"{name} train"); axes[1].plot(h["val_accuracy"], c=col, label=f"{name} val")
    axes[0].set(xlabel="Epoch", ylabel="Cross-entropy", title="Loss"); axes[1].set(xlabel="Epoch", ylabel="Accuracy", title="Accuracy")
    for a in axes: a.legend(fontsize=7)
    fig.tight_layout(); fig.savefig(OUT / "figures" / "fmnist_learning_curves.png", dpi=160); plt.close(fig)

    fig, axes = plt.subplots(1, 2, figsize=(12, 5.2))
    for a, (name, cm) in zip(axes, cms.items()):
        cmn = cm / cm.sum(1, keepdims=True)
        a.imshow(cmn, cmap="Blues", vmin=0, vmax=1)
        a.set_xticks(range(10)); a.set_xticklabels(CLASSES, rotation=60, ha="right", fontsize=7)
        a.set_yticks(range(10)); a.set_yticklabels(CLASSES, fontsize=7)
        for i in range(10):
            for j in range(10):
                if cmn[i, j] >= 0.02:
                    a.text(j, i, f"{cmn[i, j]:.2f}", ha="center", va="center", fontsize=6,
                           color="white" if cmn[i, j] > 0.5 else "black")
        a.set(title=f"{name} (seed {seeds[0]}): row-normalised", xlabel="Predicted", ylabel="True")
    fig.tight_layout(); fig.savefig(OUT / "figures" / "fmnist_confusion_matrices.png", dpi=160); plt.close(fig)

    rs = reg.groupby("model")[["rmse", "r2"]].agg(["mean", "std"]).round(4)
    cs = clf.groupby("model")[["test_accuracy", "macro_f1"]].agg(["mean", "std"]).round(4)
    for t in (rs, cs):
        t.columns = ["_".join(c) for c in t.columns]
    rs.to_csv(OUT / "tables" / "regression_summary.csv"); cs.to_csv(OUT / "tables" / "classification_summary.csv")
    print(rs); print(cs)


if __name__ == "__main__":
    main()
