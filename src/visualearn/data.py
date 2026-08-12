"""Visualise datasets *before* any model is trained.

Students should always look at their data first - these helpers make
that step colourful and obvious.
"""

import numpy as np
import matplotlib.pyplot as plt
from sklearn.model_selection import train_test_split

from ._style import (PALETTE, MUTED, TEXT, class_colors, new_figure, caption)


def _as_array(X):
    X = np.asarray(X, dtype=float)
    if X.ndim == 1:
        X = X.reshape(-1, 1)
    return X


def _names(n, feature_names):
    if feature_names is None:
        return ["feature {}".format(i) for i in range(n)]
    return list(feature_names)


def explore(X, y=None, feature_names=None, class_names=None, max_features=5):
    """Pairwise tour of a dataset: histograms on the diagonal, scatter
    plots off it, everything coloured by class.

    Parameters
    ----------
    X : array-like of shape (n_samples, n_features)
    y : array-like of class labels, optional
    feature_names, class_names : lists of str, optional
    max_features : only the first ``max_features`` columns are shown.
    """
    X = _as_array(X)
    n_feat = min(X.shape[1], max_features)
    names = _names(X.shape[1], feature_names)[:n_feat]

    if y is None:
        groups = [("all data", np.arange(len(X)), PALETTE[0])]
    else:
        y = np.asarray(y)
        classes = np.unique(y)
        labels = (class_names if class_names is not None
                  else ["class {}".format(c) for c in classes])
        colors = class_colors(len(classes))
        groups = [(labels[i], np.where(y == c)[0], colors[i])
                  for i, c in enumerate(classes)]

    fig, axes = new_figure(n_feat, n_feat, width=2.3, height=2.1,
                           squeeze=False)
    for i in range(n_feat):
        for j in range(n_feat):
            ax = axes[i][j]
            for label, idx, color in groups:
                if i == j:
                    ax.hist(X[idx, j], bins=18, color=color, alpha=0.55,
                            label=label, edgecolor="white", linewidth=0.4)
                else:
                    ax.scatter(X[idx, j], X[idx, i], s=14, color=color,
                               alpha=0.65, edgecolors="white",
                               linewidths=0.3, label=label)
            if i == n_feat - 1:
                ax.set_xlabel(names[j])
            if j == 0:
                ax.set_ylabel(names[i])
            ax.tick_params(labelsize=7)
    handles, labels_ = axes[0][0].get_legend_handles_labels()
    fig.legend(handles, labels_, loc="upper right", ncols=len(groups),
               bbox_to_anchor=(1.0, 1.06))
    fig.suptitle("Get to know your data", x=0.02, ha="left", fontsize=14)
    caption(fig, "Diagonal: how each feature is distributed.  "
                 "Off-diagonal: how pairs of features relate. "
                 "Well-separated colours = easier classification.")
    return fig


def class_balance(y, class_names=None):
    """Bar chart of how many samples each class has.

    Imbalanced classes are one of the most common beginner pitfalls -
    this makes them impossible to miss.
    """
    y = np.asarray(y)
    classes, counts = np.unique(y, return_counts=True)
    labels = (class_names if class_names is not None
              else [str(c) for c in classes])
    colors = class_colors(len(classes))

    fig, ax = new_figure(width=5.6, height=3.6)
    bars = ax.bar(labels, counts, color=colors, edgecolor="white",
                  linewidth=1.5)
    ax.bar_label(bars, padding=3, color=TEXT, fontweight="bold")
    ax.set_ylabel("number of samples")
    ax.set_title("Class balance")
    ratio = counts.max() / max(counts.min(), 1)
    note = ("Nicely balanced - accuracy is a fair metric here."
            if ratio < 1.5 else
            "Imbalanced! ({:.1f}x). Plain accuracy can mislead - look at "
            "per-class recall too.".format(ratio))
    caption(fig, note)
    return fig


def show_split(X, y, test_size=0.25, random_state=0):
    """Visualise a train/test split so students *see* that the test set
    is data the model never gets to learn from.

    Returns ``(X_train, X_test, y_train, y_test)`` exactly like
    :func:`sklearn.model_selection.train_test_split`, so this can be used
    as a drop-in replacement in their workflow.
    """
    X = _as_array(X)
    y = np.asarray(y)
    X_tr, X_te, y_tr, y_te = train_test_split(
        X, y, test_size=test_size, random_state=random_state, stratify=y)

    if X.shape[1] > 2:                       # project to 2-D just for the plot
        from sklearn.decomposition import PCA
        pca = PCA(n_components=2).fit(X)
        P_tr, P_te = pca.transform(X_tr), pca.transform(X_te)
        xl, yl = "PCA component 1", "PCA component 2"
    elif X.shape[1] == 2:
        P_tr, P_te = X_tr, X_te
        xl, yl = "feature 0", "feature 1"
    else:                                    # one feature: lay it on a line
        P_tr = np.c_[X_tr, np.zeros(len(X_tr))]
        P_te = np.c_[X_te, np.zeros(len(X_te))]
        xl, yl = "feature 0", ""

    classes = np.unique(y)
    colors = class_colors(len(classes))

    fig, (ax1, ax2) = new_figure(2, 1, width=4.6, height=4.0)
    for i, c in enumerate(classes):
        ax1.scatter(P_tr[y_tr == c, 0], P_tr[y_tr == c, 1], s=26,
                    color=colors[i], alpha=0.75, edgecolors="white",
                    linewidths=0.4, label="class {}".format(c))
        ax1.scatter(P_te[y_te == c, 0], P_te[y_te == c, 1], s=46,
                    facecolors="none", edgecolors=colors[i], linewidths=1.6,
                    marker="D")
    ax1.set_xlabel(xl); ax1.set_ylabel(yl)
    ax1.set_title("Filled = train   |   hollow ◇ = test")
    ax1.legend()

    sizes = [len(y_tr), len(y_te)]
    bars = ax2.bar(["train\n(model learns from this)",
                    "test\n(kept hidden until the end)"],
                   sizes, color=[PALETTE[0], PALETTE[2]],
                   edgecolor="white", linewidth=1.5)
    ax2.bar_label(bars, labels=["{} ({:.0f}%)".format(s, 100 * s / len(y))
                                for s in sizes],
                  padding=3, fontweight="bold")
    ax2.set_title("How the data was divided")
    fig.suptitle("Train / test split", x=0.02, ha="left", fontsize=14)
    caption(fig, "The model never sees the hollow points while learning - "
                 "they are our honest exam at the end.")
    return X_tr, X_te, y_tr, y_te
