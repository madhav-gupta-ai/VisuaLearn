"""Judge a trained model fairly: confusion matrix, per-class metrics,
ROC curves, and side-by-side model comparison.
"""

import numpy as np
from sklearn.metrics import (ConfusionMatrixDisplay, RocCurveDisplay,
                             precision_recall_fscore_support)
from sklearn.model_selection import cross_val_score

from ._style import (PALETTE, MUTED, TEXT, SEQUENTIAL, class_colors,
                     new_figure, caption)


def report(model, X_test, y_test, class_names=None):
    """One-figure exam report: confusion matrix on the left, per-class
    precision / recall / F1 bars on the right.
    """
    y_test = np.asarray(y_test)
    classes = np.unique(y_test)
    labels = (class_names if class_names is not None
              else [str(c) for c in classes])

    fig, (ax1, ax2) = new_figure(2, 1, width=5.0, height=4.4)
    ConfusionMatrixDisplay.from_estimator(
        model, X_test, y_test, display_labels=labels, cmap=SEQUENTIAL,
        colorbar=False, ax=ax1)
    ax1.set_title("Confusion matrix")
    ax1.grid(False)

    y_pred = model.predict(X_test)
    prec, rec, f1, _ = precision_recall_fscore_support(
        y_test, y_pred, labels=classes, zero_division=0)
    x = np.arange(len(classes))
    w = 0.26
    ax2.bar(x - w, prec, w, color=PALETTE[0], label="precision")
    ax2.bar(x, rec, w, color=PALETTE[2], label="recall")
    ax2.bar(x + w, f1, w, color=PALETTE[4], label="F1")
    ax2.set_xticks(x); ax2.set_xticklabels(labels)
    ax2.set_ylim(0, 1.05)
    ax2.axhline(1.0, color=MUTED, linewidth=0.8, linestyle=":")
    ax2.set_title("Per-class scores")
    ax2.legend(loc="lower right")

    acc = (y_pred == y_test).mean()
    fig.suptitle("Test-set report - {}  (accuracy {:.1%})".format(
        type(model).__name__, acc), x=0.02, ha="left", fontsize=14)
    caption(fig, "Matrix rows = the truth, columns = the model's guesses. "
                 "Off-diagonal cells are mistakes - darker means more of "
                 "them. Precision: 'when it says X, is it right?'  "
                 "Recall: 'does it find all the X?'")
    return fig


def roc_race(models, X_test, y_test):
    """Overlay ROC curves for several fitted binary classifiers.

    Parameters
    ----------
    models : dict mapping display name -> *fitted* estimator
    """
    y_test = np.asarray(y_test)
    if len(np.unique(y_test)) != 2:
        raise ValueError("roc_race is for binary classification - your "
                         "target has {} classes. Try report() instead."
                         .format(len(np.unique(y_test))))
    fig, ax = new_figure(width=5.8, height=5.0)
    for color, (name, model) in zip(class_colors(len(models)),
                                    models.items()):
        # Recolour after drawing: scikit-learn 1.9 no longer accepts color=.
        RocCurveDisplay.from_estimator(model, X_test, y_test, ax=ax,
                                       name=name).line_.set_color(color)
    ax.plot([0, 1], [0, 1], ":", color=MUTED, label="coin flip")
    ax.legend(loc="lower right")
    ax.set_title("ROC curves - closer to the top-left corner wins")
    caption(fig, "Each curve trades off catching positives (up) against "
                 "false alarms (right). AUC = area under the curve; "
                 "1.0 is perfect, 0.5 is guessing.")
    return fig


def tournament(models, X, y, cv=5, scoring=None):
    """Cross-validated model comparison: every model is scored on the
    same folds, shown as colourful dot-and-bar summaries.

    Parameters
    ----------
    models : dict mapping display name -> (unfitted) estimator
    """
    names = list(models)
    scores = [cross_val_score(models[n], X, y, cv=cv, scoring=scoring,
                              n_jobs=-1) for n in names]
    means = [s.mean() for s in scores]
    order = np.argsort(means)[::-1]
    colors = class_colors(len(names))

    fig, ax = new_figure(width=6.6, height=0.9 + 0.75 * len(names))
    for rank, i in enumerate(order):
        ypos = len(names) - 1 - rank
        ax.barh(ypos, means[i], height=0.62, color=colors[i], alpha=0.35,
                edgecolor=colors[i], linewidth=1.4)
        ax.scatter(scores[i], np.full(len(scores[i]), ypos), s=46,
                   color=colors[i], edgecolors="white", linewidths=0.8,
                   zorder=4)
        ax.text(means[i] + 0.004, ypos, "{:.3f}".format(means[i]),
                va="center", fontweight="bold", color=TEXT, fontsize=10)
    ax.set_yticks(range(len(names)))
    ax.set_yticklabels([names[i] for i in order[::-1]])
    ax.set_xlabel(scoring or "score")
    lo = min(min(s) for s in scores)
    if lo >= 0 and max(max(s) for s in scores) <= 1:   # e.g. accuracy, R²
        ax.set_xlim(max(0.0, lo - 0.05), 1.02)
    ax.set_title("Model tournament ({}-fold cross-validation)".format(
        len(scores[0])))
    champ = names[order[0]]
    caption(fig, "Each dot is one fold; the bar shows the mean. "
                 "Overlapping dots between models = the difference may "
                 "just be luck. Winner this time: " + champ + ".")
    return fig
