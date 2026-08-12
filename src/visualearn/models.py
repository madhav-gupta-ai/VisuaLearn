"""Peek inside specific model families: decision trees, feature
importances, and regression fits.
"""

import numpy as np
from sklearn.exceptions import NotFittedError
from sklearn.tree import plot_tree
from sklearn.utils.validation import check_is_fitted

from ._style import (PALETTE, MUTED, TEXT, DIVERGING, class_colors,
                     new_figure, caption)


def _fit_if_needed(model, X, y):
    try:
        check_is_fitted(model)
    except NotFittedError:
        model.fit(X, y)
    return model


def tree_map(model, X=None, y=None, feature_names=None, class_names=None,
             max_depth=3):
    """Draw a decision tree as the flowchart it really is, with nodes
    tinted by their majority class.

    Only the top ``max_depth`` levels are drawn so it stays readable.
    """
    if X is not None:
        _fit_if_needed(model, X, y)
    depth = model.get_depth()
    fig, ax = new_figure(width=10.5, height=6.0)
    plot_tree(model, ax=ax, feature_names=feature_names,
              class_names=class_names, filled=True, rounded=True,
              impurity=False, fontsize=9, max_depth=max_depth,
              proportion=True)
    shown = min(depth, max_depth)
    ax.set_title("Inside the decision tree (showing {} of {} levels)"
                 .format(shown, depth))
    ax.grid(False)
    caption(fig, "Read each box top-down: the question asked, the share "
                 "of samples that reach it, and the class it would "
                 "predict. Stronger colour = purer node.")
    return fig


def feature_race(model, X=None, y=None, feature_names=None, top=12):
    """Horizontal bar chart of feature importances (trees, forests,
    boosting) or absolute coefficients (linear models).
    """
    if X is not None:
        _fit_if_needed(model, X, y)
    if hasattr(model, "feature_importances_"):
        values = np.asarray(model.feature_importances_)
        kind = "importance (how much splits on this feature help)"
        signed = False
    elif hasattr(model, "coef_"):
        coef = np.asarray(model.coef_)
        values = coef.ravel() if coef.ndim == 1 else np.abs(coef).mean(0)
        kind = "coefficient (weight the model puts on this feature)"
        signed = coef.ndim == 1
    else:
        raise ValueError("{} exposes neither feature_importances_ nor "
                         "coef_.".format(type(model).__name__))

    n = len(values)
    names = (list(feature_names) if feature_names is not None
             else ["feature {}".format(i) for i in range(n)])
    order = np.argsort(np.abs(values))[::-1][:top][::-1]

    fig, ax = new_figure(width=6.6, height=1.2 + 0.42 * len(order))
    vals = values[order]
    if signed:
        colors = [PALETTE[3] if v < 0 else PALETTE[2] for v in vals]
    else:
        colors = [PALETTE[0]] * len(order)
    bars = ax.barh(range(len(order)), vals, color=colors,
                   edgecolor="white", linewidth=0.8)
    ax.bar_label(bars, fmt="%.3f", padding=3, fontsize=8, color=MUTED)
    ax.set_yticks(range(len(order)))
    ax.set_yticklabels([names[i] for i in order])
    ax.set_xlabel(kind)
    ax.set_title("Which features does {} listen to?".format(
        type(model).__name__))
    if signed:
        ax.axvline(0, color=MUTED, linewidth=1)
        caption(fig, "Coral bars push predictions up, blue bars pull them "
                     "down. (Compare fairly only if features are scaled.)")
    else:
        caption(fig, "Longer bar = the model relies on that feature more.")
    return fig


def regression_view(model, X, y, feature_names=None):
    """Visualise a regression model.

    * 1 feature: data, the fitted curve, and residual whiskers.
    * many features: predicted-vs-actual plot.
    Plus a residual panel - the quickest way to spot a biased model.
    """
    X = np.asarray(X, dtype=float)
    if X.ndim == 1:
        X = X.reshape(-1, 1)
    y = np.asarray(y, dtype=float)
    _fit_if_needed(model, X, y)
    pred = model.predict(X)
    resid = y - pred
    r2 = model.score(X, y)

    fig, (ax1, ax2) = new_figure(2, 1, width=5.2, height=4.4)
    if X.shape[1] == 1:
        xs = np.linspace(X.min(), X.max(), 300).reshape(-1, 1)
        ax1.scatter(X[:, 0], y, s=26, color=PALETTE[3], alpha=0.7,
                    edgecolors="white", linewidths=0.4, label="data")
        ax1.vlines(X[:, 0], pred, y, color=PALETTE[2], alpha=0.25,
                   linewidth=1)
        ax1.plot(xs, model.predict(xs), color=PALETTE[2],
                 label="model's curve")
        ax1.set_xlabel(feature_names[0] if feature_names is not None
                       else "feature 0")
        ax1.set_ylabel("target")
        ax1.set_title("Fit (R² = {:.3f})".format(r2))
        ax1.legend()
    else:
        lims = [min(y.min(), pred.min()), max(y.max(), pred.max())]
        ax1.plot(lims, lims, ":", color=MUTED, label="perfect predictions")
        ax1.scatter(y, pred, s=26, c=resid, cmap=DIVERGING, alpha=0.85,
                    edgecolors="white", linewidths=0.4)
        ax1.set_xlabel("actual value"); ax1.set_ylabel("predicted value")
        ax1.set_title("Predicted vs actual (R² = {:.3f})".format(r2))
        ax1.legend()

    ax2.axhline(0, color=MUTED, linewidth=1)
    ax2.scatter(pred, resid, s=26, c=resid, cmap=DIVERGING, alpha=0.85,
                edgecolors="white", linewidths=0.4)
    ax2.set_xlabel("predicted value")
    ax2.set_ylabel("residual (actual - predicted)")
    ax2.set_title("Residuals")
    fig.suptitle("Regression check-up - {}".format(type(model).__name__),
                 x=0.02, ha="left", fontsize=14)
    caption(fig, "Healthy residuals are a shapeless cloud around zero. "
                 "Curves or funnels mean the model is missing structure "
                 "in the data.")
    return fig
