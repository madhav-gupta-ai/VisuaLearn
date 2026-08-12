"""Understand the *training process*: learning curves, hyper-parameter
tuning curves, and an animated gradient-descent walkthrough.
"""

import numpy as np
import matplotlib.pyplot as plt
from matplotlib.animation import FuncAnimation
from sklearn.model_selection import learning_curve, validation_curve

from ._anim import Movie
from ._style import PALETTE, MUTED, TEXT, SEQUENTIAL, new_figure, caption


def learning_journey(model, X, y, cv=5, scoring=None, train_sizes=None,
                     random_state=0):
    """Plot a learning curve: score vs. amount of training data, for both
    the training set and cross-validation folds.

    The gap between the two bands is the classic picture of overfitting;
    two low curves close together mean underfitting.
    """
    if train_sizes is None:
        train_sizes = np.linspace(0.1, 1.0, 8)
    sizes, train_scores, val_scores = learning_curve(
        model, X, y, cv=cv, scoring=scoring, train_sizes=train_sizes,
        shuffle=True, random_state=random_state, n_jobs=-1)

    tr_mean, tr_std = train_scores.mean(1), train_scores.std(1)
    va_mean, va_std = val_scores.mean(1), val_scores.std(1)

    fig, ax = new_figure(width=6.6, height=4.6)
    ax.plot(sizes, tr_mean, "o-", color=PALETTE[0], label="training score")
    ax.fill_between(sizes, tr_mean - tr_std, tr_mean + tr_std,
                    color=PALETTE[0], alpha=0.15)
    ax.plot(sizes, va_mean, "o-", color=PALETTE[2],
            label="cross-validation score")
    ax.fill_between(sizes, va_mean - va_std, va_mean + va_std,
                    color=PALETTE[2], alpha=0.15)

    gap = tr_mean[-1] - va_mean[-1]
    ax.annotate("gap = {:.3f}".format(gap),
                xy=(sizes[-1], (tr_mean[-1] + va_mean[-1]) / 2),
                xytext=(-80, 0), textcoords="offset points",
                color=TEXT, fontweight="bold",
                arrowprops=dict(arrowstyle="-[, widthB={}".format(
                    min(max(abs(gap) * 40, 0.4), 40)), color=MUTED))
    ax.set_xlabel("number of training samples")
    ax.set_ylabel(scoring or "score")
    ax.set_title("Learning curve - {}".format(type(model).__name__))
    ax.legend(loc="lower right")
    bounded = (min(train_scores.min(), val_scores.min()) >= 0
               and max(train_scores.max(), val_scores.max()) <= 1)
    if not bounded:
        # The thresholds below only make sense for scores in [0, 1].
        verdict = ("A wide gap between the curves means overfitting; two "
                   "poor scores close together mean underfitting.")
    elif gap > 0.07:
        verdict = ("Large gap -> the model memorises training data "
                   "(overfitting). More data or a simpler model may help.")
    elif va_mean[-1] < 0.75:
        verdict = ("Both curves are low and close -> underfitting. "
                   "Try a more flexible model or better features.")
    else:
        verdict = ("Small gap and high validation score -> "
                   "the model generalises well. Nice!")
    caption(fig, verdict)
    return fig


def tuning_curve(model, X, y, param_name, param_range, cv=5, scoring=None):
    """Validation curve: how one hyper-parameter changes train vs.
    validation scores, with the sweet spot highlighted.
    """
    param_range = np.asarray(list(param_range))
    train_scores, val_scores = validation_curve(
        model, X, y, param_name=param_name, param_range=param_range,
        cv=cv, scoring=scoring, n_jobs=-1)
    tr_mean, tr_std = train_scores.mean(1), train_scores.std(1)
    va_mean, va_std = val_scores.mean(1), val_scores.std(1)

    fig, ax = new_figure(width=6.6, height=4.6)
    numeric = np.issubdtype(param_range.dtype, np.number)
    xs = param_range if numeric else np.arange(len(param_range))
    log = bool(numeric and (param_range > 0).all()
               and param_range.max() / param_range.min() > 100)
    plot = ax.semilogx if log else ax.plot

    plot(xs, tr_mean, "o-", color=PALETTE[0], label="training score")
    ax.fill_between(xs, tr_mean - tr_std, tr_mean + tr_std,
                    color=PALETTE[0], alpha=0.15)
    plot(xs, va_mean, "o-", color=PALETTE[2], label="validation score")
    ax.fill_between(xs, va_mean - va_std, va_mean + va_std,
                    color=PALETTE[2], alpha=0.15)

    best = int(np.argmax(va_mean))
    ax.scatter([xs[best]], [va_mean[best]], s=240, marker="*",
               color=PALETTE[4], edgecolors=TEXT, linewidths=0.8, zorder=5,
               label="sweet spot")
    ax.axvline(xs[best], color=PALETTE[4], linestyle="--", linewidth=1,
               alpha=0.6)
    if not numeric:
        ax.set_xticks(xs)
        ax.set_xticklabels([str(p) for p in param_range])
    ax.set_xlabel(param_name)
    ax.set_ylabel(scoring or "score")
    ax.set_title("Tuning '{}' on {}".format(param_name,
                                            type(model).__name__))
    ax.legend(loc="best")
    caption(fig, "On one side of the star the model is too simple "
                 "(underfits). On the other, the training score keeps "
                 "rising while validation falls - the model starts "
                 "memorising (overfits). "
                 "Best {} = {}".format(param_name, param_range[best]))
    return fig


def gradient_descent(X=None, y=None, lr=0.1, steps=30, fps=4,
                     random_state=0):
    """Animated gradient descent on simple linear regression.

    Left panel: the data and the current best-fit line.
    Right panel: the loss landscape over (slope, intercept) with the
    path the optimiser walks downhill.

    If no data is given, a small noisy linear dataset is generated.
    """
    rng = np.random.RandomState(random_state)
    if X is None:
        X = rng.uniform(-2, 2, 60)
        y = 1.6 * X - 0.7 + rng.normal(0, 0.55, X.shape)
    X = np.asarray(X, dtype=float).ravel()
    y = np.asarray(y, dtype=float).ravel()
    # Standardise x for stable, well-conditioned descent.
    xm, xs = X.mean(), X.std()
    Xs = (X - xm) / xs

    def loss(w, b):
        return np.mean((w * Xs + b - y) ** 2)

    # Run plain batch gradient descent, recording the path.
    w, b = -2.5, 2.5
    path = [(w, b, loss(w, b))]
    for _ in range(steps):
        err = w * Xs + b - y
        w -= lr * 2 * np.mean(err * Xs)
        b -= lr * 2 * np.mean(err)
        path.append((w, b, loss(w, b)))
    path = np.array(path)

    # Loss surface for the contour plot.
    w_grid = np.linspace(path[:, 0].min() - 1, path[:, 0].max() + 1, 120)
    b_grid = np.linspace(path[:, 1].min() - 1, path[:, 1].max() + 1, 120)
    W, B = np.meshgrid(w_grid, b_grid)
    L = ((W[..., None] * Xs + B[..., None] - y) ** 2).mean(-1)

    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(10.4, 4.6))
    fig.set_layout_engine("constrained")

    def draw(i):
        wi, bi, li = path[i]
        ax1.clear(); ax2.clear()

        ax1.scatter(Xs, y, s=24, color=PALETTE[3], alpha=0.7,
                    edgecolors="white", linewidths=0.4)
        xs_line = np.linspace(Xs.min(), Xs.max(), 2)
        ax1.plot(xs_line, wi * xs_line + bi, color=PALETTE[2], linewidth=2.6)
        # Residual whiskers - the "errors" the loss is summing up.
        pred = wi * Xs + bi
        ax1.vlines(Xs, pred, y, color=PALETTE[2], alpha=0.25, linewidth=1)
        ax1.set_title("Step {} - the line so far".format(i))
        ax1.set_xlabel("x (standardised)"); ax1.set_ylabel("y")

        ax2.contourf(W, B, L, levels=28, cmap=SEQUENTIAL)
        ax2.contour(W, B, L, levels=14, colors="white", linewidths=0.4,
                    alpha=0.6)
        ax2.plot(path[:i + 1, 0], path[:i + 1, 1], "-", color=TEXT,
                 linewidth=1.4, alpha=0.8)
        ax2.scatter([wi], [bi], s=90, color=PALETTE[2], edgecolors="white",
                    linewidths=1.2, zorder=5)
        ax2.set_title("Loss landscape - MSE = {:.3f}".format(li))
        ax2.set_xlabel("slope w"); ax2.set_ylabel("intercept b")
        return []

    anim = FuncAnimation(fig, draw, frames=len(path), interval=1000 / fps,
                         blit=False)
    return Movie(anim, fig, fps=fps)
