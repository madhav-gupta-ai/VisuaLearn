"""See *what a classifier has actually learned* as a coloured map.

Built on :class:`sklearn.inspection.DecisionBoundaryDisplay`
(scikit-learn >= 1.1).
"""

import numpy as np
import matplotlib.pyplot as plt
import sklearn
from matplotlib.animation import FuncAnimation
from matplotlib.colors import to_rgba
from sklearn.base import clone
from sklearn.exceptions import NotFittedError
from sklearn.inspection import DecisionBoundaryDisplay
from sklearn.utils.validation import check_is_fitted

from ._anim import Movie
from ._style import MUTED, class_cmap, class_colors, new_figure, caption

_SKLEARN_VERSION = tuple(int(p) for p in sklearn.__version__.split(".")[:2])


def _ensure_2d(model, X, y):
    """Reduce to 2 features with PCA if needed (refitting a clone)."""
    X = np.asarray(X, dtype=float)
    note = None
    if X.shape[1] > 2:
        from sklearn.decomposition import PCA
        pca = PCA(n_components=2, random_state=0)
        X = pca.fit_transform(X)
        model = clone(model)
        note = ("Your data has more than 2 features, so it was projected to "
                "2-D with PCA just for this picture.")
    return model, X, note


def _axis_labels(feature_names, projected):
    """Axis titles that stay truthful after a PCA projection."""
    if projected:
        return "PCA component 1", "PCA component 2"
    if feature_names is not None:
        return feature_names[0], feature_names[1]
    return "feature 0", "feature 1"


def _region_style(n_classes):
    """Shading arguments for DecisionBoundaryDisplay.

    From scikit-learn 1.9 the multiclass regions ignore ``cmap`` and take
    their colours from ``multiclass_colors`` instead.
    """
    if n_classes > 2 and _SKLEARN_VERSION >= (1, 9):
        return {"multiclass_colors": [to_rgba(c, 0.30)
                                      for c in class_colors(n_classes)]}
    return {"cmap": class_cmap(n_classes, alpha=0.30)}


def _fitted(model, X, y):
    try:
        check_is_fitted(model)
    except NotFittedError:
        model.fit(X, y)
    return model


def decision_boundary(model, X, y, feature_names=None, title=None):
    """Paint the regions of feature space a classifier assigns to each
    class, with the training points on top.

    Misclassified training points are circled in red so students can see
    exactly where the model struggles.
    """
    y = np.asarray(y)
    model, X, note = _ensure_2d(model, X, y)
    model = _fitted(model, X, y)

    classes = np.unique(y)

    fig, ax = new_figure(width=6.4, height=5.2)
    xlabel, ylabel = _axis_labels(feature_names, note is not None)
    DecisionBoundaryDisplay.from_estimator(
        model, X, response_method="predict", plot_method="contourf",
        grid_resolution=300, ax=ax, xlabel=xlabel, ylabel=ylabel,
        **_region_style(len(classes)))
    colors = class_colors(len(classes))
    pred = model.predict(X)
    for i, c in enumerate(classes):
        m = y == c
        ax.scatter(X[m, 0], X[m, 1], s=34, color=colors[i],
                   edgecolors="white", linewidths=0.6,
                   label="class {}".format(c), zorder=3)
    wrong = pred != y
    if wrong.any():
        ax.scatter(X[wrong, 0], X[wrong, 1], s=120, facecolors="none",
                   edgecolors="#D63031", linewidths=1.8, zorder=4,
                   label="misclassified")
    acc = (pred == y).mean()
    ax.set_title(title or "{}  -  training accuracy {:.1%}".format(
        type(model).__name__, acc))
    ax.legend(loc="best")
    caption(fig, note or "Each shaded region is where the model would "
                         "predict that class. Red rings mark training "
                         "points the model gets wrong.")
    return fig


def compare_boundaries(models, X, y, feature_names=None):
    """Side-by-side decision boundaries for several models on the same
    data - perfect for 'linear vs tree vs k-NN' discussions.

    Parameters
    ----------
    models : dict mapping a display name -> (unfitted or fitted) estimator
    """
    y = np.asarray(y)
    X = np.asarray(X, dtype=float)
    names = list(models)
    n = len(names)
    classes = np.unique(y)
    colors = class_colors(len(classes))

    ncols = min(n, 3)
    nrows = int(np.ceil(n / ncols))
    fig, axes = new_figure(ncols, nrows, width=4.3, height=3.8,
                           squeeze=False)
    flat = [ax for row in axes for ax in row]
    for ax in flat[n:]:
        ax.set_visible(False)
    for ax, name in zip(flat, names):
        model, X2, _ = _ensure_2d(models[name], X, y)
        model = _fitted(model, X2, y)
        DecisionBoundaryDisplay.from_estimator(
            model, X2, response_method="predict", plot_method="contourf",
            grid_resolution=200, ax=ax, **_region_style(len(classes)))
        for i, c in enumerate(classes):
            m = y == c
            ax.scatter(X2[m, 0], X2[m, 1], s=18, color=colors[i],
                       edgecolors="white", linewidths=0.4, zorder=3)
        acc = (model.predict(X2) == y).mean()
        ax.set_title("{}\naccuracy {:.1%}".format(name, acc), fontsize=10)
        ax.set_xlabel(""); ax.set_ylabel("")
    fig.suptitle("Same data, different ways of thinking", x=0.02,
                 ha="left", fontsize=14)
    caption(fig, "Notice how each algorithm draws very different shapes: "
                 "straight lines, axis-aligned boxes, or wiggly local "
                 "neighbourhoods.")
    return fig


def watch_it_learn(model, X, y, frames=24, feature_names=None,
                   random_state=0, fps=4):
    """Animate a model's decision boundary as it learns.

    * If the estimator supports ``partial_fit`` (e.g. ``SGDClassifier``,
      ``MLPClassifier``), each frame is one or more extra training epochs.
    * Otherwise each frame re-fits a fresh clone on a growing slice of the
      shuffled training data, showing how more data sharpens the boundary.

    Returns a :class:`Movie` - just leave it as the last line of a
    notebook cell to get a play/pause player.
    """
    y = np.asarray(y)
    model, X, note = _ensure_2d(model, X, y)
    classes = np.unique(y)
    rng = np.random.RandomState(random_state)

    # Pre-compute the prediction grid coordinates once.
    pad_x = (X[:, 0].max() - X[:, 0].min()) * 0.1
    pad_y = (X[:, 1].max() - X[:, 1].min()) * 0.1
    xx, yy = np.meshgrid(
        np.linspace(X[:, 0].min() - pad_x, X[:, 0].max() + pad_x, 220),
        np.linspace(X[:, 1].min() - pad_y, X[:, 1].max() + pad_y, 220))
    grid = np.c_[xx.ravel(), yy.ravel()]
    # Map labels to 0..k-1 so contourf levels are stable across frames.
    lut = {c: i for i, c in enumerate(classes)}

    incremental = hasattr(model, "partial_fit")
    snapshots = []        # (Z, accuracy, frame label)
    if incremental:
        est = clone(model)
        epochs_per_frame = 1
        for f in range(frames):
            for _ in range(epochs_per_frame):
                est.partial_fit(X, y, classes=classes)
            Z = np.vectorize(lut.get)(est.predict(grid)).reshape(xx.shape)
            acc = (est.predict(X) == y).mean()
            snapshots.append((Z, acc,
                              "epoch {}".format((f + 1) * epochs_per_frame)))
        mode = "training epochs"
    else:
        order = rng.permutation(len(X))
        # Grow from a tiny sample up to the full dataset.
        sizes = np.unique(np.linspace(max(len(classes) * 3, 8), len(X),
                                      frames).astype(int))
        for k in sizes:
            idx = order[:k]
            if len(np.unique(y[idx])) < len(classes):
                continue
            est = clone(model).fit(X[idx], y[idx])
            Z = np.vectorize(lut.get)(est.predict(grid)).reshape(xx.shape)
            acc = (est.predict(X) == y).mean()
            snapshots.append((Z, acc, "{} training samples".format(k)))
        mode = "amount of training data"

    cmap_soft = class_cmap(len(classes), alpha=0.30)
    colors = class_colors(len(classes))
    levels = np.arange(len(classes) + 1) - 0.5
    xlabel, ylabel = _axis_labels(feature_names, note is not None)

    fig, ax = plt.subplots(figsize=(6.4, 5.4))
    fig.set_layout_engine("constrained")
    caption(fig, "Watching the boundary change with " + mode + "." +
                 (" " + note if note else ""), on_canvas=True)

    def draw(i):
        Z, acc, label = snapshots[i]
        ax.clear()
        ax.contourf(xx, yy, Z, levels=levels, cmap=cmap_soft)
        for ci, c in enumerate(classes):
            m = y == c
            ax.scatter(X[m, 0], X[m, 1], s=26, color=colors[ci],
                       edgecolors="white", linewidths=0.5, zorder=3)
        ax.set_title("{} learning - {}\naccuracy {:.1%}".format(
            type(model).__name__, label, acc))
        ax.set_xlabel(xlabel)
        ax.set_ylabel(ylabel)
        ax.text(0.99, 0.01, "frame {}/{}".format(i + 1, len(snapshots)),
                transform=ax.transAxes, ha="right", va="bottom",
                fontsize=8, color=MUTED)
        return []

    anim = FuncAnimation(fig, draw, frames=len(snapshots),
                         interval=1000 / fps, blit=False)
    return Movie(anim, fig, fps=fps)
