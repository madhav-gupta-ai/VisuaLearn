"""Unsupervised learning, made watchable: animated k-means and the
elbow method.
"""

import numpy as np
import matplotlib.pyplot as plt
from matplotlib.animation import FuncAnimation
from sklearn.cluster import KMeans
from sklearn.datasets import make_blobs
from sklearn.decomposition import PCA

from ._anim import Movie
from ._style import PALETTE, MUTED, TEXT, class_colors, new_figure, caption


def kmeans_dance(X=None, n_clusters=3, max_iter=12, fps=2, random_state=2):
    """Animate Lloyd's algorithm: points claim their nearest centre,
    centres move to the middle of their points, repeat until nothing moves.

    Each frame ``i`` runs ``KMeans(max_iter=i)`` from the *same* starting
    centres, so the animation shows the genuine scikit-learn iterations.
    """
    rng = np.random.RandomState(random_state)
    if X is None:
        X, _ = make_blobs(n_samples=260, centers=n_clusters,
                          cluster_std=1.3, random_state=7)
    X = np.asarray(X, dtype=float)

    # A deliberately awkward start (random points) so we get to watch
    # several iterations rather than instant convergence.
    init = X[rng.choice(len(X), n_clusters, replace=False)]

    snapshots, center_trail = [], [init]
    converged = False
    for i in range(1, max_iter + 1):
        km = KMeans(n_clusters=n_clusters, init=init, n_init=1,
                    max_iter=i, algorithm="lloyd", random_state=0).fit(X)
        snapshots.append((km.labels_.copy(), km.cluster_centers_.copy(),
                          km.inertia_))
        center_trail.append(km.cluster_centers_.copy())
        if km.n_iter_ < i:          # converged before using all iterations
            converged = True
            break

    # k-means runs on the full data; only the drawing is projected to 2-D.
    if X.shape[1] > 2:
        pca = PCA(n_components=2, random_state=0).fit(X)
        P, project = pca.transform(X), pca.transform
        xlabel, ylabel = "PCA component 1", "PCA component 2"
        note = ("Your data has more than 2 features, so the clustering is "
                "drawn projected to 2-D with PCA.")
    else:
        P, project = X, (lambda points: points)
        xlabel, ylabel = "feature 0", "feature 1"
        note = None

    colors = class_colors(n_clusters)
    fig, ax = plt.subplots(figsize=(6.4, 5.4))
    fig.set_layout_engine("constrained")
    if note:
        caption(fig, note, on_canvas=True)

    def draw(f):
        ax.clear()
        if f == 0:
            ax.scatter(P[:, 0], P[:, 1], s=24, color=MUTED, alpha=0.5,
                       edgecolors="white", linewidths=0.4)
            cen = project(init)
            title = "Start: {} random centres, no clusters yet".format(
                n_clusters)
        else:
            labels, cen, inertia = snapshots[f - 1]
            cen = project(cen)
            for c in range(n_clusters):
                m = labels == c
                ax.scatter(P[m, 0], P[m, 1], s=24, color=colors[c],
                           alpha=0.65, edgecolors="white", linewidths=0.4)
            title = "Iteration {} - inertia {:.0f}".format(f, inertia)
            # Trail showing how each centre has wandered.
            trail = np.array([project(t) for t in center_trail[:f + 1]])
            for c in range(n_clusters):
                ax.plot(trail[:, c, 0], trail[:, c, 1], "--", color=colors[c],
                        linewidth=1.2, alpha=0.7)
        ax.scatter(cen[:, 0], cen[:, 1], s=320, marker="*",
                   c=colors[:n_clusters], edgecolors=TEXT, linewidths=1.4,
                   zorder=5)
        if f == len(snapshots):
            title += ("  -  converged!" if converged
                      else "  -  stopped at max_iter")
        ax.set_title(title)
        ax.set_xlabel(xlabel); ax.set_ylabel(ylabel)
        return []

    anim = FuncAnimation(fig, draw, frames=len(snapshots) + 1,
                         interval=1000 / fps, blit=False)
    return Movie(anim, fig, fps=fps)


def elbow(X, k_range=range(1, 11), random_state=0):
    """The elbow method: inertia vs. number of clusters, with the
    'elbow' (sharpest bend) automatically highlighted.
    """
    X = np.asarray(X, dtype=float)
    ks = list(k_range)
    inertias = [KMeans(n_clusters=k, n_init=10,
                       random_state=random_state).fit(X).inertia_
                for k in ks]

    # Sharpest bend = farthest point from the line joining the ends.
    pts = np.column_stack([ks, inertias]).astype(float)
    pts_n = (pts - pts.min(0)) / (np.ptp(pts, axis=0) + 1e-12)
    a, bpt = pts_n[0], pts_n[-1]
    line, rel = bpt - a, pts_n - a
    # 2-D cross product = the perpendicular distance, up to |line|.
    d = np.abs(line[0] * rel[:, 1] - line[1] * rel[:, 0]) / (
        np.linalg.norm(line) + 1e-12)
    best = int(np.argmax(d))

    fig, ax = new_figure(width=6.2, height=4.4)
    ax.plot(ks, inertias, "o-", color=PALETTE[0])
    ax.scatter([ks[best]], [inertias[best]], s=260, marker="*",
               color=PALETTE[4], edgecolors=TEXT, linewidths=0.8, zorder=5)
    ax.annotate("elbow at k = {}".format(ks[best]),
                xy=(ks[best], inertias[best]), xytext=(18, 18),
                textcoords="offset points", fontweight="bold",
                arrowprops=dict(arrowstyle="->", color=MUTED))
    ax.set_xlabel("number of clusters k")
    ax.set_ylabel("inertia (within-cluster spread)")
    ax.set_title("Elbow method")
    caption(fig, "Inertia always falls as k grows - we want the bend "
                 "where adding clusters stops paying off.")
    return fig
