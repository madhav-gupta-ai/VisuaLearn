"""Export the images the README shows, into ``docs/``.

Run from the repository root::

    python scripts/make_gifs.py

The animations are the same calls as in ``notebooks/02_animations.ipynb``, just
saved as GIFs so they play on GitHub. Rendered at a lower dpi than the notebook
uses so the files stay small enough to commit.
"""
import os

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

import visualearn as vl
from sklearn.datasets import make_moons
from sklearn.linear_model import LogisticRegression
from sklearn.neighbors import KNeighborsClassifier
from sklearn.neural_network import MLPClassifier
from sklearn.svm import SVC
from sklearn.tree import DecisionTreeClassifier

HERE = os.path.dirname(os.path.abspath(__file__))
DOCS = os.path.join(os.path.dirname(HERE), "docs")
DPI = 62          # keeps each GIF comfortably under a megabyte

os.makedirs(DOCS, exist_ok=True)
matplotlib.rcParams["figure.dpi"] = DPI

X_moons, y_moons = make_moons(n_samples=240, noise=0.25, random_state=0)


def report(name):
    path = os.path.join(DOCS, name)
    print("{:<28} {:6.0f} KB".format(name, os.path.getsize(path) / 1024))


# --- animations -----------------------------------------------------------
vl.watch_it_learn(MLPClassifier(hidden_layer_sizes=(16, 16), random_state=1,
                                learning_rate_init=0.05),
                  X_moons, y_moons, frames=24).save(
    os.path.join(DOCS, "watch_it_learn.gif"))
report("watch_it_learn.gif")

vl.gradient_descent(lr=0.12, steps=30).save(
    os.path.join(DOCS, "gradient_descent.gif"))
report("gradient_descent.gif")

vl.kmeans_dance(n_clusters=3).save(os.path.join(DOCS, "kmeans_dance.gif"))
report("kmeans_dance.gif")

# --- static banner --------------------------------------------------------
fig = vl.compare_boundaries({
    "Logistic Regression": LogisticRegression(),
    "Decision Tree": DecisionTreeClassifier(max_depth=4, random_state=0),
    "k-NN (k=5)": KNeighborsClassifier(5),
    "RBF SVM": SVC(gamma=2),
}, X_moons, y_moons)
fig.savefig(os.path.join(DOCS, "compare_boundaries.png"), dpi=110,
            bbox_inches="tight")
plt.close(fig)
report("compare_boundaries.png")
