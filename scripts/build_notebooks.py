"""Generate the two demo notebooks in ``notebooks/``.

Run from the repository root::

    python scripts/build_notebooks.py

This writes the notebooks *without* outputs. To fill in the pictures::

    python -m nbconvert --to notebook --execute --inplace notebooks/01_quickstart.ipynb
"""
import os

import nbformat as nbf

HERE = os.path.dirname(os.path.abspath(__file__))
NOTEBOOKS = os.path.join(os.path.dirname(HERE), "notebooks")


class Builder:
    """Collects markdown and code cells for one notebook."""

    def __init__(self):
        self.cells = []

    def md(self, source):
        self.cells.append(nbf.v4.new_markdown_cell(source))

    def code(self, source):
        self.cells.append(nbf.v4.new_code_cell(source))

    def write(self, filename):
        nb = nbf.v4.new_notebook()
        nb.cells = self.cells
        nb.metadata.kernelspec = {"display_name": "Python 3",
                                  "language": "python", "name": "python3"}
        path = os.path.join(NOTEBOOKS, filename)
        nbf.write(nb, path)
        print("wrote {} with {} cells".format(filename, len(self.cells)))


# --------------------------------------------------------------------------
# 01 - the still pictures
# --------------------------------------------------------------------------
def quickstart():
    b = Builder()
    b.md("""# visualearn - a guided tour

`visualearn` is a teaching companion for **scikit-learn**. Every function is one line that
turns your data or model into a colourful, annotated picture, with a caption telling you
what to look for.

This notebook covers the still pictures. The animated ones live in
**[02_animations.ipynb](02_animations.ipynb)**.

Run All (Run menu -> Run All Cells) and scroll.""")

    b.code("""import numpy as np
import visualearn as vl

vl.hello()""")

    b.md("""---
## 1 - Get to know your data

Before training anything, *look* at the data. `vl.explore` gives a pairwise tour:
histograms on the diagonal, scatter plots elsewhere, coloured by class.
If colours separate cleanly somewhere, a model will find that pattern too.""")

    b.code("""from sklearn.datasets import load_iris

iris = load_iris()
X_iris, y_iris = iris.data, iris.target

vl.explore(X_iris, y_iris, feature_names=iris.feature_names,
           class_names=list(iris.target_names));""")

    b.md("Are the classes balanced? Imbalance makes plain accuracy misleading - "
         "`vl.class_balance` warns you automatically.")

    b.code("vl.class_balance(y_iris, class_names=list(iris.target_names));")

    b.md("""---
## 2 - Split honestly

`vl.show_split` is a drop-in replacement for `train_test_split` that also *shows* the split:
filled points are for learning, hollow diamonds are the hidden exam.""")

    b.code("""from sklearn.datasets import make_moons

X_moons, y_moons = make_moons(n_samples=240, noise=0.25, random_state=0)
X_train, X_test, y_train, y_test = vl.show_split(X_moons, y_moons, test_size=0.25)""")

    b.md("""---
## 3 - What did the model actually learn?

A classifier carves feature space into regions. `vl.decision_boundary` paints those regions
and circles every training point the model gets wrong.""")

    b.code("""from sklearn.neighbors import KNeighborsClassifier

vl.decision_boundary(KNeighborsClassifier(n_neighbors=5), X_moons, y_moons);""")

    b.md("Got more than 2 features? No problem - visualearn projects with PCA automatically "
         "(and tells you it did).")

    b.code("""from sklearn.linear_model import LogisticRegression

vl.decision_boundary(LogisticRegression(max_iter=500), X_iris, y_iris);""")

    b.md("""Different algorithms *think* in different shapes. Compare them on the same data:
straight cuts (logistic regression), axis-aligned boxes (trees), wiggly local
neighbourhoods (k-NN), smooth curves (RBF SVM).""")

    b.code("""from sklearn.tree import DecisionTreeClassifier
from sklearn.svm import SVC

vl.compare_boundaries({
    "Logistic Regression": LogisticRegression(),
    "Decision Tree": DecisionTreeClassifier(max_depth=4, random_state=0),
    "k-NN (k=5)": KNeighborsClassifier(5),
    "RBF SVM": SVC(gamma=2),
}, X_moons, y_moons);""")

    b.md("""---
## 4 - Overfitting and tuning

The **learning curve** answers: *would more data help?* A big gap between the bands means
the model memorises instead of generalising. The caption gives a verdict automatically.""")

    b.code("vl.learning_journey(DecisionTreeClassifier(random_state=0), X_iris, y_iris);")

    b.md("""The **tuning curve** sweeps one hyper-parameter and stars the sweet spot.
Watch the classic story: left of the star = too simple, right = memorising.""")

    b.code("""vl.tuning_curve(DecisionTreeClassifier(random_state=0),
                X_moons, y_moons, "max_depth", range(1, 16));""")

    b.md("Log-scale ranges are detected automatically - here, the SVM's `C` over six "
         "orders of magnitude.")

    b.code("vl.tuning_curve(SVC(), X_moons, y_moons, \"C\", np.logspace(-3, 3, 9));")

    b.md("""---
## 5 - Evaluate fairly

A real dataset: breast-cancer diagnosis (30 features). Train on the training split,
then get the full exam report on the held-out test set.""")

    b.code("""from sklearn.datasets import load_breast_cancer
from sklearn.ensemble import RandomForestClassifier

cancer = load_breast_cancer()
Xc_train, Xc_test, yc_train, yc_test = vl.show_split(cancer.data, cancer.target,
                                                     test_size=0.25)""")

    b.code("""forest = RandomForestClassifier(random_state=0).fit(Xc_train, yc_train)
vl.report(forest, Xc_test, yc_test, class_names=list(cancer.target_names));""")

    b.md("**ROC curves** for binary problems - closer to the top-left corner wins.")

    b.code("""logreg = LogisticRegression(max_iter=3000).fit(Xc_train, yc_train)
knn = KNeighborsClassifier(7).fit(Xc_train, yc_train)

vl.roc_race({"Random Forest": forest,
             "Logistic Regression": logreg,
             "k-NN (k=7)": knn}, Xc_test, yc_test);""")

    b.md("""And the **model tournament**: every model scored on the same cross-validation folds.
Each dot is one fold - when dots overlap between models, the difference may just be luck.""")

    b.code("""vl.tournament({
    "Logistic Regression": LogisticRegression(max_iter=3000),
    "Random Forest": RandomForestClassifier(random_state=0),
    "k-NN (k=7)": KNeighborsClassifier(7),
    "Decision Tree": DecisionTreeClassifier(random_state=0),
}, cancer.data, cancer.target);""")

    b.md("""---
## 6 - Look inside the model

A decision tree is just a flowchart of questions - `vl.tree_map` draws it like one.""")

    b.code("""tree = DecisionTreeClassifier(max_depth=4, random_state=0).fit(X_iris, y_iris)
vl.tree_map(tree, feature_names=iris.feature_names,
            class_names=list(iris.target_names));""")

    b.md("Which features does a model actually rely on? Works for tree ensembles "
         "(importances) *and* linear models (coefficients).")

    b.code("vl.feature_race(forest, feature_names=list(cancer.feature_names), top=10);")

    b.md("""---
## 7 - Regression check-ups

A straight line trying to fit a wave: the **residual plot** (bottom) exposes the failure -
healthy residuals should be a shapeless cloud, not a pattern.""")

    b.code("""from sklearn.linear_model import LinearRegression

rng = np.random.RandomState(1)
x_wave = np.sort(rng.uniform(-3, 3, 90)).reshape(-1, 1)
y_wave = np.sin(x_wave).ravel() + rng.normal(0, 0.25, 90)

vl.regression_view(LinearRegression(), x_wave, y_wave);""")

    b.md("A more flexible model fixes it - and the residual cloud loses its shape:")

    b.code("""from sklearn.ensemble import RandomForestRegressor

vl.regression_view(RandomForestRegressor(n_estimators=100, random_state=0),
                   x_wave, y_wave);""")

    b.md("With many features you get a predicted-vs-actual view instead (diabetes dataset):")

    b.code("""from sklearn.datasets import load_diabetes

diabetes = load_diabetes()
vl.regression_view(LinearRegression(), diabetes.data, diabetes.target,
                   feature_names=diabetes.feature_names);""")

    b.md("""---
## 8 - How many clusters?

No labels at all here. The **elbow method** plots how tightly points hug their cluster
centre as `k` grows - visualearn finds the bend for you.""")

    b.code("""from sklearn.datasets import make_blobs

X_blobs, _ = make_blobs(n_samples=320, centers=4, cluster_std=1.1, random_state=7)
vl.elbow(X_blobs, k_range=range(1, 10));""")

    b.md("""---
### That's the still-picture tour

Next: **[02_animations.ipynb](02_animations.ipynb)** - watch a model learn, watch gradient
descent walk downhill, and watch k-means dance.""")

    b.write("01_quickstart.ipynb")


# --------------------------------------------------------------------------
# 02 - the movies
# --------------------------------------------------------------------------
def animations():
    b = Builder()
    b.md("""# visualearn - the animated tour

Three visualearn functions return a `Movie` instead of a figure: leave one as the last line
of a cell and you get a player with play / pause / scrub controls.

> **Outputs are not saved in this notebook on purpose.** The players are interactive
> HTML + JavaScript, which GitHub's notebook viewer strips out - saving them would add
> several megabytes that nobody can watch. Run the cells yourself, or look at the GIFs
> in the [README](../README.md), which are exported from these very calls.""")

    b.code("""import numpy as np
import visualearn as vl""")

    b.md("""---
## 1 - Watch a model learn

This neural network starts clueless and reshapes its boundary epoch by epoch.
Press the play button on the player (or drag the slider).

Each frame is one `partial_fit` call, i.e. one epoch. scikit-learn's default
`learning_rate_init` of 0.001 is far too small to show progress in a couple of dozen
epochs - the boundary would sit still at 50% accuracy for the whole clip - so the
learning rate is turned up here. That is the honest lesson: an animation of training
is also a diagnostic of your learning rate.""")

    b.code("""from sklearn.datasets import make_moons
from sklearn.neural_network import MLPClassifier

X_moons, y_moons = make_moons(n_samples=240, noise=0.25, random_state=0)

vl.watch_it_learn(MLPClassifier(hidden_layer_sizes=(16, 16), random_state=1,
                                learning_rate_init=0.05),
                  X_moons, y_moons, frames=24)""")

    b.md("""Models without `partial_fit` are animated differently: each frame re-trains on a
**growing slice of data**, showing how more examples sharpen the boundary.""")

    b.code("""from sklearn.tree import DecisionTreeClassifier

vl.watch_it_learn(DecisionTreeClassifier(max_depth=6, random_state=0),
                  X_moons, y_moons, frames=14)""")

    b.md("""---
## 2 - Gradient descent, demystified

How does "training" actually work for many models? By walking downhill on a loss surface.
Left: the regression line improving. Right: the optimiser's path across the loss landscape.""")

    b.code("vl.gradient_descent(lr=0.12, steps=30)")

    b.md("""---
## 3 - Clustering: the k-means dance

No labels at all here. Watch scikit-learn's actual k-means iterations: points claim their
nearest star, centres move to the middle of their points, repeat until nothing moves.""")

    b.code("vl.kmeans_dance(n_clusters=3)")

    b.md("""---
## Export any animation

Every animated function returns a `Movie` - call `.save()` to export a GIF for slides:

```python
vl.gradient_descent(steps=25).save("gradient_descent.gif")
```

That is the full tour. Plug your own datasets and models into the very same one-liners,
and run `vl.hello()` anytime to see the cheat-sheet.""")

    b.write("02_animations.ipynb")


if __name__ == "__main__":
    quickstart()
    animations()
