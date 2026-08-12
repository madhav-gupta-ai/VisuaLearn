"""Exercise every public visualearn function headlessly.

These are smoke tests: they assert that each function runs end to end and
returns the right kind of object. Checking that a picture is *correct* is a
job for human eyes on the demo notebooks.
"""
import matplotlib
matplotlib.use("Agg")

import matplotlib.pyplot as plt
import numpy as np
import pytest

from matplotlib.figure import Figure
from sklearn.datasets import (load_breast_cancer, load_diabetes, load_iris,
                              make_blobs, make_moons)
from sklearn.ensemble import RandomForestClassifier
from sklearn.linear_model import LinearRegression, LogisticRegression
from sklearn.neighbors import KNeighborsClassifier
from sklearn.neural_network import MLPClassifier
from sklearn.svm import SVC
from sklearn.tree import DecisionTreeClassifier

import visualearn as vl


@pytest.fixture(autouse=True)
def close_figures():
    """Never leak figures between tests."""
    yield
    plt.close("all")


@pytest.fixture(scope="module")
def iris():
    data = load_iris()
    return data, data.data, data.target


@pytest.fixture(scope="module")
def moons():
    return make_moons(n_samples=240, noise=0.25, random_state=0)


@pytest.fixture(scope="module")
def split(moons):
    X, y = moons
    return vl.show_split(X, y)


# --- data -----------------------------------------------------------------
def test_explore(iris):
    data, X, y = iris
    assert isinstance(vl.explore(X, y, data.feature_names, data.target_names),
                      Figure)


def test_class_balance(iris):
    data, _, y = iris
    assert isinstance(vl.class_balance(y, list(data.target_names)), Figure)


def test_show_split(moons):
    X, y = moons
    X_tr, X_te, y_tr, y_te = vl.show_split(X, y)
    assert len(X_tr) + len(X_te) == len(X)
    assert len(y_tr) + len(y_te) == len(y)


# --- boundaries -----------------------------------------------------------
def test_decision_boundary_2d(moons):
    X, y = moons
    assert isinstance(vl.decision_boundary(KNeighborsClassifier(5), X, y),
                      Figure)


def test_decision_boundary_projects_with_pca(iris):
    _, X, y = iris
    assert isinstance(
        vl.decision_boundary(LogisticRegression(max_iter=500), X, y), Figure)


def test_compare_boundaries(moons):
    X, y = moons
    fig = vl.compare_boundaries({
        "Logistic Regression": LogisticRegression(),
        "Decision Tree": DecisionTreeClassifier(max_depth=4, random_state=0),
        "k-NN (k=5)": KNeighborsClassifier(5),
    }, X, y)
    assert isinstance(fig, Figure)


def test_watch_it_learn_partial_fit(moons):
    X, y = moons
    movie = vl.watch_it_learn(
        MLPClassifier(hidden_layer_sizes=(16,), random_state=1), X, y, frames=6)
    html = movie._repr_html_()
    assert "<script" in html or "animation" in html.lower()


def test_watch_it_learn_growing_data(moons):
    X, y = moons
    movie = vl.watch_it_learn(
        DecisionTreeClassifier(max_depth=5, random_state=0), X, y, frames=5)
    assert len(movie._repr_html_()) > 1000


# --- training -------------------------------------------------------------
def test_learning_journey(iris):
    _, X, y = iris
    assert isinstance(
        vl.learning_journey(DecisionTreeClassifier(random_state=0), X, y),
        Figure)


def test_tuning_curve(iris):
    _, X, y = iris
    fig = vl.tuning_curve(DecisionTreeClassifier(random_state=0), X, y,
                          "max_depth", range(1, 11))
    assert isinstance(fig, Figure)


def test_tuning_curve_log_scale(moons):
    X, y = moons
    fig = vl.tuning_curve(SVC(), X, y, "C", np.logspace(-3, 3, 7))
    assert fig.axes[0].get_xscale() == "log"


def test_gradient_descent():
    assert len(vl.gradient_descent(steps=8)._repr_html_()) > 1000


# --- clustering -----------------------------------------------------------
def test_kmeans_dance():
    assert len(vl.kmeans_dance(n_clusters=3, max_iter=6)._repr_html_()) > 1000


def test_elbow_finds_the_bend():
    X, _ = make_blobs(n_samples=300, centers=4, random_state=7)
    assert isinstance(vl.elbow(X, range(1, 9)), Figure)


# --- evaluation -----------------------------------------------------------
def test_report(split):
    X_tr, X_te, y_tr, y_te = split
    model = RandomForestClassifier(random_state=0).fit(X_tr, y_tr)
    assert isinstance(vl.report(model, X_te, y_te), Figure)


def test_roc_race(split):
    X_tr, X_te, y_tr, y_te = split
    models = {"Logistic": LogisticRegression().fit(X_tr, y_tr),
              "Forest": RandomForestClassifier(random_state=0).fit(X_tr, y_tr)}
    assert isinstance(vl.roc_race(models, X_te, y_te), Figure)


def test_roc_race_rejects_multiclass(iris):
    data, X, y = iris
    model = LogisticRegression(max_iter=500).fit(X, y)
    with pytest.raises(ValueError, match="binary"):
        vl.roc_race({"Logistic": model}, X, y)


def test_tournament(moons):
    X, y = moons
    fig = vl.tournament({"Logistic": LogisticRegression(max_iter=500),
                         "Tree": DecisionTreeClassifier(random_state=0),
                         "k-NN": KNeighborsClassifier(5)}, X, y)
    assert isinstance(fig, Figure)


# --- models ---------------------------------------------------------------
def test_tree_map(iris):
    data, X, y = iris
    tree = DecisionTreeClassifier(max_depth=4, random_state=0).fit(X, y)
    fig = vl.tree_map(tree, feature_names=data.feature_names,
                      class_names=list(data.target_names))
    assert isinstance(fig, Figure)


def test_feature_race_importances(split):
    X_tr, _, y_tr, _ = split
    model = RandomForestClassifier(random_state=0).fit(X_tr, y_tr)
    assert isinstance(vl.feature_race(model), Figure)


def test_feature_race_coefficients(split):
    X_tr, _, y_tr, _ = split
    assert isinstance(vl.feature_race(LogisticRegression().fit(X_tr, y_tr)),
                      Figure)


def test_feature_race_rejects_unsupported_model(split):
    X_tr, _, y_tr, _ = split
    with pytest.raises(ValueError, match="neither"):
        vl.feature_race(KNeighborsClassifier(5).fit(X_tr, y_tr))


def test_regression_view_single_feature():
    rng = np.random.RandomState(0)
    X = rng.uniform(-3, 3, 80).reshape(-1, 1)
    y = np.sin(X).ravel() + rng.normal(0, 0.2, 80)
    assert isinstance(vl.regression_view(LinearRegression(), X, y), Figure)


def test_regression_view_many_features():
    data = load_diabetes()
    fig = vl.regression_view(LinearRegression(), data.data, data.target,
                             data.feature_names)
    assert isinstance(fig, Figure)


# --- package surface ------------------------------------------------------
def test_every_export_exists():
    missing = [name for name in vl.__all__ if not hasattr(vl, name)]
    assert not missing


def test_hello_prints_the_cheatsheet(capsys):
    vl.hello()
    assert "visualearn" in capsys.readouterr().out


# --- regressions ----------------------------------------------------------
def _caption(fig):
    return fig._supxlabel.get_text() if fig._supxlabel else ""


def test_feature_names_may_be_an_array():
    """load_breast_cancer().feature_names is an ndarray, not a list."""
    cancer = load_breast_cancer()
    X, y, names = cancer.data[:, :2], cancer.target, cancer.feature_names[:2]
    fig = vl.decision_boundary(LogisticRegression(max_iter=3000), X, y,
                               feature_names=names)
    assert fig.axes[0].get_xlabel() == names[0]
    vl.watch_it_learn(DecisionTreeClassifier(random_state=0), X, y,
                      frames=3, feature_names=names)
    fig = vl.regression_view(LinearRegression(), X[:, :1], y,
                             feature_names=names)
    assert fig.axes[0].get_xlabel() == names[0]


def test_projected_axes_are_labelled_as_pca(iris):
    data, X, y = iris
    fig = vl.decision_boundary(LogisticRegression(max_iter=500), X, y,
                               feature_names=data.feature_names)
    assert fig.axes[0].get_xlabel() == "PCA component 1"


def test_watch_it_learn_says_it_projected(iris):
    _, X, y = iris
    movie = vl.watch_it_learn(LogisticRegression(max_iter=500), X, y, frames=3)
    assert "PCA" in _caption(movie.fig)


def test_tournament_accepts_a_cv_splitter(moons):
    from sklearn.model_selection import KFold
    X, y = moons
    fig = vl.tournament({"Tree": DecisionTreeClassifier(random_state=0)}, X, y,
                        cv=KFold(4, shuffle=True, random_state=0))
    assert "4-fold" in fig.axes[0].get_title()


def test_tournament_handles_negative_scores(moons):
    X, y = moons
    fig = vl.tournament({"Linear": LinearRegression()}, X, y,
                        scoring="neg_mean_squared_error")
    assert fig.axes[0].get_xlim()[0] < 0


def test_kmeans_dance_only_claims_convergence_when_true():
    movie = vl.kmeans_dance(n_clusters=3, max_iter=1)
    movie.anim._func(1)                     # draw the last frame
    assert "stopped at max_iter" in movie.fig.axes[0].get_title()


def test_kmeans_dance_projects_high_dimensional_data():
    X, _ = make_blobs(n_samples=150, n_features=4, centers=3, random_state=0)
    movie = vl.kmeans_dance(X, 3, max_iter=3)
    movie.anim._func(1)
    assert movie.fig.axes[0].get_xlabel() == "PCA component 1"
    assert "PCA" in _caption(movie.fig)


def test_show_split_single_feature(iris):
    _, X, y = iris
    X_tr, X_te, _, _ = vl.show_split(X[:, :1], y)
    assert len(X_tr) + len(X_te) == len(X)


def test_learning_journey_neutral_verdict_for_unbounded_scores():
    data = load_diabetes()
    fig = vl.learning_journey(LinearRegression(), data.data, data.target,
                              scoring="neg_mean_squared_error")
    assert "wide gap" in _caption(fig)


def test_real_dataset_end_to_end():
    """The breast-cancer path the demo notebook walks, in one test."""
    cancer = load_breast_cancer()
    X_tr, X_te, y_tr, y_te = vl.show_split(cancer.data, cancer.target)
    forest = RandomForestClassifier(random_state=0).fit(X_tr, y_tr)
    assert (forest.predict(X_te) == y_te).mean() > 0.9
    assert isinstance(vl.report(forest, X_te, y_te,
                                class_names=list(cancer.target_names)), Figure)
