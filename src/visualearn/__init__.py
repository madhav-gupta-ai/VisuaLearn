"""visualearn - see what your scikit-learn models are thinking.

A teaching companion for scikit-learn: one-line, colourful, animated
visualisations of data, training, and evaluation.

Quick tour
----------
>>> import visualearn as vl
>>> vl.explore(X, y)                  # pairwise look at the data
>>> vl.class_balance(y)               # are the classes balanced?
>>> vl.show_split(X, y)               # visual train/test split
>>> vl.decision_boundary(model, X, y) # what did the model learn?
>>> vl.compare_boundaries({...}, X, y)
>>> vl.watch_it_learn(model, X, y)    # animated training
>>> vl.gradient_descent()             # animated optimisation lesson
>>> vl.kmeans_dance(X, 3)             # animated clustering
>>> vl.elbow(X)                       # choosing k
>>> vl.learning_journey(model, X, y)  # over/underfitting diagnosis
>>> vl.tuning_curve(model, X, y, "max_depth", range(1, 15))
>>> vl.report(model, X_test, y_test)  # confusion matrix + scores
>>> vl.roc_race({...}, X_test, y_test)
>>> vl.tournament({...}, X, y)        # cross-validated comparison
>>> vl.tree_map(tree_model)           # inside a decision tree
>>> vl.feature_race(model)            # feature importances
>>> vl.regression_view(model, X, y)   # regression check-up
"""

from ._style import apply_theme, PALETTE
from .data import explore, class_balance, show_split
from .boundaries import decision_boundary, compare_boundaries, watch_it_learn
from .training import learning_journey, tuning_curve, gradient_descent
from .clustering import kmeans_dance, elbow
from .evaluation import report, roc_race, tournament
from .models import tree_map, feature_race, regression_view

__version__ = "0.1.0"

__all__ = [
    "explore", "class_balance", "show_split",
    "decision_boundary", "compare_boundaries", "watch_it_learn",
    "learning_journey", "tuning_curve", "gradient_descent",
    "kmeans_dance", "elbow",
    "report", "roc_race", "tournament",
    "tree_map", "feature_race", "regression_view",
    "apply_theme", "PALETTE", "hello",
]

# Make every plot look good the moment the library is imported.
apply_theme()


def hello():
    """Print a cheat-sheet of everything visualearn can do."""
    print(__doc__)
