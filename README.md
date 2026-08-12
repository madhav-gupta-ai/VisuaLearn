# visualearn

visualearn draws what a scikit-learn model is doing. Each function takes a dataset or an
estimator and returns one annotated matplotlib figure: a decision boundary with the
misclassified points circled, a learning curve with a verdict on overfitting, a confusion
matrix, a decision tree drawn as a flowchart. Three of them return an animation instead, so
you can watch a boundary form epoch by epoch. Every picture carries a caption in plain
English saying what to look for.

## How it works

Every function takes data and, where relevant, an estimator, and hands back a matplotlib
`Figure`. Unfitted estimators are fitted for you, and already-fitted ones are reused as they
are, unless the data needed projecting, in which case a clone is refitted on the projected
data. Anything with more than two features goes through PCA before it is drawn, and the
caption records that it happened, so a plot never quietly shows the first two columns
instead.

Importing the package applies a matplotlib theme to `rcParams`, which is how every figure
ends up sharing one palette. Call `vl.apply_theme()` again if you overwrite those settings
later, or read the colours out of `vl.PALETTE`.

| Stage | Function | What you see |
| --- | --- | --- |
| Data | `vl.explore(X, y)` | pairwise scatter and histogram tour, coloured by class |
| | `vl.class_balance(y)` | class counts with an imbalance warning |
| | `vl.show_split(X, y)` | which points are train and which are test |
| Models | `vl.decision_boundary(model, X, y)` | the map of the model's decisions, mistakes circled |
| | `vl.compare_boundaries({...}, X, y)` | several algorithms side by side on the same data |
| | `vl.tree_map(tree)` | the decision tree as a flowchart |
| | `vl.feature_race(model)` | feature importances or coefficients |
| | `vl.regression_view(model, X, y)` | fit and residual check-up |
| Training | `vl.watch_it_learn(model, X, y)` | animated decision boundary during training |
| | `vl.gradient_descent()` | animated descent across the loss landscape |
| | `vl.kmeans_dance(X, k)` | animated k-means iterations |
| Tuning | `vl.learning_journey(model, X, y)` | learning curve with an overfitting verdict |
| | `vl.tuning_curve(model, X, y, name, range)` | validation curve with the sweet spot starred |
| | `vl.elbow(X)` | elbow method with the bend detected automatically |
| Evaluation | `vl.report(model, X_test, y_test)` | confusion matrix and per-class precision, recall, F1 |
| | `vl.roc_race({...}, X_test, y_test)` | ROC curves overlaid |
| | `vl.tournament({...}, X, y)` | cross-validated model comparison |

`vl.compare_boundaries` on the two-moons dataset, which is what one call produces:

![Four classifiers on the same data](docs/compare_boundaries.png)

## Setup

Requires Python 3.9+.

```
git clone https://github.com/madhav-gupta-ai/visualearn
cd visualearn
pip install .
```

## Usage

```python
import visualearn as vl
from sklearn.datasets import make_moons
from sklearn.neighbors import KNeighborsClassifier

X, y = make_moons(n_samples=240, noise=0.25, random_state=0)

vl.explore(X, y)                                        # look before you model
X_train, X_test, y_train, y_test = vl.show_split(X, y)  # a train/test split you can see
vl.decision_boundary(KNeighborsClassifier(5), X, y)     # what did it learn?
```

`vl.show_split` returns the same four arrays as `train_test_split`, so it drops into an
existing workflow. `vl.hello()` prints the full list of functions.

| Option | Meaning |
| --- | --- |
| `feature_names`, `class_names` | axis and legend labels (default: `feature 0`, `class 0`, ...) |
| `random_state` | seed for splitting, shuffling and sampling (default: 0; `kmeans_dance` uses 2) |
| `cv` | fold count or scikit-learn splitter for `learning_journey`, `tuning_curve` and `tournament` (default: 5) |
| `scoring` | any scikit-learn scorer name (default: the estimator's own `score`) |
| `frames`, `fps` | length and speed of an animation (default: 24 frames at 4 fps; `kmeans_dance` runs at 2) |
| `top` | how many features `feature_race` ranks (default: 12) |
| `max_depth` | levels `tree_map` draws before it stops (default: 3) |

`watch_it_learn`, `gradient_descent` and `kmeans_dance` return a `Movie` rather than a
figure. Leave one as the last line of a notebook cell for a play, pause and scrub player, or
call `.save("clip.gif")` to write a GIF. The three below were produced by the calls shown
under them.

| `vl.watch_it_learn(mlp, X, y, frames=24)` | `vl.kmeans_dance(n_clusters=3)` |
| --- | --- |
| ![a neural network learning](docs/watch_it_learn.gif) | ![k-means iterating](docs/kmeans_dance.gif) |

![gradient descent walking downhill](docs/gradient_descent.gif)

`vl.gradient_descent(lr=0.12, steps=30)` fits a line by hand rather than through
scikit-learn: the left panel is the fit, the right is the path across the loss surface.
`watch_it_learn` animates estimators exposing `partial_fit` one epoch per frame, and re-fits
everything else on a growing slice of the data, so the boundary sharpens as examples arrive.

Two notebooks in [notebooks/](notebooks/) tour every function. The quickstart is committed
executed, so its 19 figures render on GitHub. The animations notebook is committed without
outputs, because GitHub's viewer strips the interactive players; the GIFs above come from
the same calls.

## Results

```
pip install ".[dev]"
pytest                                   # 36 tests
python scripts/build_notebooks.py        # rewrite both notebooks from source
python -m nbconvert --to notebook --execute --inplace notebooks/01_quickstart.ipynb
python scripts/make_gifs.py              # regenerate the images in docs/
```

visualearn trains nothing of its own, so the tests check that every figure renders and
labels itself truthfully. They cover all 17 public functions, both `watch_it_learn` modes,
and the two error paths: `roc_race` on a multiclass target, and `feature_race` on an
estimator with neither `feature_importances_` nor `coef_`. The rest pin down edge cases:
feature names passed as a NumPy array, a cross-validation splitter in place of a fold count,
error-style scorers such as `neg_mean_squared_error`, single-feature data, and data that has
to be projected with PCA before it can be drawn.

| Python | scikit-learn | matplotlib | numpy | Tests |
| --- | --- | --- | --- | --- |
| 3.10.11 | 1.2.2 | 3.10.6 | 1.26.4 | 36 passed |
| 3.12.0 | 1.9.1 | 3.11.2 | 2.5.5 | 36 passed |

One demo doubles as a warning about defaults. `watch_it_learn` runs `partial_fit` once per
frame, and an `MLPClassifier` at scikit-learn's default `learning_rate_init` of 0.001 sits at
50% accuracy for all 24 frames: a flat block of colour that never moves. At 0.05 the same
network climbs from 85% to 93% over those frames and the boundary bends around the two
moons. The flat clip is what 24 epochs at the default rate really produce, and it is far
easier to spot in an animation than in a final score.

## Repository layout

```
src/visualearn/  the library: data, boundaries, training, clustering, evaluation, models
tests/           tests for every public function and the edge cases above
notebooks/       a still-picture quickstart and an animations tour
scripts/         regenerate the notebooks and the images
docs/            the GIFs and the figure this README shows
```

## Acknowledgements

- [scikit-learn](https://scikit-learn.org) — the estimators, and the display classes (`DecisionBoundaryDisplay`, `ConfusionMatrixDisplay`, `RocCurveDisplay`, `plot_tree`) most of these figures are built on
- [matplotlib](https://matplotlib.org) — all the drawing, plus the `FuncAnimation` and `PillowWriter` behind `Movie`
- [NumPy](https://numpy.org) — array handling throughout
- iris, breast cancer, diabetes, two moons and blobs — the demo datasets, all bundled with scikit-learn, so nothing needs downloading

## License

[MIT](LICENSE) © 2026 Madhav Gupta
