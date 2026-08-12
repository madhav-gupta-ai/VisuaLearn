"""Helper that makes matplotlib animations display nicely in Jupyter."""

import matplotlib.pyplot as plt


class Movie:
    """Wraps a :class:`matplotlib.animation.FuncAnimation` so that simply
    evaluating it in a notebook cell shows an interactive player
    (play / pause / scrub), and ``.save("file.gif")`` exports it.
    """

    def __init__(self, anim, fig, fps=5):
        self.anim = anim
        self.fig = fig
        self.fps = fps
        self._html = None
        # Stop the static figure from also being displayed by the
        # notebook's inline backend.
        plt.close(fig)

    def _repr_html_(self):
        if self._html is None:
            self._html = self.anim.to_jshtml(fps=self.fps, default_mode="once")
        return self._html

    def save(self, path, fps=None):
        """Save the animation as a GIF (requires pillow, ships with matplotlib)."""
        from matplotlib.animation import PillowWriter

        self.anim.save(path, writer=PillowWriter(fps=fps or self.fps))
        return path
