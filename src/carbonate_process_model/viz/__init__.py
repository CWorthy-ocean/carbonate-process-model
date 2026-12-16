"""Movies of a water-column run with particles (needs matplotlib).

    ds = CarbonateColumnModel(..., particles=...).run(...)
    h = History.from_dataset(ds)
    draw_column_frame(h, frame)               # one still
    render_column_movie(h, "run.gif")         # the whole run (or "run.mp4")

history.py      History: the frames of a run, independent of drawing
column_view.py  the water-column view: pH and omega, the column coloured by ALK with
                its particles, particulate mineral per layer, CO2 uptake and ALK over time
"""

from .column_view import draw_column_frame, render_column_movie
from .history import History

__all__ = ["History", "draw_column_frame", "render_column_movie"]
