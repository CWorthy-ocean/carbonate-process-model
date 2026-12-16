"""Movies of a ParticleColumn run (needs matplotlib).

    rec = Recorder(col)                       # col: ParticleColumn
    rec.snapshot(t, state, series={"co2_uptake": u}, alk=..., ph=..., omega_calcite=...)
    rec.mark_dose(t, "brucite", layer, moles)
    h = rec.history()                         # h.save("run.npz"); History.load("run.npz")
    draw_column_frame(h, frame)               # one still
    render_column_movie(h, "run.gif")         # the whole run (or "run.mp4")

history.py      Recorder and History: the frames of a run, independent of drawing
column_view.py  the water-column view: pH and omega, the column coloured by ALK with
                its particles, particulate mineral per layer, CO2 uptake and ALK over time
"""

from .column_view import draw_column_frame, render_column_movie
from .history import History, Recorder

__all__ = ["History", "Recorder", "draw_column_frame", "render_column_movie"]
