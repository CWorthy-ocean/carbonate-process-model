"""The exception the model raises when a computation fails.

Bad arguments (sizes, layer thicknesses, chemistry, namelist entries) raise
ValueError instead.

Fortran counterpart: the SS_ERR_* codes in ss_constants.F90 (same numbers).
"""


class ParticleError(RuntimeError):
    """The model could not do what was asked; `code` says what failed."""

    UNINITIALIZED = 1  # bins not set up
    GRID = 2  # grid has no layers
    ENV = 3  # chemistry does not match the grid
    SPECTRUM = 5  # no power law fits (N, M)
    STEP = 6  # a substep could not keep N and M finite and non-negative

    MESSAGES = {
        UNINITIALIZED: "not initialized",
        GRID: "bad grid",
        ENV: "bad chemistry",
        SPECTRUM: "spectrum fit failed",
        STEP: "a substep could not keep N and M non-negative",
    }

    def __init__(self, code, detail=""):
        self.code = code
        self.detail = detail
        msg = self.MESSAGES.get(code, f"error {code}")
        super().__init__(f"{msg}{': ' + detail if detail else ''}")
