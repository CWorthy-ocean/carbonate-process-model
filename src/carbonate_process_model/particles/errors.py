"""The exception the particles model raises when a step fails.

Bad arguments (sizes, layer thicknesses, chemistry) raise ValueError instead.

Fortran counterpart: the SS_ERR_* codes in ss_constants.F90.
"""


class ParticleError(RuntimeError):
    """A step could not keep N and M finite and non-negative."""
