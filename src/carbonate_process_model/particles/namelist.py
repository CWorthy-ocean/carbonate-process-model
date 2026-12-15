"""Read a run from a namelist and profile files; write the state to a text file.

read_input parses the &sspec namelist (parameters, size bins, and the
names of the layer-thickness and chemistry files) and returns the Params,
Grid, Env and Bins for solve_column. write_state writes N, M and the fitted
spectrum per layer and bin. Used by the scripts in scripts/.

Fortran counterpart: ss_io.F90.
"""

import re

import numpy as np

from . import constants as C
from .solver import init_bins, setup_env
from .types import Bins, Env, Grid, Params, build_vertical_grid

# Namelist name -> Params attribute, for parameters copied straight across.
_PARAM_KEYS = {
    "alpha": "alpha", "cm": "cm", "r0": "r0", "dt": "dt", "n_steps": "n_steps",
    "beta_init": "beta_init", "n0_init": "n0_init",
    "rho_p": "rho_p", "rho_w": "rho_w", "cw": "cw",
    "k_diss": "k_diss", "allow_growth": "allow_growth",
    "eps_turb": "eps_turb", "mu_w": "mu_w", "t_kelvin": "T_kelvin",
    "b0_frag": "b0_frag", "xi_frag": "xi_frag", "rstar_frag": "rstar_frag",
    "alpha_stick": "alpha_stick",
    "nuc_law": "nuc_law", "j0_nuc": "J0_nuc", "gamma_nuc": "gamma_nuc",
    "b_cnt": "B_cnt", "r_nuc": "r_nuc",
}
_REAL = {"r_min", "r_max", "alpha", "cm", "r0", "dt", "beta_init", "n0_init",
         "rho_p", "rho_w", "cw", "k_diss", "eps_turb", "mu_w",
         "t_kelvin", "b0_frag", "xi_frag", "rstar_frag", "alpha_stick",
         "j0_nuc", "gamma_nuc", "b_cnt", "r_nuc"}
_INT = {"n_bins", "n_steps", "nuc_law"}
_LOGICAL = {"allow_growth"}
_STR = {"dz_file", "chem_file"}


def _fortran_logical(text):
    t = text.strip().lower().strip(".")
    if t in ("t", "true"):
        return True
    if t in ("f", "false"):
        return False
    raise ValueError("bad logical " + text)


def _fortran_real(text):
    return float(text.strip().lower().replace("d", "e"))


def _strip_comment(line):
    out, quote = [], None
    for ch in line:
        if quote:
            if ch == quote:
                quote = None
        elif ch in "'\"":
            quote = ch
        elif ch == "!":
            break
        out.append(ch)
    return "".join(out)


def read_namelist(path, group="sspec"):
    """Parse a simple Fortran namelist group into {lower-case name: value}.

    Raises FileNotFoundError if path is missing and ValueError for anything
    a Fortran namelist read would reject (missing group, unknown variable, bad
    value), naming the file.
    """
    try:
        fh = open(path)
    except FileNotFoundError:
        raise FileNotFoundError(f"namelist file {path!r} not found") from None
    with fh:
        text = "\n".join(_strip_comment(l) for l in fh)
    m = re.search(r"[&$]" + group + r"\b", text, re.IGNORECASE)
    if not m:
        raise ValueError(f"{path}: namelist group &{group} not found")
    # Group ends at the first '/' outside a quoted string
    quote, end = None, None
    for pos in range(m.end(), len(text)):
        ch = text[pos]
        if quote:
            if ch == quote:
                quote = None
        elif ch in "'\"":
            quote = ch
        elif ch == "/":
            end = pos
            break
    if end is None:
        raise ValueError(f"{path}: namelist group &{group} has no closing '/'")
    body = text[m.end():end]
    values = {}
    pattern = re.compile(r"(\w+)\s*=\s*('[^']*'|\"[^\"]*\"|[^,\s]+)")
    for name, raw in pattern.findall(body):
        key = name.lower()
        try:
            if key in _STR:
                values[key] = raw.strip("'\"")
            elif key in _INT:
                values[key] = int(raw)
            elif key in _REAL:
                values[key] = _fortran_real(raw)
            elif key in _LOGICAL:
                values[key] = _fortran_logical(raw)
            else:
                raise ValueError("unknown namelist variable")
        except ValueError as e:
            raise ValueError(f"{path}: {name} = {raw}: {e}") from None
    return values


def _data_lines(path, what):
    try:
        fh = open(path)
    except FileNotFoundError:
        raise FileNotFoundError(f"{what} {path!r} not found") from None
    with fh:
        for line in fh:
            line = line.rstrip("\n")
            if len(line.rstrip()) == 0:
                continue
            if line[0] in "#!":
                continue
            yield line


def _list_values(line, n):
    """First n list-directed real values on a line, or None if unreadable."""
    toks = [t for t in re.split(r"[\s,]+", line.strip()) if t]
    if len(toks) < n:
        return None
    try:
        return [_fortran_real(t) for t in toks[:n]]
    except ValueError:
        return None


def read_input(infile):
    """Read a run: returns (params, grid, env, bins).

    Raises FileNotFoundError naming the missing file (namelist, dz_file or
    chem_file) and ValueError saying what is wrong with its contents.
    """
    params = Params()
    grid, env, bins = Grid(), Env(), Bins()

    nml = {"r_min": C.r_min_default, "r_max": C.r_max_default, "n_bins": C.n_bins_default,
           "dz_file": "input/dz.txt", "chem_file": "input/chem.txt"}
    given = read_namelist(infile)
    nml.update(given)

    for key, attr in _PARAM_KEYS.items():
        if key in given:
            setattr(params, attr, given[key])
    # A particle density without an explicit cm sets the sphere mass law.
    if "rho_p" in given and "cm" not in given:
        params.cm = C.geometric_cm(params.rho_p)
    params.vm = C.mw_brucite / params.rho_p
    # Stokes prefactor (2/9) g / mu: follows mu_w unless cw is given.
    if "mu_w" in given and "cw" not in given:
        params.cw = (2.0 / 9.0) * C.grav_si * 1.0e-12 / params.mu_w

    try:
        init_bins(bins, nml["r_min"], nml["r_max"], nml["n_bins"])
    except ValueError as e:
        raise ValueError(f"{infile}: {e}") from None

    # Layer thicknesses: first value on each data line, positive only
    dz_file = nml["dz_file"]
    dz = []
    for line in _data_lines(dz_file, "dz_file"):
        v = _list_values(line, 1)
        if v is not None and v[0] > 0.0:
            dz.append(v[0])
    if len(dz) < 1:
        raise ValueError(f"dz_file {dz_file!r}: no positive layer thicknesses")

    grid.n_layers = len(dz)
    grid.dz = np.array(dz, dtype=np.float64)
    build_vertical_grid(grid)
    n_layers = grid.n_layers

    # Chemistry: z_mid  mg  temp_C  salinity  pH
    chem_file = nml["chem_file"]
    rows = []
    for line in _data_lines(chem_file, "chem_file"):
        v = _list_values(line, 5)
        if v is None:
            continue
        rows.append(v)
        if len(rows) > n_layers:
            break
    if len(rows) < n_layers:
        raise ValueError(f"chem_file {chem_file!r}: {len(rows)} rows of "
                         f"(z, Mg, T, S, pH) for {n_layers} layers in {dz_file!r}")
    rows = rows[:n_layers]

    mg = [r[1] for r in rows]
    temp_c = [r[2] for r in rows]
    salt = [r[3] for r in rows]
    ph = [r[4] for r in rows]
    setup_env(env, n_layers, mg, temp_c, salt, ph)
    return params, grid, env, bins


def write_state(outfile, grid, bins, state):
    """Write one row per (layer, bin): N, M and the fitted spectrum (1-based k and bin)."""
    with open(outfile, "w") as fh:
        fh.write("# k  z_mid(m)  bin  r(um)  N(#/m3)  M(g/m3)  n0  beta  n(r)\n")
        for k in range(state.n_layers):
            for i in range(state.n_bins):
                vals = (bins.r[i], state.N[k, i], state.M[k, i], state.n0[k, i],
                        state.beta[k, i], state.nr[k, i])
                fh.write(f"{k + 1:5d} {grid.z_mid[k]:14.6E} {i + 1:4d} " +
                         " ".join(f"{v:14.6E}" for v in vals) + "\n")
