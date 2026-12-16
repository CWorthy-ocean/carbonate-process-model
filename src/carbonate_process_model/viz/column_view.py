"""A water-column view of a run: the column coloured by alkalinity, with its particles.

    fig = draw_column_frame(history, frame)          # one still
    fig.savefig("frame.png")

Layout: the CO2 uptake strip on top, three panels sharing the depth axis, left to
right, then the alkalinity panel below.
  1. pH per layer, with each mineral's saturation state omega (log scale);
  2. the water column, coloured by the change in ALK since the start, with
     every particle class drawn as a dot at its depth and radius (x-axis,
     log scale), dot area growing with the log of the mineral it holds
     (DOT_DECADES below the run's largest to the largest), colour by mineral;
  3. particulate mineral per layer (mmol/m^3), one line per mineral;
     Panels 1 and 3 keep the first frame's profiles as wide, faint lines;
     under it, if recorded: the total of each mineral that has sunk out of the
     bottom so far (mol/m^2), on a scale of the most solid the run ever held;
  4. on top, if recorded: the cumulative CO2 uptake (mmol/m^2);
  5. below: the change in the column's ALK since the start (mol/m^2), with each
     dose as a bar (mol of mineral per m^2). Both mark the current time.
The profiles read from History.profiles: "alk", "ph", "omega_<mineral>" and
"kz" (for the mixed-layer line, without the series "mixed_layer_depth"); series "co2_uptake" and
"sunk_<mineral>". Each is optional.
"""

import numpy as np


# Okabe-Ito colours: distinguishable with the common colour-vision deficiencies.
MINERAL_COLORS = {"brucite": "#E8403A", "calcite": "#CC79A7", "aragonite": "#F0E442"}  # red, purple, yellow
_OTHER_COLORS = ["#009E73", "#56B4E9", "#D55E00", "#0072B2"]
UPTAKE_COLOR = "#0072B2"  # blue: the CO2 uptake line
PH_COLOR = "#000000"  # black
ALK_COLOR = "#1d8bb5"  # the middle of the water colour scale
FIGSIZE = (11, 9.5)  # inches
SHADOW = dict(alpha=0.3, lw=3.5, zorder=1)  # the initial profiles, behind the current ones


def _color(name, i):
    """A mineral's colour (by name, so e.g. "brucite_dosed" is brucite's)."""
    for key, c in MINERAL_COLORS.items():
        if name.startswith(key):
            return c
    return _OTHER_COLORS[i % len(_OTHER_COLORS)]


def _fmt_time(t):
    d, rem = divmod(t, 86400.0)
    return f"day {int(d)}  {rem / 3600.0:04.1f} h"


# Ambient water dark blue, enhanced alkalinity brighter: brightness rises
# steadily, so the scale reads correctly without colour vision.
WATER_COLORS = ["#08214a", "#0b4f8a", "#1d8bb5", "#4fc1c4", "#b8ecd7"]


def _water_cmap():
    from matplotlib.colors import LinearSegmentedColormap
    return LinearSegmentedColormap.from_list("water_alk", WATER_COLORS)


def mixed_layer_depth(h, frame):
    """The mixed-layer depth (m) at `frame`; None where it spans the whole column."""
    mld = float(h.series["mixed_layer_depth"][frame])
    return mld if mld < float(np.sum(h.dz)) else None


DOT_DECADES = 4  # dots show cells down to 10^-4 of the run's largest
PART_FLOOR = 0.01  # mmol/m^3, the least the particulate panel shows
DOT_MAX_AREA = 300.0  # pt^2, the largest cell over the run


def _dot_areas(c, c_max):
    """Dot area for concentrations `c` (mmol/m^3): grows with log10(c) from 0 at
    c_max / 10^DOT_DECADES to DOT_MAX_AREA at c_max, so both a dense dose and a
    trace mineral are visible."""
    with np.errstate(divide="ignore"):
        frac = (np.log10(np.maximum(c, 1e-300) / c_max) + DOT_DECADES) / DOT_DECADES
    return DOT_MAX_AREA * np.clip(frac, 0.0, 1.0) ** 1.5


def draw_column_frame(h, frame, *, fig=None, title=None):
    """Draw frame `frame` of History `h`; returns the figure."""
    import matplotlib.pyplot as plt
    from matplotlib import gridspec, patheffects
    from matplotlib.ticker import LogLocator, NullFormatter

    z_iface = np.concatenate([[0.0], np.cumsum(h.dz)])
    zmax = float(z_iface[-1])
    r_edges = h.r_edges
    r_mid = np.sqrt(r_edges[:-1] * r_edges[1:])
    mol_bin = h.M / h.molar_mass[None, :, None, None] * 1e3  # (nf, n_min, n_layers, n_bins) mmol/m^3
    mol = mol_bin.sum(axis=-1)
    alk = h.profiles.get("alk")
    dalk = alk - alk[0] if alk is not None else np.zeros((len(h.t), len(h.z)))
    ph = h.profiles.get("ph")
    omegas = {m: h.profiles[f"omega_{m}"] for m in h.minerals if f"omega_{m}" in h.profiles}
    mld = mixed_layer_depth(h, frame)

    if fig is None:
        fig = plt.figure(figsize=FIGSIZE)
    # Three bands, each placed on its own so their axis labels do not collide
    uptake = h.series.get("co2_uptake")
    if uptake is not None:
        ax_up = fig.add_axes([0.08, 0.835, 0.84, 0.075])
    gs = gridspec.GridSpec(2, 3, figure=fig, width_ratios=[1.5, 2.6, 1.5], height_ratios=[1, 0.035],
                           left=0.08, right=0.92, top=0.725 if uptake is not None else 0.85, bottom=0.275,
                           wspace=0.12, hspace=0.36)
    ax_alk = fig.add_axes([0.08, 0.06, 0.84, 0.135])
    ax_ph = fig.add_subplot(gs[0, 0])
    ax_col = fig.add_subplot(gs[0, 1], sharey=ax_ph)
    ax_part = fig.add_subplot(gs[0, 2], sharey=ax_ph)
    ax_cb = fig.add_subplot(gs[1, 1])

    # 1. pH (bottom axis) and saturation states (top axis, log)
    if ph is not None:
        ax_ph.plot(ph[0], h.z, color=PH_COLOR, **SHADOW)
        ax_ph.plot(ph[frame], h.z, color=PH_COLOR, lw=2, label="pH")
        lo, hi = float(ph.min()), float(ph.max())
        pad = 0.05 * max(hi - lo, 1e-3)
        ax_ph.set_xlim(lo - pad, hi + pad)
    ax_ph.set_xlabel("pH (solid)", color=PH_COLOR)
    ax_ph.set_ylabel("depth (m)")
    ax_ph.set_ylim(zmax, 0.0)
    ax_ph.grid(alpha=0.25)
    if omegas:
        ax_om = ax_ph.twiny()
        for i, (name, om) in enumerate(omegas.items()):
            ax_om.plot(om[0], h.z, color=_color(name, i), **SHADOW)
            ax_om.plot(om[frame], h.z, color=_color(name, i), lw=1.6, ls="--", label=f"Ω {name}")
        ax_om.axvline(1.0, color="0.4", lw=0.8, ls=":")
        ax_om.set_xscale("log")
        all_om = np.concatenate([o.ravel() for o in omegas.values()])
        om_lo, om_hi = max(float(all_om.min()), 1e-6) / 2, max(float(all_om.max()), 1.0) * 2  # so that 1 shows
        ax_om.set_xlim(om_lo, om_hi)
        if om_hi / om_lo < 100.0:  # too few decades to label alone: 1, 2, 5, 10, ...
            ax_om.xaxis.set_major_locator(LogLocator(subs=(1.0, 2.0, 5.0)))
            ax_om.xaxis.set_major_formatter("{x:g}")
        ax_om.xaxis.set_minor_formatter(NullFormatter())  # minor labels collide
        ax_om.set_xlabel("saturation state Ω (dashed; dotted line Ω = 1)")
        ax_om.legend(loc="lower left", fontsize=8, frameon=True, framealpha=0.85)

    # 2. the water column: ALK as the colour field, particles as dots
    vmax = max(float(dalk.max()), 1e-9)
    mesh = ax_col.pcolormesh([r_edges[0], r_edges[-1]], z_iface, dalk[frame][:, None], cmap=_water_cmap(),
                             vmin=0.0, vmax=vmax, shading="flat")
    c_max = max(float(mol_bin.max()), 1e-30)  # the run's largest cell, any mineral
    c = mol_bin[frame]  # (n_min, n_layers, n_bins)
    i, k, b = np.nonzero(c > c_max * 10.0 ** -DOT_DECADES)
    top = np.argsort(-c[i, k, b], kind="stable")  # the largest first, so that no mineral's dots hide a smaller one's
    i, k, b = i[top], k[top], b[top]
    if i.size:
        ax_col.scatter(r_mid[b], h.z[k], s=_dot_areas(c[i, k, b], c_max), alpha=0.85, edgecolors="white",
                       linewidths=0.4, zorder=3, color=np.array([_color(name, m) for m, name in enumerate(h.minerals)])[i])
    if mld is not None:
        ax_col.axhline(mld, color="white", lw=1.2, ls="--", zorder=4)
        ax_col.text(r_edges[-1] / 1.15, mld, f"mixed layer {mld:.0f} m", color="white", fontsize=8,
                    ha="right", va="bottom", zorder=4,
                    path_effects=[patheffects.withStroke(linewidth=2, foreground=WATER_COLORS[0])])
    ax_col.set_xscale("log")
    ax_col.set_xlim(r_edges[0], r_edges[-1])
    ax_col.set_xlabel("particle radius (µm)")
    ax_col.tick_params(labelleft=False)
    cb = fig.colorbar(mesh, cax=ax_cb, orientation="horizontal")
    cb.set_label("ΔALK since the start (mmol/m³)", fontsize=9)

    # 3. particulate mineral per layer, one line per mineral (log: trace minerals show)
    # Floor: PART_FLOOR, or the smallest dot if that is less, so that amounts far
    # too small to have a dot do not look like real ones here.
    floor = min(PART_FLOOR, c_max * 10.0 ** -DOT_DECADES)
    ax_part.set_xscale("log")
    for i, name in enumerate(h.minerals):
        ax_part.plot(mol[0, i], h.z, color=_color(name, i), **SHADOW)
        ax_part.plot(mol[frame, i], h.z, color=_color(name, i), lw=2, label=name)
    ax_part.set_xlim(floor, max(float(mol.max()), 10 * floor) * 2)
    ax_part.set_xlabel("particulate mineral (mmol/m³)")
    ax_part.tick_params(labelleft=False)
    ax_part.grid(alpha=0.25)
    ax_part.legend(loc="lower right", fontsize=8, frameon=True, framealpha=0.85)
    if mld is not None:
        for ax in (ax_ph, ax_part):
            ax.axhline(mld, color="0.5", lw=0.8, ls="--")

    # under 3: what has sunk out of the bottom so far, one bar per mineral
    sunk = {m: h.series[f"sunk_{m}"] for m in h.minerals if f"sunk_{m}" in h.series}
    if sunk:
        box = ax_part.get_position()
        ax_sunk = fig.add_axes([box.x0, 0.244, box.width, 0.05])
        held = (mol * h.dz[None, None, :]).sum(axis=-1) / 1e3  # (nf, n_min) mol/m^2 in the column
        most = max(float((held[:, h.minerals.index(m)] + s).max()) for m, s in sunk.items())
        for i, (name, s) in enumerate(sunk.items()):
            ax_sunk.barh(i, s[frame], height=0.7, color=_color(name, h.minerals.index(name)))
            total = float(s[frame])
            amount = ("0" if total < 1e-6 else "<0.001" if total < 1e-3 else f"{total:.2g}" if total < 1.0
                      else f"{total:.1f}")
            ax_sunk.text(1.03, i, f"{name.split('_')[0]}\n{amount}", transform=ax_sunk.get_yaxis_transform(), fontsize=7.5,
                         va="center", linespacing=0.95)
        ax_sunk.set_xlim(0.0, most or 1.0)
        ax_sunk.set_ylim(len(sunk) - 0.5, -0.5)
        ax_sunk.set_yticks([])
        ax_sunk.tick_params(labelsize=8)
        ax_sunk.set_xlabel("total sunk out of the bottom (mol/m²)", fontsize=9)
        ax_sunk.grid(alpha=0.25, axis="x")
        ax_sunk.set_axisbelow(True)

    days = h.t / 86400.0

    # 4. top strip: cumulative air-sea CO2 uptake, solid up to the current time
    if uptake is not None:
        ax_up.plot(days, uptake, color="0.6", lw=1, ls=":")
        ax_up.plot(days[:frame + 1], uptake[:frame + 1], color=UPTAKE_COLOR, lw=1.8)
        ax_up.axvline(days[frame], color="black", lw=1.2)
        ax_up.set_xlim(days[0], days[-1])
        ax_up.set_ylim(min(0.0, float(uptake.min())), max(float(uptake.max()), 1e-9) * 1.15)
        ax_up.set_ylabel("CO₂ uptake\n(mmol/m²)", fontsize=8)
        ax_up.set_xlabel("time (days)", fontsize=9)
        ax_up.tick_params(labelsize=8)
        ax_up.grid(alpha=0.25)
        ax_up.spines[["top", "right"]].set_visible(False)

    # 5. bottom panel: change in the column's ALK inventory, with each dose a bar
    #    as tall as the mineral it added; both per m^2 of column
    column_dalk = (dalk * h.dz).sum(axis=1) / 1e3  # mol/m^2
    width = (float(days[-1] - days[0]) or 1.0) / 150.0
    for t0, name, layer, moles in h.doses:
        column_moles = moles * float(h.dz[layer])  # mol/m^2
        ax_alk.bar(t0 / 86400.0, column_moles, width=width, align="edge", color=_color(name, 0))
        ax_alk.annotate(f"{name} dose\n{column_moles:g} mol/m²", (t0 / 86400.0, 1.0),
                        xycoords=("data", "axes fraction"), xytext=(4, 0), textcoords="offset points",
                        fontsize=8, va="top", color="0.2")  # at the top, clear of the line
    if alk is not None:
        ax_alk.plot(days, column_dalk, color="0.6", lw=1, ls=":")
        ax_alk.plot(days[:frame + 1], column_dalk[:frame + 1], color=ALK_COLOR, lw=1.8)
    ax_alk.axvline(days[frame], color="black", lw=1.2)
    ax_alk.set_xlim(days[0], days[-1])
    tallest = max([m * float(h.dz[layer]) for _, _, layer, m in h.doses] + [float(column_dalk.max())])
    lowest = min(0.0, float(column_dalk.min()))
    tallest = tallest if tallest > 0 else 1.0
    ax_alk.set_ylim(lowest - 0.03 * (tallest - lowest) * (lowest < 0),
                    tallest + 0.45 * (tallest - lowest))  # room for the dose labels above the line
    ax_alk.set_ylabel("ΔALK in column (line)\nand doses (bars), mol/m²", fontsize=8)
    ax_alk.set_xlabel("time (days)", fontsize=9)
    ax_alk.tick_params(labelsize=8)
    ax_alk.grid(alpha=0.25)
    ax_alk.spines[["top", "right"]].set_visible(False)

    fig.suptitle(title or "Water column", x=0.08, y=0.975, ha="left", fontsize=13)
    fig.text(0.92, 0.958, _fmt_time(h.t[frame]), ha="right", fontsize=12, family="monospace")
    doses = [d for d in h.doses if abs(d[0] - h.t[frame]) < 1.0]
    if doses:
        fig.text(0.92, 0.935, "  ".join(f"+ {d[1]} dose" for d in doses), ha="right", fontsize=10,
                 color=_color(doses[0][1], 0))
    return fig


def _find_ffmpeg():
    """Point matplotlib at imageio-ffmpeg's ffmpeg when none is installed."""
    import matplotlib
    from matplotlib import animation

    if animation.FFMpegWriter.isAvailable():
        return
    try:
        import imageio_ffmpeg
    except ImportError:
        raise RuntimeError("writing .mp4 needs ffmpeg: pip install imageio-ffmpeg, or install ffmpeg") from None
    matplotlib.rcParams["animation.ffmpeg_path"] = imageio_ffmpeg.get_ffmpeg_exe()


def render_column_movie(h, path, *, fps=5, dpi=100, title=None):
    """Write every frame of `h` as a movie: a looping .gif, or an H.264 .mp4, by the suffix of `path`."""
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    from matplotlib import animation

    path = str(path)
    if path.endswith(".mp4"):
        _find_ffmpeg()
        # constant quality (text stays sharp); index first, so browsers can stream it
        writer = animation.FFMpegWriter(fps=fps, codec="h264", extra_args=["-crf", "18", "-movflags", "+faststart"])
    else:
        writer = animation.PillowWriter(fps=fps)  # loops forever

    fig = plt.figure(figsize=FIGSIZE)

    def update(f):
        fig.clf()
        draw_column_frame(h, f, fig=fig, title=title)
        return []

    anim = animation.FuncAnimation(fig, update, frames=len(h.t), blit=False)
    anim.save(path, writer=writer, dpi=dpi)
    plt.close(fig)
    return path
