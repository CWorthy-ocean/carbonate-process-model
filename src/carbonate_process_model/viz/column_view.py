"""A water-column view of a run: the column coloured by alkalinity, with its particles.

    fig = draw_column_frame(history, frame)          # one still
    fig.savefig("frame.png")

Layout: three panels sharing the depth axis, left to right, then a strip below.
  1. pH per layer, with each mineral's saturation state omega (log scale);
  2. the water column, coloured by the change in ALK since the start, with
     every particle class drawn as a dot at its depth and radius (x-axis,
     log scale), dot area proportional to the mineral it holds, colour by
     mineral;
  3. particulate mineral per layer (mmol/m^3), one line per mineral;
  4. below: the dose record (mol/m^2 of column) and, if recorded, the
     cumulative CO2 uptake, with the current time marked.
The profiles read from History.profiles: "alk", "ph", "omega_<mineral>" and
"kz" (for the mixed-layer line); series "co2_uptake". Each is optional.
"""

import numpy as np


# Okabe-Ito colours: distinguishable with the common colour-vision deficiencies.
MINERAL_COLORS = {"brucite": "#E69F00", "calcite": "#CC79A7", "aragonite": "#F0E442"}  # orange, purple, yellow
_OTHER_COLORS = ["#009E73", "#56B4E9", "#D55E00", "#0072B2"]
UPTAKE_COLOR = "#0072B2"  # blue: the CO2 uptake line
PH_COLOR = "#000000"  # black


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
    """Depth of the first layer base where Kz falls below half its surface value,
    from h.profiles["kz"] (per layer); None without it."""
    kz = h.profiles.get("kz")
    if kz is None:
        return None
    k = kz[frame]
    below = np.nonzero(k < 0.5 * k[0])[0]
    return float(np.cumsum(h.dz)[below[0]]) if below.size else None


DOT_DECADES = 4  # dots show cells down to 10^-4 of the run's largest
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
    from matplotlib import gridspec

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
        fig = plt.figure(figsize=(11, 7.5))
    gs = gridspec.GridSpec(3, 3, figure=fig, width_ratios=[1.5, 2.6, 1.5], height_ratios=[1, 0.035, 0.11],
                           left=0.07, right=0.92, top=0.84, bottom=0.06, wspace=0.12, hspace=0.42)
    ax_ph = fig.add_subplot(gs[0, 0])
    ax_col = fig.add_subplot(gs[0, 1], sharey=ax_ph)
    ax_part = fig.add_subplot(gs[0, 2], sharey=ax_ph)
    ax_cb = fig.add_subplot(gs[1, 1])
    ax_time = fig.add_subplot(gs[2, :])

    # 1. pH (bottom axis) and saturation states (top axis, log)
    if ph is not None:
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
            ax_om.plot(om[frame], h.z, color=_color(name, i), lw=1.6, ls="--", label=f"Ω {name}")
        ax_om.axvline(1.0, color="0.4", lw=0.8, ls=":")
        ax_om.set_xscale("log")
        all_om = np.concatenate([o.ravel() for o in omegas.values()])
        ax_om.set_xlim(max(float(all_om.min()), 1e-6) / 2, float(all_om.max()) * 2)
        ax_om.set_xlabel("saturation state Ω (dashed; dotted line Ω = 1)")
        ax_om.legend(loc="lower left", fontsize=8, frameon=True, framealpha=0.85)

    # 2. the water column: ALK as the colour field, particles as dots
    vmax = max(float(dalk.max()), 1e-9)
    mesh = ax_col.pcolormesh([r_edges[0], r_edges[-1]], z_iface, dalk[frame][:, None], cmap=_water_cmap(),
                             vmin=0.0, vmax=vmax, shading="flat")
    c_max = max(float(mol_bin.max()), 1e-30)  # the run's largest cell, any mineral
    for i, name in enumerate(h.minerals):
        c = mol_bin[frame, i]  # (n_layers, n_bins)
        k, b = np.nonzero(c > c_max * 10.0 ** -DOT_DECADES)
        ax_col.scatter(r_mid[b], h.z[k], s=_dot_areas(c[k, b], c_max), color=_color(name, i), alpha=0.85,
                       edgecolors="white", linewidths=0.4, zorder=3)
    if mld is not None:
        ax_col.axhline(mld, color="white", lw=1.2, ls="--", zorder=4)
        ax_col.text(r_edges[-1] / 1.15, mld, f"mixed layer {mld:.0f} m", color="white", fontsize=8,
                    ha="right", va="bottom", zorder=4)
    ax_col.set_xscale("log")
    ax_col.set_xlim(r_edges[0], r_edges[-1])
    ax_col.set_xlabel("particle radius (µm)\neach dot: the particles of that size in that layer; area ∝ "
                      f"log(mmol/m³), {c_max * 10.0 ** -DOT_DECADES:.2g}–{c_max:.3g}",
                      fontsize=9)
    ax_col.tick_params(labelleft=False)
    cb = fig.colorbar(mesh, cax=ax_cb, orientation="horizontal")
    cb.set_label("ΔALK since the start (mmol/m³)", fontsize=9)

    # 3. particulate mineral per layer, one line per mineral (log: trace minerals show)
    # Floor: the smallest amount any mineral reaches over the run, so a trace
    # mineral is visible beside the dominant one.
    positive = mol[mol > 0]
    floor = max(float(positive.min()) if positive.size else 1e-12, 1e-12 * float(mol.max())) / 2
    for i, name in enumerate(h.minerals):
        ax_part.plot(np.maximum(mol[frame, i], floor), h.z, color=_color(name, i), lw=2, label=name)
    ax_part.set_xscale("log")
    ax_part.set_xlim(floor, max(float(mol.max()), 1e-9) * 2)
    ax_part.set_xlabel("particulate mineral (mmol/m³)")
    ax_part.tick_params(labelleft=False)
    ax_part.grid(alpha=0.25)
    ax_part.legend(loc="lower right", fontsize=8, frameon=True, framealpha=0.85)
    if mld is not None:
        for ax in (ax_ph, ax_part):
            ax.axhline(mld, color="0.5", lw=0.8, ls="--")

    # 4. dose record: zero except at each dose, a spike as tall as the dose
    #    (mol/m^2 of column), with the current time marked
    days = h.t / 86400.0
    span = float(days[-1] - days[0]) or 1.0
    width = span / 150.0
    for t0, name, layer, moles in h.doses:
        column_moles = moles * float(h.dz[layer])  # mol/m^2
        ax_time.bar(t0 / 86400.0, column_moles, width=width, align="edge", color=_color(name, 0))
        ax_time.annotate(f"{column_moles:g} mol/m²", (t0 / 86400.0 + width, column_moles),
                         xytext=(3, -2), textcoords="offset points", fontsize=8, va="top", color="0.2")
    tallest = max([m * float(h.dz[l]) for _, _, l, m in h.doses] or [1.0])
    ax_time.axvline(days[frame], color="black", lw=1.2)
    ax_time.set_xlim(days[0], days[-1])
    ax_time.set_ylim(0, tallest * 1.15)
    ax_time.set_ylabel("dose\n(mol/m²)", fontsize=8)
    ax_time.tick_params(axis="y", labelsize=7)
    ax_time.set_xlabel("time (days)", fontsize=9)
    ax_time.spines["top"].set_visible(False)
    uptake = h.series.get("co2_uptake")
    if uptake is not None:  # cumulative air-sea CO2 uptake, drawn up to the current time
        ax_up = ax_time.twinx()
        ax_up.plot(days, uptake, color="0.6", lw=1, ls=":")
        ax_up.plot(days[:frame + 1], uptake[:frame + 1], color=UPTAKE_COLOR, lw=1.8)
        ax_up.set_ylim(min(0.0, float(uptake.min())), max(float(uptake.max()), 1e-9) * 1.15)
        ax_up.set_ylabel("CO₂ uptake\n(mmol/m², line)", fontsize=8, color=UPTAKE_COLOR)
        ax_up.tick_params(axis="y", labelsize=7, colors=UPTAKE_COLOR)
        ax_up.spines["top"].set_visible(False)
    else:
        ax_time.spines["right"].set_visible(False)

    fig.suptitle(title or "Water column", x=0.07, ha="left", fontsize=13)
    fig.text(0.92, 0.95, _fmt_time(h.t[frame]), ha="right", fontsize=12, family="monospace")
    doses = [d for d in h.doses if abs(d[0] - h.t[frame]) < 1.0]
    if doses:
        fig.text(0.92, 0.925, "  ".join(f"+ {d[1]} dose" for d in doses), ha="right", fontsize=10,
                 color=_color(doses[0][1], 0))
    return fig


def render_column_movie(h, path, *, fps=10, dpi=100, title=None):
    """Write every frame of `h` as a movie (.gif, or .mp4 when ffmpeg is installed)."""
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    from matplotlib import animation

    fig = plt.figure(figsize=(11, 7.5))

    def update(f):
        fig.clf()
        draw_column_frame(h, f, fig=fig, title=title)
        return []

    anim = animation.FuncAnimation(fig, update, frames=len(h.t), blit=False)
    path = str(path)
    writer = (animation.FFMpegWriter(fps=fps, bitrate=2400) if path.endswith(".mp4")
              else animation.PillowWriter(fps=fps))
    anim.save(path, writer=writer, dpi=dpi)
    plt.close(fig)
    if path.endswith(".gif"):
        _play_once(path)
    return path


def _play_once(path):
    """Rewrite a GIF without the loop flag, so it stops on the last frame."""
    from PIL import Image, ImageSequence

    with Image.open(path) as im:
        frames = [f.copy() for f in ImageSequence.Iterator(im)]
        duration = im.info.get("duration", 100)
    for f in frames:  # Pillow writes a loop flag if any frame still carries one
        f.info.pop("loop", None)
    frames[0].save(path, save_all=True, append_images=frames[1:], duration=duration)
