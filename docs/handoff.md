# Handoff guide: how this model works, what to trust, and what to do next

This guide is for someone taking over the repository who has not seen the code and knows the
chemistry only in outline. It can be read from start to finish. The other files in `docs/` go deeper
on single topics, and each section links to the relevant one.

**Contents**

1. [The short version](#1-the-short-version)
2. [The chemistry you need](#2-the-chemistry-you-need)
3. [How the repository is organized](#3-how-the-repository-is-organized)
4. [Carbonate chemistry: from DIC and ALK to pH](#4-carbonate-chemistry-from-dic-and-alk-to-ph)
5. [The chemistry engines, and how we made them comparable](#5-the-chemistry-engines-and-how-we-made-them-comparable)
6. [The box model](#6-the-box-model)
7. [Minerals, option 1: one particle size](#7-minerals-option-1-one-particle-size)
8. [Minerals, option 2: the particles model](#8-minerals-option-2-the-particles-model)
9. [The water column](#9-the-water-column)
10. [What is solid and what is a placeholder](#10-what-is-solid-and-what-is-a-placeholder)
11. [How to do a run](#11-how-to-do-a-run)
12. [The open science](#12-the-open-science)
13. [Next steps](#13-next-steps)
14. [Ensembles](#14-ensembles)
15. [References](#15-references)

---

## 1. The short version

**The question.** Ocean alkalinity enhancement (OAE) adds alkalinity to seawater so that it takes up
more CO₂ from the air. Two things can spoil it:

- If the alkalinity is added as a solid, such as a slurry of brucite (Mg(OH)₂), the particles may sink
  before they dissolve.
- If too much is added at once, minerals can precipitate and take alkalinity back out of the water.
  If aragonite (CaCO₃) runs away, it can remove more alkalinity than was added.

This model calculates how the water chemistry, the CO₂ uptake and the mineral particles evolve after a
dose.

**What you can rely on.** The carbonate chemistry, the air–sea exchange bookkeeping and the conservation
of mass are well tested.

**What you can't rely on yet.** The rates at which minerals form and dissolve in seawater. Most are
fitted to one set of experiments, assumed, or placeholders. So the model is good for asking "what would
happen if the rate were X?", and not yet for predicting when or how much mineral will form.

**If you read only one section, read [section 10](#10-what-is-solid-and-what-is-a-placeholder).**

---

## 2. The chemistry you need

| Term | Meaning |
|---|---|
| **DIC** | Dissolved inorganic carbon: all the dissolved CO₂, bicarbonate (HCO₃⁻) and carbonate (CO₃²⁻) added together. |
| **ALK** | Alkalinity: roughly, the water's capacity to neutralize acid. Adding a base such as NaOH raises it. |
| **pH** | Acidity. Surface seawater is about 8.1. Higher means less acidic. |
| **CO₂\*** | Dissolved CO₂ gas (including the tiny amount of H₂CO₃). Only this form exchanges with the air. |
| **pCO₂** | The CO₂ concentration in air that would be in balance with the water. If it is below the atmosphere's (~420 ppm), the ocean takes up CO₂. |
| **Ω (omega)** | Saturation state of a mineral. Below 1 it dissolves; above 1 it *can* form. Surface seawater has Ω of about 3 for aragonite without any forming, because starting a new crystal is hard. |
| **K\*sp** | Solubility product: the concentration product at which a mineral is exactly saturated (Ω = 1). The star means it is expressed for seawater concentrations. |
| **Nucleation** | The birth of new mineral particles in supersaturated water. |

The three minerals:

| Mineral | Formula | Dissolving 1 mol adds | Role here |
|---|---|---|---|
| Brucite | Mg(OH)₂ | 2 ALK, 1 Mg | Dosed as a slurry. Can also form briefly above about pH 9.5. |
| Aragonite | CaCO₃ | 2 ALK, 1 DIC, 1 Ca | The main unwanted precipitate. |
| Calcite | CaCO₃ | 2 ALK, 1 DIC, 1 Ca | The other form of CaCO₃. Less studied here. |

Precipitation is the same reaction in reverse: forming 1 mol of aragonite removes 2 mol of alkalinity.

**Why adding alkalinity makes the ocean take up CO₂.** More ALK at the same DIC shifts dissolved CO₂
into bicarbonate and carbonate. That lowers pCO₂, so CO₂ flows in from the air until the two balance.
This takes weeks to many months, depending on wind and mixed-layer depth. The result is usually
reported as an efficiency:

$$
\eta(t) = \frac{\text{extra CO}_2\ \text{taken up by time } t}{\text{ALK added}}
$$

**Units.** The model carries concentrations in mmol/m³, like the MARBL ocean biogeochemistry model. The
chemistry is solved in mol per kg of seawater. The conversion uses one fixed density everywhere:

$$
\rho = 4.1/3.996 = 1.026\ \text{g/cm}^3, \qquad C\,[\text{mmol/m}^3] = 10^6\,\rho\; C\,[\text{mol/kg}]
$$

---

## 3. How the repository is organized

```
src/carbonate_process_model/
  box.py               the box model and its time step            <- start reading here
  column.py            the water-column model: the box with depth (section 9)
  doses.py             doses of reagents, for the box and the column
  water_column.py      reads the column's starting water and mixing from files
  blueprint.py         runs the box or the column model from one YAML file
  chemistry/
    base.py            what every engine shares: seawater recipe, omegas, units, reagents
    kei_co2_python.py  the default engine
    ...                five other engines
  gas_transfer.py      how fast CO2 crosses the sea surface
  kinetics.py          minerals, option 1: one particle size
  particles/           minerals, option 2: a full range of particle sizes
  coupling.py          connects the particles model to the box and column models
  data/rate_parameters.csv    the mineral data (mostly blank; see section 10)
  comparison.py        runs several engines on the same water
  viz/                 draws movies of a recorded run
examples/              notebooks and scripts; start with tour/model_demo.ipynb
tests/                 automated checks
docs/                  reference documents
reference_fortran/     the original Fortran that the default engine was ported from
```

One time step of the box model shows how the pieces connect:

```
forcing -> doses -> chemistry engine -> particles -> air-sea exchange + dilution -> save a row
                    (pH, CO2*, Omega)   (return ALK,
                                         DIC, Mg, Ca)
```

One design rule matters. **The particles model never imports the rest of the package.** It is given Ω,
pH, temperature and salinity, and returns what it released. That lets an ocean model (MARBL in ROMS)
drive it later exactly as the box model does now. A test enforces the rule, so please keep it.

---

## 4. Carbonate chemistry: from DIC and ALK to pH

*Code: [`kei_co2_python.py`](../src/carbonate_process_model/chemistry/kei_co2_python.py) and
[`base.py`](../src/carbonate_process_model/chemistry/base.py).*

Every step, the model knows DIC, ALK, temperature $T$ and salinity $S$, and needs pH. Everything else
follows from pH. This section describes the default engine; section 5 covers the others.

**The reactions.** Each equilibrium constant is a published function of $T$ and $S$:

$$
K_1 = \frac{[H^+][HCO_3^-]}{[CO_2^{\ast}]}, \qquad
K_2 = \frac{[H^+][CO_3^{2-}]}{[HCO_3^-]}, \qquad
K_B = \frac{[H^+][B(OH)_4^-]}{[B(OH)_3]}, \qquad
K_W = [H^+][OH^-]
$$

For example, $K_1$ and $K_2$ come from Lueker et al. (2000), with $T$ in kelvin:

$$
pK_1 = \frac{3633.86}{T} - 61.2172 + 9.6777\ln T - 0.011555\,S + 0.0001152\,S^2
$$

$$
pK_2 = \frac{471.78}{T} + 25.929 - 3.16967\ln T - 0.01781\,S + 0.0001122\,S^2
$$

**How DIC divides up at a given pH.** With $h = [H^+]$:

$$
[CO_2^{\ast}] = \mathrm{DIC}\,\frac{h^2}{h^2 + K_1 h + K_1K_2}, \qquad
[HCO_3^-] = \mathrm{DIC}\,\frac{K_1 h}{h^2 + K_1 h + K_1K_2}, \qquad
[CO_3^{2-}] = \mathrm{DIC}\,\frac{K_1K_2}{h^2 + K_1 h + K_1K_2}
$$

**The equation that is solved.** Alkalinity is the sum of everything that accepts a proton, minus
everything that donates one:

$$
\mathrm{ALK} = [HCO_3^-] + 2[CO_3^{2-}] + [B(OH)_4^-] + [OH^-] + [HPO_4^{2-}] + 2[PO_4^{3-}] + [SiO(OH)_3^-]
$$

$$
\qquad\qquad - [H^+]_{free} - [HSO_4^-] - [HF] - [H_3PO_4]
$$

Every term on the right depends only on pH once DIC, $T$ and $S$ are fixed, so there is one unknown. The
solver guesses a pH, compares the calculated ALK with the real one, and adjusts until they match to
10⁻¹⁰ pH units. It uses Newton's method, with bisection as a safety net.

**Dissolved CO₂ against the air:**

$$
p\mathrm{CO_2} = \frac{[CO_2^{\ast}]}{ff(T,S)}, \qquad
[CO_2^{\ast}]_{sat} = ff\cdot x\mathrm{CO_2}\cdot P_{atm}, \qquad
\Delta CO_2^{\ast} = [CO_2^{\ast}]_{sat} - [CO_2^{\ast}]
$$

$ff$ is the CO₂ solubility of Weiss & Price (1980), $x\mathrm{CO_2}$ the CO₂ fraction in dry air and
$P_{atm}$ the air pressure. A positive $\Delta CO_2^{\ast}$ means the water takes up CO₂.

**Saturation states:**

$$
\Omega_{arag} = \frac{[Ca^{2+}]_T\,[CO_3^{2-}]_T}{K^{\ast}_{sp,arag}}, \qquad
\Omega_{calc} = \frac{[Ca^{2+}]_T\,[CO_3^{2-}]_T}{K^{\ast}_{sp,calc}}, \qquad
\Omega_{bruc} = \frac{[Mg^{2+}]_T\,[OH^-]_T^2}{K^{\ast}_{sp,bruc}}
$$

The subscript $T$ means total, including ions paired with other ions. The CaCO₃ solubility products are
Mucci (1983). **There is no published seawater value for brucite.** Ours was calibrated (section 5).

Because brucite depends on $[OH^-]^2$, one pH unit changes its Ω a hundredfold. At 20 °C and salinity 35
it becomes saturated at about pH 9.5.

**Seawater composition.** Mg, Ca, sulfate, borate and the rest follow from salinity, using the Millero et
al. (2008) reference recipe scaled by $S/35$.

**All chemistry is at surface pressure.** Nothing accounts for pressure at depth.

---

## 5. The chemistry engines, and how we made them comparable

*Full detail: [`solver_deviations.md`](solver_deviations.md) and
[`phreeqc_reconciliation.md`](phreeqc_reconciliation.md).*

### Why there are six

The same DIC and ALK give slightly different answers depending on whose chemistry you use. With several
engines behind one interface we can measure that uncertainty, and swap engines without touching the
rest of the model. They fall into two families:

- **Empirical constants.** The $K$ values were measured directly in seawater. This is fast and standard
  in ocean models, but it assumes normal seawater proportions. If you add Mg or Ca, pH does not respond.
- **Pitzer models.** These calculate how every ion interacts with every other one, so pH does respond to
  added Mg or Ca. They are slower.

| Engine (class) | Family | What it is | Time per solve | Use it for |
|---|---|---|---|---|
| `KeiCO2PythonSolver` | Empirical | Our Python version of the KEI Fortran; nearly MARBL's chemistry | 0.1 ms | **Default. All long runs and ensembles** |
| `KeiCO2FortranSolver` | Empirical | The original Fortran, compiled | fast | Checking the port only. No Ω; unreliable above about pH 10 |
| `PyCO2SYSSolver` | Empirical | The community-standard package | ~130 ms | Independent check; has uncertainty estimates |
| `PhreeqcSolver` | Pitzer | PHREEQC with its `pitzer.dat` database | ~65 ms | Any reagent, including silicates; effects of added cations |
| `PytzerSolver` | Pitzer | Pitzer model with modern seawater parameters | ~30 ms, after ~10 s to start | Effects of added cations |
| `MarChemSpecSolver` | Pitzer | The reference seawater Pitzer model, with uncertainties | ~5 s | Reference values. Linux only |

The first, third and fourth times were measured on an Apple M3 laptop; the rest come from the existing
docs.

### What we changed so they could be compared

At first the engines disagreed by far more than their chemistry justified. Most of the gap was
bookkeeping: different pH scales, units and definitions. We fixed the bookkeeping and left each engine's
chemistry alone.

**1. One seawater recipe.** Every engine gets the Millero et al. (2008) composition, replacing its own
defaults for borate, calcium and so on.

**2. One pH scale.** PHREEQC reports pH on the "free" scale; the others use the "total" scale, which also
counts H⁺ held by sulfate. PHREEQC is converted:

$$
[H^+]_{total} = [H^+]_{free} + [HSO_4^-]
$$

This removed an apparent disagreement of about 0.17 pH units at 20 °C.

**3. One meaning of "carbonate".** PHREEQC and Pytzer report free CO₃²⁻ separately from carbonate paired
with magnesium or calcium. The empirical constants describe the total, so the pairs are added back:

$$
[CO_3^{2-}]_T = [CO_3^{2-}]_{free} + [MgCO_3^0] + [CaCO_3^0] + [SrCO_3^0]
$$

PHREEQC's carbonate had looked half as large as everyone else's. It is now about 4% low at 20 °C, because
its database has no CaCO₃⁰ pair. Hydroxide is treated the same way:
$[OH^-]_T = [OH^-] + [MgOH^+]$.

**4. One mass basis.** PHREEQC and Pytzer work per kg of *water*; everything else is per kg of
*seawater*. Inputs are divided by the water fraction, and outputs multiplied by it:

$$
f_w = 1 - 0.001005\,S \qquad (\approx 0.965\ \text{at}\ S = 35)
$$

**5. One definition of pCO₂.** Some engines report CO₂ in moist air, or its fugacity (an effective
pressure). The atmosphere's 420 ppm is for dry air. All are converted to dry air:

$$
p\mathrm{CO_2} = \frac{f\mathrm{CO_2}}{\phi(T)\,\left(1 - p_{H_2O}(T,S)\right)}
$$

Here $\phi$ is the fugacity coefficient (Weiss 1974) and $p_{H_2O}$ the water vapour pressure (Weiss &
Price 1980). Without this, the air–sea difference was biased by 0.6% of pCO₂ in cold water and 4.3% in
warm.

**6. One Ω formula,** with the same K\*sp for every engine. PHREEQC's own saturation ratio is kept
separately as `si_*`. It is a different quantity and should not be mixed with Ω.

**7. A calibrated brucite solubility.** We ran PHREEQC over 0–35 °C, salinity 20–40 and a range of pH,
and fitted the K\*sp that makes our Ω formula reproduce PHREEQC's own brucite saturation:

$$
\ln K^{\ast}_{sp,bruc} = c_0 + \frac{c_1}{T} + c_2\ln T + \left(c_3 + \frac{c_4}{T}\right)\sqrt{S} + c_5 S
$$

The fit is good to 0.2% (0.6% at worst). But **every engine's brucite Ω now rests on one PHREEQC
database value**. Agreement between engines says nothing about whether brucite's solubility is right.

**8. Changes specific to one engine:**

| Engine | Change | Why |
|---|---|---|
| KEI (Python) | $K_1$, $K_2$ changed to Lueker et al. (2000) | Matches MARBL, and the pH scale of its other constants |
| KEI (Python) | Solves for pH, not [H⁺] | The Fortran's fixed [H⁺] tolerance stops too early at high pH. At ALK 6000 µmol/kg it was wrong by 0.6 pH units |
| KEI, PHREEQC | pH search range widened to 4–13 | OAE doses can pass pH 10 |
| PHREEQC | pH found by repeated bisection | PHREEQC cannot take DIC and ALK and return pH |
| PHREEQC, Pytzer, MarChemSpec | Chloride adjusted to balance charge or match ALK | It is the largest anion, so adjusting it disturbs the others least |
| Pytzer | Set to 64-bit arithmetic | It does not converge in 32-bit |

### How close they are now

At 20 °C, salinity 35, DIC 2000 µmol/kg:

| Engine | pH at ALK 2300 | pCO₂ (ppm) | Ω arag | pH at ALK 4000 | Ω arag | Ω bruc |
|---|---|---|---|---|---|---|
| KEI (Python) | 8.122 | 331 | 3.29 | 9.529 | 23.4 | 1.38 |
| PyCO2SYS | 8.122 | 331 | 3.29 | 9.529 | 23.4 | 1.37 |
| PHREEQC | 8.121 | 361 | 3.15 | 9.541 | 23.2 | 1.44 |

Pytzer gives pH 8.134 at ALK 2300, and MarChemSpec agrees with Pytzer to about 10⁻⁴.

**What still differs, on purpose:**

- **PHREEQC drifts with temperature.** Against KEI its pH is 0.07 low at 0 °C and 0.05 high at 35 °C. Its
  pCO₂ is 38% high at 0 °C. Be wary of it below 10 °C.
- **pCO₂ differs more than pH**, so the engines predict different CO₂ uptake. Always use the same engine
  for a dosed run and its no-dose comparison.
- **The choice of engine matters far less than the mineral rates.** In the precipitation experiments, the
  engines' aragonite Ω agree to 0.5% near the peak.

---

## 6. The box model

*Code: [`box.py`](../src/carbonate_process_model/box.py). Reference: [`box_model.md`](box_model.md).*

The box is a single, well-mixed volume of seawater, such as a surface mixed layer of depth $h$, or a
tank. It tracks DIC, ALK, and the extra Ca, Mg and Si that doses have added.

**Governing equations:**

$$
\frac{d\,\mathrm{DIC}}{dt} = \frac{F}{h} - \sum_i \nu_{C,i}\,G_i - D\,(\mathrm{DIC} - \mathrm{DIC}_{bg})
$$

$$
\frac{d\,\mathrm{ALK}}{dt} = -\sum_i \nu_{ALK,i}\,G_i - D\,(\mathrm{ALK} - \mathrm{ALK}_{bg})
$$

$$
\frac{dX}{dt} = -\sum_i \nu_{X,i}\,G_i - D\,X, \qquad X = \text{excess Ca, Mg, Si}
$$

- $F$ is the CO₂ flux from the air and $h$ the box depth.
- $G_i$ is how fast mineral $i$ forms (negative when dissolving).
- $\nu$ is how much of each component one mole of mineral contains (for aragonite: 2 ALK, 1 DIC, 1 Ca).
- $D$ is the dilution rate, mixing in background water ($bg$).

**Air–sea CO₂ flux:**

$$
F = k_w\,\Delta CO_2^{\ast}, \qquad k_w = a\,U_{10}^2\left(\frac{Sc}{660}\right)^{-1/2}
$$

$U_{10}$ is the wind speed at 10 m and $Sc$ the Schmidt number, a measure of how easily CO₂ diffuses.

| `piston_model` | Source | $a$ (cm/h) | $k_w$ at 7 m/s, 15 °C |
|---|---|---|---|
| `"wanninkhof2014"` (**default**) | Wanninkhof (2014), as MARBL | 0.251 | 10.8 cm/h |
| `"wanninkhof1992"` | Wanninkhof (1992), KEI's default | 0.31 | 13.3 cm/h |
| `"ho2011"` | Ho et al. (2011) | 0.26, with $Sc/600$ | 10.6 cm/h |
| `"liss_merlivat1986"` | Liss & Merlivat (1986) | linear in pieces | 8.6 cm/h |

All the options are in one list, `GAS_TRANSFER_MODELS` in
[`gas_transfer.py`](../src/carbonate_process_model/gas_transfer.py); choose one by name, as in
`model.run(..., piston_model="ho2011")`. Every run's output has a `gas_transfer` column saying which was used.
For tanks, set the model's `transfer_velocity` instead, and the column says `fixed`. KEI's old option numbers
(2, 1, 3, 9) still work.

**Doses.** A dissolved dose changes the water at once: 1 mol of NaOH adds 1 ALK; 1 mol of Mg(OH)₂ adds
2 ALK and 1 Mg. A solid dose changes nothing until the particles dissolve, and it needs the particles
model.

**Each time step** (15 minutes by default) runs in this order:

1. Read this hour's temperature, wind and so on.
2. Add any doses.
3. Solve the chemistry for pH, CO₂\* and Ω.
4. Advance the size-resolved particles, if used, with Ω held fixed, and add what they released.
5. Exchange CO₂ with the air and dilute. Single-size minerals are solved together with this step.
6. Save a row of output. Values are from the *start* of the step.

Without minerals, step 5 is simply:

$$
\mathrm{DIC} \leftarrow \mathrm{DIC} + \frac{k_w\,\Delta CO_2^{\ast}\,\Delta t}{h}, \qquad
C \leftarrow C\,e^{-D\Delta t} + C_{bg}\left(1 - e^{-D\Delta t}\right)
$$

**Tracking cations.** With `track_cations=True` (default), precipitation uses up Ca, which lowers Ω and
slows further precipitation. With `False`, only ALK and DIC change, as in MARBL. The two give different
amounts of precipitation, so rates fitted one way should not be used the other way.

---

## 7. Minerals, option 1: one particle size

*Code: [`kinetics.py`](../src/carbonate_process_model/kinetics.py). Use it with `minerals=`.*

The simpler option: each mineral is $n$ identical spheres per kg, holding $m$ moles per kg. It is quick to
set up, good for tanks, and the form used in the main fit to laboratory data.

**Growth and dissolution** happen on the particle surface:

$$
G = k_p\,A\,(\Omega - 1)^{n_p} \quad (\Omega > 1), \qquad
G = -\left(k_a\,a_H^{\,q} + k_n\right) A\,(1 - \Omega) \quad (\Omega < 1)
$$

$k_p$ is the growth rate constant and $n_p$ its order. $k_a$ and $k_n$ are the acid and neutral
dissolution constants, $q$ is the acid order, and $a_H \approx 10^{-pH}$.

**Surface area** of $n$ spheres holding $m$ moles:

$$
A = f\,(36\pi)^{1/3}\,n^{1/3}\,V^{2/3}, \qquad V = \frac{m\,\mathcal{M}}{\rho_p}
$$

$\mathcal{M}$ is the molar mass and $\rho_p$ the density. **$f$ is the roughness**: true reactive area over
the area of a smooth sphere. It multiplies every rate, and we don't know its value.

**Temperature:**

$$
k(T) = k_{25}\exp\left[-\frac{E_a}{R}\left(\frac{1}{T} - \frac{1}{298.15}\right)\right]
$$

**Nucleation, as a waiting time.** While there is no solid, a progress variable $p$ climbs from 0 to 1:

$$
\frac{dp}{dt} = \frac{1}{\tau(\Omega)}, \qquad
\tau(\Omega) = \tau_{ref}\exp\left[B\left(\frac{1}{\ln^2\Omega} - \frac{1}{\ln^2\Omega_c}\right)\right]
$$

When $p$ reaches 1, $n_{seed}$ particles of radius $r_{seed}$ appear. At $\Omega_c$ the wait is
$\tau_{ref}$. A large $B$ makes this nearly a switch: nothing happens below $\Omega_c$, and it is almost
immediate above.

This is the onset law used for aragonite everywhere. Its values are tuned; [section
10](#10-what-is-solid-and-what-is-a-placeholder) says to what, and how to change them.

**Loss.** Particles leave at a first-order rate $\lambda$, standing in for settling, clumping or surfaces
becoming inactive:

$$
\frac{dm}{dt} = G - (D + \lambda)\,m, \qquad \frac{dn}{dt} = -(D + \lambda)\,n
$$

**A limiting case worth knowing.** `precipitate_to_omega` ignores rates and precipitates until Ω reaches
a target. It gives the most that could ever form.

---

## 8. Minerals, option 2: the particles model

*Code: [`particles/`](../src/carbonate_process_model/particles). Use it with `particles=`. Reference:
[`particles_model.md`](particles_model.md).*

Size matters: a 30 µm particle sinks 100 times faster than a 3 µm one, and has much less surface for its
mass. This model therefore sorts particles into size bins, equally spaced in log radius. In each layer
and bin it tracks two things: the **number** $N$ (per m³) and the **mass** $M$ (g/m³).

**Inside a bin**, sizes are assumed to follow a power law. $N$ and $M$ together fix its two unknowns,
$n_0$ and $\beta$:

$$
n(r) = n_0\left(\frac{r}{r_0}\right)^{-\beta}, \qquad
N = \int_{bin} n\,dr, \qquad
M = \int_{bin} n\,\tfrac{4}{3}\pi\rho_p r^3\,dr
$$

**Dissolution and growth.** Every particle in a layer shrinks or grows in radius at the same speed. The
surface rate $R$ has the same form as in section 7:

$$
\frac{dr}{dt} = -R\,V_m, \qquad
R = f\left(k_a a_H^{\,q} + k_n\right)(1-\Omega)\ \ (\Omega<1), \qquad
R = -f\,k_p(\Omega-1)^{n_p}\ \ (\Omega>1)
$$

$V_m$ is the molar volume. The size distribution is shifted by exactly $(dr/dt)\,\Delta t$, and particles
that cross a bin edge move to the next bin. Anything smaller than the smallest bin is counted as
dissolved.

**Sinking** follows Stokes' law, using each layer's own density and viscosity:

$$
w_s = \frac{2}{9}\,\frac{(\rho_p - \rho_w)\,g\,r^2}{\mu}
$$

**Breaking up.** Turbulence splits particles into two equal halves at a rate

$$
b(r) = b_0\,G_s\left(\frac{r}{r_{\ast}}\right)^{\xi}, \qquad G_s = \sqrt{\varepsilon\,\rho_w/\mu}
$$

**Clumping.** Particles in bins $i$ and $j$ collide and stick at a rate $\alpha\,\beta_{ij}N_iN_j$, with

$$
\beta_{ij} = \underbrace{\frac{2k_BT}{3\mu}(r_i+r_j)\left(\frac{1}{r_i}+\frac{1}{r_j}\right)}_{\text{random motion}}
+ \underbrace{\frac{4}{3}G_s(r_i+r_j)^3}_{\text{turbulence}}
+ \underbrace{\pi(r_i+r_j)^2\,\lvert w_i-w_j\rvert}_{\text{different sinking speeds}}
$$

$\alpha$ is the stickiness, the fraction of collisions that stick. Different minerals never clump
together.

**Nucleation.** The default is the waiting-time law from section 7. The particles model also came with a
continuous rate based on classical nucleation theory (CNT), which we no longer use for aragonite:

$$
J = J_0\exp\left(-\frac{B}{\ln^2\Omega}\right) \quad \text{new particles per m}^3\text{ per second}
$$

A simpler power law, $J = J_0(\Omega-1)^{\gamma}$, is also available. It is the default for the built-in
`particles.brucite()`, but not for populations built through `ParticlePopulation`.

**What goes back to the water:**

$$
\Delta C_s = \nu_s\left(\text{dissolved} - \text{grown} - \text{nucleated}\right)
$$

Dissolved + particulate + exported is constant for every element, to rounding error. The tests check
this.

**Time steps.** The model splits each step into substeps short enough that no particle crosses more than
half a layer, or half the narrowest size bin. Very rough or fast-changing particles therefore run slowly.

---

## 9. The water column

*Code: [`column.py`](../src/carbonate_process_model/column.py) and
[`water_column.py`](../src/carbonate_process_model/water_column.py); examples in
[`examples/column_movie/`](../examples/column_movie).*

The box has no depth. `CarbonateColumnModel` stacks many layers, mixes them vertically, and lets particles sink through
them. With one layer it gives the box model's results; a test checks this.

For each dissolved tracer $C$ in layer $k$:

$$
\frac{\partial C}{\partial t} = \frac{\partial}{\partial z}\left(K_z\frac{\partial C}{\partial z}\right)
+ \text{release by particles} + \text{(top layer, DIC only)}\ \frac{F}{\Delta z_1}
$$

Particle numbers and masses are mixed the same way, and the particles model handles their sinking.

Each step: add doses → solve the chemistry in every layer → advance the particles → add CO₂ from the air → mix. When a
mineral changes its own Ω too much in one step, the model goes back and takes shorter ones.

**Where the water and mixing come from.** Either you give them (uniform water, and one $K_z$ above the mixed-layer depth and
another below), or `load_roms_column` reads them from one column of ROMS-MARBL output. The file needs:

| | Variables |
|---|---|
| Water | `temp`, `salt`, `DIC`, `ALK`; `PO4` and `SiO3` if present |
| Mixing | `Aks`, the diffusivity ROMS uses for DIC and ALK; `hbls`, the surface boundary layer |
| Depths | `h`, `zeta`, and the global attributes `hc`, `Cs_r`, `Cs_w` |

ROMS spreads these over its physics output, its biogeochemistry output and its grid file, so they must be put in one file
first. `Aks` and `hbls` are in the averages files by default, but not in the history files. One time is read: it sets the starting water, and its mixing,
temperature, salinity and nutrients are held constant. Following the larger model through time is [left to do](#the-column-model). **This
has been tested only on a synthetic file** made from the variable names and depth formula in the ucla-roms source, not on real output.

**What the column leaves out:** currents, and biology. Temperature, salinity and nutrients are given, not mixed. The bottom is closed
to dissolved tracers.

The example movies are illustrations, not predictions:

| Movie | Shows |
|---|---|
| `brucite_slurry_simple` | Two brucite slurry doses sinking and dissolving. Essentially all the brucite dissolves by day 3, using roughness 1000. No CaCO₃ can form in it |
| `runaway_aragonite_simple` | Two NaOH doses, in water like the Ringham aquaria's. The second triggers brucite, then runaway aragonite that removes more alkalinity than was added |
| `brucite_slurry_realistic` | The slurry in a column with smooth, ROMS-like profiles. No aragonite forms: Ω peaks at 7, and the onset is 29 |
| `runaway_aragonite_realistic` | NaOH in the same column, with the aquaria's higher DIC. Aragonite runs away. In the column's own water it doesn't: brucite forms first and holds Ω down |

They are in `movies/`, in one folder per experiment. Each has a `.md` caption with its values and results.

---

## 10. What is solid and what is a placeholder

| Label | Meaning |
|---|---|
| **Published** | A standard literature formula or value |
| **Calibrated** | Fitted by us to another model, not to measurements |
| **Fitted** | Fitted by us to experiments. Valid only with the assumptions it was fitted with |
| **Assumed** | A reasonable choice, not tested |
| **Placeholder** | A number to make the code run. Don't draw conclusions from it |

### Solid

| What | Status |
|---|---|
| Carbonate equilibrium constants, CO₂ solubility, seawater composition | Published |
| Aragonite and calcite solubility | Published (Mucci 1983) |
| Gas transfer velocity | Published; formulas differ by tens of percent (section 6) |
| Seawater density and viscosity, Stokes settling | Published. Assumes solid spheres |
| Conservation of mass and elements | Tested |

### Weak or missing

| Parameter | Value used | Status | How much it matters |
|---|---|---|---|
| **Brucite roughness** $f$ | 1000 in the examples; blank in the data file | **Placeholder** | Decides whether a slurry works. At 15 °C and pH 8.1, a particle's radius shrinks 0.008 µm/day at $f$ = 1, and 8.3 µm/day at $f$ = 1000 |
| **Brucite growth rate** $k_p$ | 10⁻⁹ mol/m²/s in the NaOH movie; blank in the data file | **Placeholder** | Decides whether brucite buffers the water before aragonite forms. 100 times slower and it barely matters |
| Brucite growth order $n_p$ | 2 | Assumed | |
| Brucite nucleation | Ω 3, 10 minutes | Assumed | One experiment reached Ω ≈ 2 without losing alkalinity |
| **Brucite solubility** | Section 5 | Calibrated to PHREEQC | No seawater measurement exists. Fresh brucite may be more soluble |
| Brucite dissolution rate | $k_a$ 1.86×10⁻⁵, $k_n$ 5.75×10⁻⁹ mol/m²/s | Published, but not for seawater slurries | Always multiplied by the unknown roughness |
| **Aragonite growth rate** | 4.93×10⁻⁹ mol/m²/s | Fitted to Ringham et al. | Three times faster or slower changes the alkalinity lost in a day by hundreds to thousands of µmol/kg |
| Aragonite growth order $n_p$ | 2 | Assumed | Orders 1 to 3 fit the data equally well |
| **Aragonite onset** | Waiting time of 1 hour at Ω_c = 29 | Fitted to Ringham et al. | Decides whether any forms at all; see below |
| Aragonite seeds | 10¹⁰ per kg, 0.1 µm | Assumed | Trades off directly with the growth rate |
| Aragonite loss rate $\lambda$ | 4.62 per day in the aquaria fit, 0 in the tank; default 0 | Fitted / chosen | No physical basis yet. Don't carry it over to the ocean |
| Aragonite temperature dependence | None | Placeholder | Data cover only 18–20 °C |
| Aragonite dissolution | Off | Placeholder | Fine while Ω > 1. Wrong if particles sink into undersaturated water |
| **All calcite rates** | None; blank in the data file | **Missing** | The model can't form calcite unless you supply rates. In seawater Mg holds calcite back, so aragonite is the form to expect |
| Breakup: $b_0$, $\xi$, $r_{\ast}$ | 10⁻³, 1, 10 µm | Placeholder | Not constrained by data |
| Stickiness $\alpha$ | 0.1 | Placeholder | Not constrained by data. Clumping speeds up sinking |
| Turbulence $\varepsilon$ | 10⁻⁸ m²/s³ everywhere | Placeholder | Not linked to wind or mixing |
| Slurry particle size | 3 µm median | Assumed | Should come from the actual product |
| Default $k_{diss}$ in `particles/constants.py` | 10⁻⁸ mol/m²/s | Placeholder | Used only when another host drives `particles/` with its default `brucite()`; box and column runs use `rate_parameters.csv` |

Aragonite's onset and growth are the only fitted rates in the data file. Blank values in [`rate_parameters.csv`](../src/carbonate_process_model/data/rate_parameters.csv) are
blank on purpose. The code raises an error rather than guessing. Please keep it that way, and fill a
value in only with a source.

### Aragonite onset is tuned to one set of experiments

**Ω_c = 29 is not a measured property of aragonite.** We chose it so that the model precipitates in the
Ringham et al. (2024) aquaria that did precipitate (pH 10.0–10.3) and not in the ones that stayed clear
(pH 9.3–9.7). It doesn't reproduce their pH 9.9 aquarium, where the model forms far too much. Different
water, natural particles or new data could need a different value.

To try other values:

```python
from dataclasses import replace
from carbonate_process_model.coupling import ParticlePopulation
from carbonate_process_model.kinetics import induction_nucleation, mineral_kinetics

one_size = mineral_kinetics("Aragonite", omega_c=25.0)                       # for minerals=
sizes = ParticlePopulation(                                                  # for particles=
    "Aragonite", nucleation=replace(induction_nucleation("Aragonite"), omega_c=25.0),
    overrides=dict(k_a25=0.0, e_a=0.0, acid_order=0.5, k_n25=0.0, e_n=0.0))  # no dissolution
```

To change the default, edit `rate_parameters.csv` and the list of what was tuned at the top of
[`kinetics.py`](../src/carbonate_process_model/kinetics.py).
[`ringham2024_refit.py`](../examples/ringham2024/ringham2024_refit.py) does the fitting.

**Results near the onset are all-or-nothing.** The wait is 1 hour at Ω 29, 2 days at Ω 27 and 6 years at
Ω 24. Ω also has a ceiling, reached when all the DIC is carbonate. In water with DIC 2050 mmol/m³ at salinity 35
and 18 °C that is about 31, so even a very large dose barely reaches the onset. The NaOH movie's doses form no
aragonite in that water, and 26 mol/m² in the aquarium water, which has more DIC.

**The law we set aside.** The particles model came with a continuous rate (section 8), also fitted to
these experiments. It did somewhat better on the cases used in the fit (misfit 2446 against 3202) but worse
on the cases held back (12199 against 8400), because it forms aragonite at pH 9.5 and 9.7, where the
experiments show none. The comparison is kept in
[`ringham2024_particles.py`](../examples/ringham2024/ringham2024_particles.py).

---

## 11. How to do a run

### Install

```bash
git clone git@github.com:CWorthy-ocean/carbonate-process-model.git
cd carbonate-process-model
bash scripts/create_env.sh
conda activate cpm
pytest
```

`create_env.sh` makes the conda environment with the build that suits your computer, then checks that Pytzer
works. This matters on Apple-silicon Macs, where an Intel conda would install an Intel Python that Pytzer's
JAX library can't run under. On Windows, use `conda env create -f environment.yaml`. We have tested the script
on an Apple-silicon Mac only. Engines you haven't installed are skipped in the tests.

GitHub runs the same tests on Linux for every pull request and every change to `main`, with all the engines except
MarChemSpec. Results are in the repository's Actions tab; merge only when they pass.

Then open [`examples/tour/model_demo.ipynb`](../examples/tour/model_demo.ipynb), which introduces one
feature at a time.

### Run 1: add NaOH and watch CO₂ uptake

```python
from carbonate_process_model.box import CarbonateBoxModel, Dose, additional_uptake
from carbonate_process_model.chemistry.kei_co2_python import KeiCO2PythonSolver

model = CarbonateBoxModel(KeiCO2PythonSolver(), cell_depth=10.0)   # a 10 m mixed layer
setup = dict(
    days=30,
    dic0=2100.0, alk=2400.0,     # mmol/m^3
    temp=15.0, sal=35.0,         # deg C, salinity
    wind=7.0,                    # m/s
    piston_model="wanninkhof2014",   # the default, as MARBL
    doses=[Dose(start_hour=0, reagent="NaOH", moles_per_kg=100e-6)],
)
df = model.run(**setup)                   # one row per 15-minute step
print(df[["hour", "ph", "pco2surf", "omega_aragonite", "alk", "uptake"]].tail())

eff = additional_uptake(model, **setup)   # runs again without the dose and compares
print(eff.efficiency.iloc[-1])            # mol CO2 per mol ALK added, so far
```

**Always compare with a no-dose run.** The undosed water also exchanges CO₂ with the air, so `uptake`
alone is not the effect of the dose.

### Run 2: a dose large enough to precipitate aragonite

The onset and growth rates are the laboratory fit from section 10, so treat the result as an illustration.

```python
from carbonate_process_model.kinetics import mineral_kinetics

aragonite = mineral_kinetics(
    "Aragonite",                                              # onset and growth: the tuned defaults
    k_a25=0.0, e_a=0.0, acid_order=0.5, k_n25=0.0, e_n=0.0,   # dissolution switched off
)
model = CarbonateBoxModel(KeiCO2PythonSolver(), cell_depth=10.0, minerals=[aragonite])
df = model.run(days=10, dic0=2100.0, alk=2400.0, temp=15.0, sal=35.0, wind=7.0,
               doses=[Dose(0, "NaOH", 3000e-6)])
print(df.omega_aragonite.max(), df.aragonite_m.iloc[-1], df.alk.iloc[-1])
```

Ω peaks at 30, about 2030 mmol/m³ of aragonite forms, and ALK ends near 1410 mmol/m³, well below its
starting 2400. Halve the dose to 1500e-6 and Ω peaks at 21, with no precipitation.

### Run 3: a brucite slurry

```python
from carbonate_process_model.coupling import ParticlePopulation, SizeDistribution, SizeResolvedParticles

brucite = ParticlePopulation("Brucite", overrides=dict(roughness=1000.0),   # placeholder
                             allow_growth=False)
particles = SizeResolvedParticles([brucite], r_min=0.5, r_max=100.0, n_bins=12)   # radii in um
model = CarbonateBoxModel(KeiCO2PythonSolver(), cell_depth=10.0, particles=particles)
df = model.run(days=5, dic0=2100.0, alk=2400.0, temp=15.0, sal=35.0, wind=7.0,
               doses=[Dose(0, "Mg(OH)2", 200e-6,
                           particles=SizeDistribution(median_radius=3.0, gsd=1.6))])
print(df[["alk", "particles_brucite_mol", "particles_brucite_export"]].tail())
```

ALK rises by 364 mmol/m³ out of a possible 410. The rest sank out of the box before dissolving.

**Efficiency of a slurry.** `additional_uptake` gives two, because not all of a slurry dissolves:

| Column | Extra CO₂ divided by | In this run, day 5 |
|---|---|---|
| `efficiency` | The *presumed* alkalinity: what the whole dose would give if it all dissolved (410 mmol/m³) | 0.022 |
| `efficiency_released` | The *actual* alkalinity: what has dissolved so far (364 mmol/m³) | 0.025 |

Use `efficiency` to judge a deployment, since undissolved slurry is a real loss. Use `efficiency_released` to
compare the chemistry with a dissolved dose. For a dissolved dose the two are the same once dosing ends.

### Run 4: a water column, with a movie

```bash
python examples/column_movie/runaway_aragonite_movie.py            # about half a minute, plus drawing
python examples/column_movie/runaway_aragonite_movie.py --redraw   # redraw the saved run only
```

To change the experiment, copy the script and edit `SCENARIO` and `DOSES` at the top.

### Run 5: a box or a water column from one file

```bash
python -m carbonate_process_model.blueprint examples/blueprint/brucite_slurry_box.yaml
python -m carbonate_process_model.blueprint examples/blueprint/brucite_slurry_column.yaml
```

A blueprint is a YAML file that says everything about the run, in the style of C-Star's. A `box` section runs the box; a
`column` section runs the column. The [box blueprint](../examples/blueprint/brucite_slurry_box.yaml) is the README's brucite
slurry run. The [column blueprint](../examples/blueprint/brucite_slurry_column.yaml) reproduces the `brucite_slurry_realistic`
movie's run exactly. Copy one and edit it to make a new run. The output is NetCDF, written to `output.location`, or without an
`output` section to `<name>.nc` beside the blueprint. Totals such as `uptake` are per m³ for the box and per m² for the column; each
variable's `units` says which.

Before it runs anything, the command checks the whole blueprint and lists every problem under the key it is at, such as
`run.windd: not an argument of CarbonateColumnModel.run; did you mean 'wind'?`. It finds misspelled entries, doses off the time
step or outside the column, unknown reagents, a `days` that isn't a whole number of steps, blank mineral constants, a changed input
file, an engine whose package isn't installed, and numbers that YAML reads as text: it reads `975e-6` as text, so write `9.75e-4`.
It doesn't run the model, so a run can still fail in ways only a run shows. From Python, `check_blueprint(blueprint, folder)`
returns that list and runs nothing, and `simulate(blueprint, folder)` returns the run's Dataset without writing it.

C-Star is getting an experimental application to run the same file. It is to clone the model at `code.commit`, check the blueprint
before its job queues, run it with `simulate`, and write the output into its own step directory, so it ignores `output`. The model ignores
C-Star's own top-level keys, `C_STAR_KEYS` in `blueprint.py` (`schema_version`, `state`, `baseline` and others). Keep every file path
under a `location` key: C-Star resolves those against the blueprint's folder, and no other.

### Run 6: hourly forcing

Make a CSV with an `hour` column plus any of `wind, temp, sal, dic, alk, po4, sio3, atm_co2,
atm_pressure, dic_background, alk_background`. Missing columns use the constant given to `run`.

```python
from carbonate_process_model.forcing import load_forcing
model = CarbonateBoxModel(KeiCO2PythonSolver(), forcing=load_forcing("my_forcing.csv"), cell_depth=20.0)
```

### How long runs take

Measured on one core of an Apple M3 laptop, with Python in Intel emulation. Native Python should be
faster.

| Run | Time |
|---|---|
| Box, no minerals, 30 days at 15 minutes | 0.3 s |
| Box, no minerals, 1 year at 1 hour | 0.9 s |
| Box, single-size aragonite, 10 days | 7–13 s |
| Box, size-resolved brucite, 12 bins, 5 days | 9 s |
| Box, size-resolved brucite, 12 bins, 30 days | 56 s |
| Column, 30 layers, 2 minerals, 5 days at 15 minutes | about 25 s, with native Python |
| Column, 40 layers, 2 minerals, 3 days at 15 minutes | about 80 s, with native Python |

A column takes roughly half an hour to three hours per simulated year, and longer when much mineral forms.

### Before you believe a result

1. Compare with a no-dose run using the same engine and settings.
2. Halve `dt`. If the answer changes, the step was too long. Fast precipitation is the usual cause.
3. With particles, try more size bins, and check that few particles collect in the largest one.
4. List the placeholders the result depends on, and vary them.

---

## 12. The open science

These questions need new data or ideas, not just more code. The main evidence so far is our analysis of
the Ringham et al. (2024) experiments, which added NaOH to 15-litre aquaria and 6000-litre tanks. The
full analysis is in
[`ringham2024_precipitation_demo.ipynb`](../examples/ringham2024/ringham2024_precipitation_demo.ipynb).

**1. When does aragonite start to form?** This is the most important question, because it sets the safe
dose.
- The experiments switch from nothing at peak Ω 27.3 to precipitation at Ω 30.0. One parameter set cannot
  match both the small loss at pH 9.9 and the large one at pH 10.0.
- Natural seawater holds particles, and a slurry adds more. Minerals can start on existing surfaces at
  lower Ω than in clear water, and **the model has no such process**. This could make it over-optimistic
  about safe doses.
- Our onset value is tuned to these experiments alone ([section 10](#10-what-is-solid-and-what-is-a-placeholder)).
- Near the discharge point, Ω is far higher than the average the model sees.

**2. How fast does aragonite grow?** The data are mostly a start and an end value, so growth rate, order,
seeds and loss can be traded against each other. Settling it needs samples during the first hours.

**3. How fast does a brucite slurry dissolve in seawater?** We multiply a laboratory rate by an unknown
roughness. Measuring the dissolution of real slurry in seawater would replace both numbers. This is
probably the most useful single experiment for slurry dosing.

**4. Does brucite protect against aragonite, or just delay it?** Brucite appeared first in some
experiments and vanished within about a day. In the model it can hold pH down, then dissolve and feed the
aragonite. The outcome depends on growth, solubility and onset values we don't have.

**5. Where did the tank's carbon come from?** In the pH 10.3 tank the model matches ALK but not pH or
DIC: the tank gained far more CO₂ than our gas exchange allows. Two explanations are untested together:
- At high pH, CO₂ reacts with OH⁻ in the surface film and enters faster. The model leaves this out.
- Brucite formed during dosing and was removed, taking alkalinity without carbon. Adding this improves the
  fit, but the test also added an extra free parameter.

If the first is right, the model also underestimates CO₂ uptake just after a large ocean dose.

**6. How do particles clump and break?** All those parameters are unconstrained, and clumping controls how
fast fine particles leave the surface.

**7. What happens to the CaCO₃ that forms?** In the model it leaves through the bottom and is gone. In
reality it may dissolve deeper, or on the seafloor, and return some alkalinity.

---

## 13. Next steps

In suggested order. Later items depend on earlier ones.

| # | Task | Done when |
|---|---|---|
| 1 | **Get set up.** Install, run the tests, work through `model_demo.ipynb`, and do runs 1–3 above | Your numbers match this guide |
| 2 | **Run the column model on real ROMS-MARBL output.** See [below](#the-column-model) | A real column loads, its depths and starting pH match ROMS's, and a dose runs |
| 3 | **Let the column follow the larger model through time.** It uses ROMS-MARBL output only as a starting condition today; see [below](#the-column-model) | A run uses many output times, and without a dose it tracks ROMS's own DIC and ALK |
| 4 | **Review the literature for rates:** brucite growth and dissolution, aragonite and calcite growth in seawater, and nucleation on particles | `rate_parameters.csv` holds sourced values or ranges |
| 5 | **Run the screening ensembles** ([section 14](#14-ensembles)) | We know which unknown rates change the conclusions, and which don't |
| 6 | **Finish the Ringham analysis:** fit the tank loss without brucite, then test faster CO₂ uptake at high pH | One explanation for the tank's carbon is favoured, or shown to be undecidable |
| 7 | **Improve the aragonite onset.** Add nucleation on existing particles, and fit to more than one data set | One set of values fits the pH 9.5–10.3 cases, or the onset has a stated uncertainty |
| 8 | **Run one year with and without precipitation,** to see its effect on CO₂ uptake | A plot of both uptake curves, with an uncertainty range |
| 9 | **Couple to MARBL in ROMS,** following [`marbl_coupling.md`](marbl_coupling.md) and [`particles_fortran_divergences.md`](particles_fortran_divergences.md) | A column in ROMS matches the Python column |

### The column model

The column model is in the package, with tests (section 9). What is left:

- **Real ROMS-MARBL output.** Only a synthetic file has been read. Put the variables listed in section 9 in one file, and compare the
  depths and pH with ROMS's own.
- **Evolution in time.** For version 0, ROMS-MARBL output is only a starting condition: this was a choice, to keep it simple.
  To follow the larger model through time:
  1. Make `load_roms_column` read a range of `ocean_time` records instead of one. ROMS's layers move with the free surface, so
     put every record on one set of depths.
  2. The column already interpolates mixing, temperature, salinity, nutrients and mixed-layer depth in time when given more than one record
     (`load_water_column` does this for other files). So this part should need no change to `column.py`.
  3. Decide what to do with ROMS's later DIC and ALK, which biology and currents change. Today they reach the column only through
     `dilution`. The choices are to relax the column toward them, or to carry only the *change* a dose makes and add it to ROMS's values at
     each time. The second keeps ROMS's biology and currents without copying them, but it is a science decision.
  4. Check it with no dose: the column should track ROMS.
- **Layer thickness.** In the NaOH test the aragonite formed changes by 1% between 1, 2 and 4 m layers, but the amount sunk out of
  the bottom changes by over 20%. Check it for your own run.
- **Very large doses are slow**, because precipitation forces short steps: a second NaOH dose of 3000 mmol/m³ took 7 minutes for 4 days.
- **Blueprints** run the box or the column. Their `code.commit` pins the model version; update it when the model changes.
  They have not been run through C-Star itself.

Keep the box: it is the one-layer test case, and the Ringham fits use it.

**Experiments to ask for**, if there is a chance to influence them:

- Dissolution of the actual slurry in seawater, with its measured size distribution.
- Hourly ALK, DIC and pH through the first day after a dose that precipitates.
- Doses that bracket the onset, repeated several times, with and without natural or slurry particles.
- The same at 5 °C and 25 °C.

---

## 14. Ensembles

An ensemble runs the model many times with different inputs. Because so many rates are unknown, **a single
run is close to meaningless, and a range of runs is the honest result.**

### What exists today

- `comparison.run_sweep`, with `grid_points` and `random_points`, sweeps **the chemistry only** across
  engines: one water sample at a time, with no time steps.
- **There is no ensemble tool for box or column runs.** The script below is a working starting point.

### Ensembles worth running

The ranges are starting suggestions, not literature values. Replace them after the review in step 4.

**A. Which unknowns matter? (do this first)**
Vary every weak parameter from section 10 at once, with about 10–20 runs per parameter, and rank their
effects. Anything that doesn't matter can be fixed and forgotten.

**B. How much alkalinity does a slurry deliver?**

| Vary | Range |
|---|---|
| Roughness | 1–1000 (log) |
| Median particle radius | 1–30 µm (log) |
| Width of the size distribution (gsd) | 1.2–2.5 |
| Mixed-layer depth | 5–100 m |
| Temperature | 0–30 °C |
| Stickiness | 0.001–1 (log) |

*Answer wanted:* the fraction of the dose that dissolves before sinking, and the largest acceptable
particle size for each mixed-layer depth.

**C. How large a dose is safe?**

| Vary | Range |
|---|---|
| Dose | 100–4000 µmol ALK/kg |
| Temperature, salinity | 0–30 °C, 28–37 |
| Starting DIC and ALK | Regional values, varied together |
| Dilution rate | 0–10 per day |
| Aragonite onset Ω_c | 20–32 |

*Answer wanted:* the dose at which 1% or 10% of the added alkalinity is lost, as a function of the onset.

**D. Does precipitation change CO₂ uptake over a year?**
Use triplets: no dose; dose without precipitation; dose with precipitation. Vary wind, mixed-layer depth,
dilution and the aragonite parameters, with seasonal forcing. A rough estimate from one case, assuming
precipitation stops after day 5, was 7% less uptake at 90 days and 42% less at one year. Treat that as
the hypothesis to test.

**E. Does brucite help or hurt?**
Vary brucite's growth rate (10⁻¹²–10⁻⁷ mol/m²/s, log), roughness, onset Ω (1.5–10) and solubility (1–10
times the calibrated value). *Answer wanted:* when brucite prevents aragonite, when it only delays it, and
when it doesn't matter.

**F. How much does the chemistry engine matter?**
Repeat a few members of C with KEI, PHREEQC and Pytzer. This should be small, and is worth confirming once.

**G. Numerical check.**
Repeat about 10 members at half the time step and twice the size bins.

### Rules that will save trouble

1. **Pair every dosed run with its own no-dose run,** using identical settings.
2. **Sample rates on a log scale.** Between 1 and 1000, 10 and 100 should be equally likely to be near.
3. **Keep fitted parameters together.** The aragonite growth rate, seeds, order and loss were fitted as a
   set. Drawing them independently produces combinations that contradict the experiments. Draw whole sets,
   for example options A, B and C in
   [`growth_by_option.json`](../examples/ringham2024/data/cache/growth_by_option.json).
4. **Report results against the aragonite onset Ω_c.** Near it, members either precipitate or don't, so an
   average over them describes neither.
5. **Don't hide failures.** Record failed members and check whether they share a cause.
6. **Save enough to repeat it:** the inputs, the random seed and the git commit.
7. **An ensemble is not a probability** unless its input ranges are. Until then say "across the range we
   tested", not "95% likely".

### A working example

This runs ensemble B in small form. We ran it as written: 16 members on 6 processes took just under
2 minutes, so 500 would take about an hour. Save it as its own file, because the `if __name__` line is
required.

```python
from concurrent.futures import ProcessPoolExecutor
from multiprocessing import get_context

import pandas as pd
from scipy.stats import qmc

from carbonate_process_model.box import CarbonateBoxModel, Dose
from carbonate_process_model.chemistry.kei_co2_python import KeiCO2PythonSolver
from carbonate_process_model.coupling import ParticlePopulation, SizeDistribution, SizeResolvedParticles

DOSE = 200e-6  # mol Mg(OH)2 per kg
RANGES = {
    "log10_roughness": (0.0, 3.0),
    "log10_radius": (0.0, 1.5),   # median radius, log10 um
    "depth": (5.0, 50.0),         # mixed-layer depth, m
    "temp": (5.0, 25.0),
    "wind": (4.0, 12.0),
}


def run_member(member):
    """One dosed run and its no-dose twin. Returns the inputs plus the answers."""
    try:
        brucite = ParticlePopulation(
            "Brucite", overrides=dict(roughness=10 ** member["log10_roughness"]), allow_growth=False)
        model = CarbonateBoxModel(
            KeiCO2PythonSolver(), cell_depth=member["depth"], dt=1800.0,
            particles=SizeResolvedParticles([brucite], r_min=0.3, r_max=200.0, n_bins=16))
        water = dict(days=3, dic0=2100.0, alk=2400.0, temp=member["temp"], sal=35.0, wind=member["wind"])
        sizes = SizeDistribution(median_radius=10 ** member["log10_radius"], gsd=1.6)
        dosed = model.run(doses=[Dose(0, "Mg(OH)2", DOSE, particles=sizes)], **water)
        base = model.run(**water)
        alk_possible = 2 * DOSE * 1.02603e6  # mmol/m^3 if all of it dissolved
        return {**member, "error": None,
                "alk_delivered": (dosed.alk.iloc[-1] - base.alk.iloc[-1]) / alk_possible,
                "extra_co2": (dosed.uptake.iloc[-1] - base.uptake.iloc[-1]) * member["depth"],  # mmol/m^2
                "max_omega_aragonite": dosed.omega_aragonite.max()}
    except Exception as exc:  # keep the failure; don't lose the ensemble
        return {**member, "error": repr(exc)}


if __name__ == "__main__":
    lows, highs = zip(*RANGES.values())
    samples = qmc.scale(qmc.LatinHypercube(d=len(RANGES), seed=1).random(16), lows, highs)
    members = [{"member": i, **dict(zip(RANGES, row))} for i, row in enumerate(samples)]
    with ProcessPoolExecutor(max_workers=6, mp_context=get_context("spawn")) as pool:
        table = pd.DataFrame(pool.map(run_member, members))
    table.to_csv("slurry_ensemble.csv", index=False)
    print(table.describe())
    print(table[list(RANGES) + ["alk_delivered"]].corr("spearman")["alk_delivered"])
```

The last line ranks which inputs go with more alkalinity delivered. Sixteen members are enough to test the
script, not to trust the ranking.

**Cost.** Box ensembles fit on a laptop or one cluster node. Column ensembles are
larger: 200 five-day columns would need about 1.5 core-hours, and 200 one-year columns 100 or more.

---

## 15. References

**Carbonate chemistry**
- Dickson (1990), *J. Chem. Thermodynamics* 22, 113: bisulfate constant.
- Lueker, Dickson & Keeling (2000), *Marine Chemistry*: $K_1$, $K_2$.
- Millero (1995), *Geochimica et Cosmochimica Acta*: $K_B$, $K_W$, $K_{Si}$.
- Millero et al. (2008), *Deep-Sea Research I*: seawater composition.
- Mucci (1983), *American Journal of Science*: aragonite and calcite solubility.
- Orr et al. (2018), *Marine Chemistry*: uncertainties.
- Weiss (1974), *Marine Chemistry*; Weiss & Price (1980), *Marine Chemistry* 8, 347: CO₂ solubility.

**Gas exchange**
- Wanninkhof (1992), *J. Geophysical Research*; Wanninkhof (2014), *Limnology & Oceanography: Methods*.
- Ho et al. (2011), *J. Geophysical Research*; Liss & Merlivat (1986).

**Minerals and particles**
- Moras et al. (2024), *Communications Earth & Environment*: brucite properties and settling.
- Palandri & Kharaka (2004), USGS Open-File Report 2004-1068: dissolution rates.
- Pokrovsky & Schott (2004), *Geochimica et Cosmochimica Acta* 68, 31: brucite dissolution.
- Ringham et al. (2024), *Biogeosciences* 21, 3551: the NaOH experiments.
- Sharqawy, Lienhard & Zubair (2010), *Desalination and Water Treatment* 16, 354: seawater viscosity.

**Other documents here**
- [`box_model.md`](box_model.md), [`particles_model.md`](particles_model.md): reference for each model.
- [`solver_deviations.md`](solver_deviations.md): every change to every engine.
- [`phreeqc_reconciliation.md`](phreeqc_reconciliation.md): why PHREEQC disagreed, and what was fixed.
- [`validation_cases.md`](validation_cases.md): the port checked against Fortran.
- [`marbl_coupling.md`](marbl_coupling.md),
  [`particles_fortran_divergences.md`](particles_fortran_divergences.md): towards the ocean model.
- [`examples/README.md`](../examples/README.md): every example.
