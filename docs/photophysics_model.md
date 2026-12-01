# scintiPulses — Photophysics Model

This document describes the physics behind the light-emission model implemented in
[`scintiPulses.py`](../scintipulses/scintiPulses.py): how a deposited energy is turned into a
population of prompt and delayed scintillation photons, and how that population is converted
into a simulated detector pulse. It covers both the deterministic ("theoretical") illumination
function `v0` and the stochastic ("quantum", shot-noise) illumination function `v1`.

For the parameter list and the rest of the signal chain (PMT, preamplifier, shaper, digitizer),
see the main [README](../README.md).

-----

## 1. Overview

A single interaction deposits an energy $Y$ (keV) in the scintillator. This energy excites a
population of molecules to singlet ($S_n$) and triplet ($T_1$) states, which decay through two
physically distinct channels:

```mermaid
flowchart LR
    E["Deposited energy Y"] --> Sn["Excited singlet states S_n"]
    Sn -- "fast internal conversion" --> S1["S1 (relaxed singlet)"]
    Sn -. "ionisation quenching\n(Birks' kB, dense tracks)" .-> NR["non-radiative loss"]
    S1 -- "τ1 ≈ ns" --> Prompt["Prompt photons"]
    E -.-> T1["Triplet states T1\n(intersystem crossing)"]
    T1 -- "T1+T1 → S1+S0\n(TTA reservoir Ψ, η / Sa)" --> S1d["S1 (delayed)"]
    S1d -- "τ2, King–Voltz or exponential" --> Delayed["Delayed photons"]
```

Two *independent* saturating mechanisms act along the particle track, both controlled by the
local stopping power $dE/dx$, but affecting different channels:

| Mechanism | Parameter(s) | Channel affected | Physical origin |
| :--- | :--- | :--- | :--- |
| Birks ionisation quenching | `kB` | **Prompt** only | Non-radiative $S_n \to S_1$ internal conversion, enhanced at high ionisation density |
| Triplet-triplet annihilation (TTA) | `eta`, `Sa` | **Delayed** only | Fraction of the local triplet population that annihilates, $T_1+T_1\to S_1+S_0$, rather than being quenched |

These two mechanisms are **not** the same process and do not feed one another: quenched
prompt-channel energy is simply lost (as heat), it does not become delayed light. This is why
`scintiPulses` exposes them as two separate models with two separate parameter sets, rather than
coupling the delayed yield to the Birks-quenched energy.

-----

## 2. Electron stopping power model

Both saturating mechanisms above need a local ionisation-density proxy, $dE/dx(E)$, as a function
of the electron's residual energy $E$. `scintiPulses` implements this itself
(`stopping_power_electron`, no runtime dependency on external stopping-power libraries), using
two regimes:

**Relativistic Bethe formula** (valid for $E \ge 20$ keV):

$$
\left(\frac{dE}{dx}\right)_{\text{Bethe}} = \rho\left[\frac{0.1535}{\beta^2}\frac{Z}{A}\left(B_0 - 2\ln\frac{I}{m_ec^2}\right) + a_{hc}^2\,\frac{N_A Z^2 \rho\,(E+m_ec^2)}{137\,(m_ec^2)^2 A}\left(4\ln 2\gamma - \frac{4}{3}\right)\right]
$$

with $\gamma = (E+m_ec^2)/m_ec^2$, $\beta^2 = 1-1/\gamma^2$, $\tau = E/m_ec^2$, and

$$
B_0 = \ln\!\left(\frac{\tau^2(\tau+2)}{2}\right) + \frac{1+\tau^2/8-(2\tau+1)\ln 2}{(\tau+1)^2}
$$

**Joy-Luo (1989) low-energy modification** (valid below 20 keV, where Bethe's formula
diverges):

$$
\left(\frac{dE}{dx}\right)_{\text{Joy-Luo}} = \frac{0.1535}{\beta^2}\frac{Z}{A}\,\ln\!\left(\frac{1.166\,(E+kI)}{I}\right)\rho \times 1.982, \qquad k=0.85
$$

Default medium parameters (organic liquid-scintillator-like): density $\rho=0.98$ g/cm³, mean
ionisation potential $I=64.7$ eV, effective atomic number $Z=3.252$, effective mass number
$A=5.945$.

The figure below sketches the resulting curve: $dE/dx$ rises steeply as the electron slows down
(Bragg-peak-like behaviour), which is what drives *both* saturating mechanisms below.

```
 dE/dx
   ^
   |                                              *
   |                                         *
   |                                   *
   |                             *
   |                     *
   |            *  *
   |     *  *
   | *
   +---------------------------------------------------> E (residual energy)
   0                    20 keV (Bethe/Joy-Luo switch)
```

-----

## 3. Prompt fluorescence and Birks quenching

At high ionisation density, some fraction of the $S_n$ population relaxes non-radiatively
instead of feeding $S_1$ (Birks' law of ionisation quenching, J.B. Birks, *The Theory and
Practice of Scintillation Counting*, 1964). Integrated along the track, the **quenched
(light-producing) energy** is:

$$
E_q(Y) = \int_0^{Y} \frac{dE}{1 + k_B \left(\dfrac{dE}{dx}\right)(E)}
$$

implemented as `birks_quenched_energy(Y, kB, nE)` (numerical trapezoidal integration over `nE`
points). $k_B$ is the Birks constant in cm/MeV; typical organic-scintillator values are in the
range $0.006$–$0.015$ cm/MeV (default `kB=0.008`).

The mean number of **prompt** photons for an event of energy $Y$ is then

$$
N_{ph}^{\text{prompt}} =
\begin{cases}
L \cdot E_q(Y) & \text{if quenching=True} \\
L \cdot Y & \text{if quenching=False}
\end{cases}
$$

where $L$ is the scintillator light yield (photons/keV). Quenching only ever *reduces* the
prompt yield — it never adds photons anywhere else.

-----

## 4. Delayed fluorescence

The delayed channel is described by two *independent* choices: which model sets the mean
**yield** (`TTA_yield`), and which model sets the **time shape** (`TTA_kinetics`) of the
emission. Any combination of the two is valid.

### 4.1 Yield model A: TTA reservoir (`TTA_yield=True`)

The delayed light is fed by triplet states $T_1$ produced along the track, a fraction of which
later meet and annihilate ($T_1+T_1\to S_1^*+S_0$). The mean number of delayed photons is

$$
N_{ph}^{\text{delayed}} = L\,\eta\,\Psi(Y)
$$

where $\eta$ (`eta`) is a dimensionless amplitude and $\Psi(Y)$ the energy reservoir available to
delayed emission, built by integrating the ultimate triplet-triplet annihilation yield along the
track:

$$
\Psi(Y) = \int_0^{Y} \varphi_{TTA}\!\left(\frac{S(E)}{S_a}\right) dE, \qquad
\varphi_{TTA}(\beta) = 1 - \frac{\ln(1+\beta)}{\beta}
$$

implemented as `tta_reservoir(Y, Sa, nE)` and `phi_tta(beta)`, with $S(E)$ the electron stopping
power of §2.

**Origin of $\varphi_{TTA}$.** A local triplet population $T$ depleted simultaneously by
first-order quenching (rate $k_q$) and by bimolecular annihilation (rate constant $\gamma$) obeys
$dT/dt = -k_q T - \gamma T^2$. Integrating over the complete decay, the fraction of the initial
population $T_0$ lost to first-order quenching is $\ln(1+\beta)/\beta$ with $\beta=\gamma T_0/k_q$,
so the fraction that annihilates is $\varphi_{TTA}(\beta)$ (King and Voltz, 1966; Birks, 1964).
The local triplet concentration created along the track is $T_0 = \tfrac34 S/(W_{ion}A_c)$ (the
factor 3/4 is the spin-statistical triplet fraction), hence $\beta = S/S_a$ with

$$
S_a = \frac{4\,W_{ion}\,A_c\,k_q}{3\,\gamma}
$$

the stopping power at which annihilation begins to win against first-order quenching. With
literature-typical values ($W_{ion}=25$ eV, $A_c=10^{-13}$ cm², $k_q=5\times10^{6}$ s⁻¹,
$\gamma=10^{-11}$ cm³ s⁻¹), $S_a \approx 1667$ keV/cm. $\varphi_{TTA}$ saturates to 1 on dense
tracks ($\beta\gg1$: almost every triplet finds a partner) and falls off linearly as $\beta/2$ on
sparse ones.

Two properties are worth stating:

- $\Psi(Y)$ does **not** depend on $k_B$: the reservoir is a property of the particle and of the
  stopping power alone. Since Birks quenching bites hardest where the track is densest,
  $\Psi(Y)/E_q(Y)$ falls with energy, so the delayed light is weighted towards low-energy,
  high-LET electrons, as expected of a bimolecular process concentrated on dense tracks. (If the
  delayed reservoir were proportional to $E_q$, the delayed light would be a fixed fraction of the
  prompt light, which is model B below.)
- In the fully saturated limit $S_a\to0$, $\varphi_{TTA}\to1$ and $\Psi(Y)=Y$, the linear reservoir
  of Dutsov et al. (2021). `Sa=0` (the default) selects this limit directly, without the
  integral. It requires none of the triplet-kinetics constants $k_q$, $\gamma$ and $A_c$.

### 4.2 Yield model B: fixed-fraction model (`TTA_yield=False`, default)

The delayed yield is a fixed fraction of the prompt yield:

$$
N_{ph}^{\text{delayed}} = p_2 \cdot N_{ph}^{\text{prompt}}
$$

Combined with exponential kinetics, this is the double-exponential model validated against TDCR
measurements with the default parameters ($p_2=0.10$, $\tau_2=120$ ns).

### 4.3 Kinetics: exponential vs. King–Voltz

The *time shape* of the delayed emission is set independently by the `TTA_kinetics` flag, and can
be paired with either yield model above. Each law is given by its arrival density $f(t)$ and its
capture fraction $F(t)=\int_0^t f$, the fraction of the delayed light emitted within a time $t$
of the interaction (e.g. a coincidence resolving time $\tau_r$):

- **`TTA_kinetics=False`** (default): plain exponential decay, time constant $\tau_2$ — the
  classic "double exponential" pulse model (prompt + delayed, both exponential):

$$
f_{\text{delayed}}(t) = \frac{1}{\tau_2}\,e^{-t/\tau_2}, \qquad F_{\text{delayed}}(t) = 1-e^{-t/\tau_2}
$$

- **`TTA_kinetics=True`**: the King–Voltz arrival law of delayed fluorescence controlled by the
  diffusion of triplets that must meet (King and Voltz, 1966; Dutsov et al., 2021). The emission
  is a power law decaying as $t^{-3/2}$ rather than an exponential:

$$
f_{\text{delayed}}(t) = \frac{1}{2\tau_2}\left(1+\frac{t}{\tau_2}\right)^{-3/2}, \qquad
F_{\text{delayed}}(t) = 1-\left(1+\frac{t}{\tau_2}\right)^{-1/2}
$$

  Here $\tau_2$ is the reference time $\tau_d$ of the law: a shape parameter, not a measurable
  decay time. The law does not vanish at $t=0$, as a process with a genuine rise time must; this
  defect is negligible beyond a few tens of ns. Its tail is very heavy (the mean arrival time is
  infinite): 10 % of the delayed light still arrives after $100\,\tau_2$, so a frame of duration
  `tN` captures only the fraction $F_{\text{delayed}}(t_N)$.

```
 intensity (log scale)
   ^
   |  \
   |   \___                         exponential  e^(-t/τ2)
   |       \‾‾--__
   |        \      ‾‾--__
   |         \            ‾‾--__
   |          \.                  ‾‾--__
   |            ' .                       ‾‾--__          King–Voltz  (1+t/τ2)^-3/2
   |               ' - .  _                        ‾‾--__
   |                      ' - . _ _                       ‾‾--
   +------------------------------------------------------------> t
   0        τ2        2τ2        5τ2       10τ2
```

The full event illumination function combines both channels:

$$
g(t) = \frac{N_{ph}^{\text{prompt}}}{\tau_1}\,e^{-t/\tau_1} \;+\; N_{ph}^{\text{delayed}} \cdot f_{\text{delayed}}(t)
$$

The deterministic output `v0` accumulates, for each event shifted to its arrival time, the
expected number of photons emitted in each sample $[t_i, t_{i+1})$, i.e. the drop of the survival
function over the sample, $N_{ph}^{\text{prompt}}\big[S_1(t_i)-S_1(t_{i+1})\big] +
N_{ph}^{\text{delayed}}\big[S_2(t_i)-S_2(t_{i+1})\big]$. It is therefore exactly the mean of the
stochastic output of §5, and light emitted after the end of the frame is not counted.

-----

## 5. From continuous rates to discrete stochastic photon counts

The deterministic curve $g(t)$ above gives the *expected* photon rate. The stochastic
("quantum illumination", shot-noise) output `v1` instead simulates the actual discrete photon
arrivals, event by event, via a two-step procedure common to both channels:

1. **Draw the total number of excited states** for the channel (prompt or delayed), from the
   mean computed in Sections 3–4:
   - Fano factor $F=1$ (default): Poisson statistics, $n_s \sim \text{Poisson}(\mu)$.
   - $F \ne 1$: sub/super-Poissonian statistics via a normal distribution truncated at zero,
     $n_s \sim \mathcal N(\mu, F\mu)\big|_{n_s\ge 0}$, then rounded to the nearest non-negative
     integer (needed so that the depletion loop below can reach *exactly* zero).

2. **Deplete that population bin-by-bin** at the sampling rate, using a *hazard function*
   $h(t,\Delta t)$ giving the probability that a remaining excited state transitions to a photon
   during the interval $[t,t+\Delta t)$:

$$
n_p(t) \sim \text{Binomial}\big(n_s(t),\, h(t,\Delta t)\big), \qquad n_s(t+\Delta t) = n_s(t) - n_p(t)
$$

   The photons produced in each interval are then shared across `nChannel` detectors
   (`Multinomial`) and thinned once more by the photon-to-charge quantum efficiency `rendQ`
   (`Binomial`) to give the detected charge.

The hazard function is obtained analytically from the survival function $S(t)=\int_t^\infty
f(t')\,dt'$ of the corresponding continuous kinetics, $h(t,\Delta t) = 1 - S(t+\Delta t)/S(t)$:

| Channel | Kinetics | Survival $S(t)$ | Hazard $h(t,\Delta t)$ |
| :--- | :--- | :--- | :--- |
| Prompt | exponential, $\tau_1$ | $e^{-t/\tau_1}$ | $1-e^{-\Delta t/\tau_1}$ (constant) |
| Delayed, `TTA_kinetics=False` | exponential, $\tau_2$ | $e^{-t/\tau_2}$ | $1-e^{-\Delta t/\tau_2}$ (constant) |
| Delayed, `TTA_kinetics=True` | King–Voltz, $\tau_2$ | $(1+t/\tau_2)^{-1/2}$ | $1-\sqrt{\dfrac{\tau_2+t}{\tau_2+t+\Delta t}}$ (time-varying) |

The prompt channel and the exponential delayed kinetics (`TTA_kinetics=False`) are memoryless, so
their hazard is a single constant computed once per call. The King–Voltz delayed kinetics
(`TTA_kinetics=True`) is **not** memoryless — its hazard grows smaller as $t$ increases (the
surviving triplet population is thinning out and becoming less likely to react per unit time), so
it is recomputed at every simulated time step. This choice of kinetics is independent of which
yield model (§4.1 vs §4.2) supplied `Nph_delayed`. The delayed population is depleted only up to
the end of the frame: photons emitted later are not recorded, and the heavy King–Voltz tail would
otherwise need of the order of $\tau_2 n_s^2$ steps to empty it.

This binomial-thinning construction reproduces the continuous kinetics *exactly* in expectation
over many repetitions — it is the discrete-time equivalent of sampling from the corresponding
inhomogeneous Poisson process.

-----

## 6. Where this fits in the full signal chain

The photon populations derived above are only the first stage of the full simulation. The rest
of the chain (charge conversion, PMT anode, electronic noise, preamplifier, shaper, digitizer) is
documented in the main [README](../README.md); the diagram below places this document's scope in
context.

```mermaid
flowchart LR
    A["Y: deposited energy (keV)"] --> B["§3-4: prompt + delayed\nphoton populations"]
    B --> C["§5: stochastic photon\narrival simulation (v1)"]
    C --> D["Charge → voltage\n(PMT anode, v4)"]
    D --> E["Electronic noise\n(v5)"]
    E --> F["Preamplifier\n(v6)"]
    F --> G["Fast amplifier\n(v7)"]
    G --> H["Digitizer\n(v8)"]
    B -.->|deterministic curve| I["v0"]
```

-----

## 7. Symbol summary

| Symbol | Code name | Meaning | Units |
| :--- | :--- | :--- | :--- |
| $Y$ | `Y` | Deposited energy per event | keV |
| $L$ | `L` | Scintillation light yield | photons/keV |
| $dE/dx$ | `stopping_power_electron` | Electron stopping power | MeV/cm |
| $k_B$ | `kB` | Birks constant (prompt quenching) | cm/MeV |
| $E_q$ | `birks_quenched_energy` | Birks-quenched (light-producing) energy | keV |
| $\eta$ | `eta` | Delayed-fluorescence amplitude (fraction of $\Psi$) | — |
| $S_a$ | `Sa` | Saturation stopping power of $\varphi_{TTA}$ (0: linear reservoir) | keV/cm |
| $\varphi_{TTA}$ | `phi_tta` | Ultimate triplet-triplet annihilation yield | — |
| $\Psi$ | `tta_reservoir` | Energy reservoir available to delayed emission | keV |
| $\tau_1$ | `tau1` | Prompt decay time | s |
| $\tau_2$ | `tau2` | Delayed decay time (exponential) or King–Voltz reference time $\tau_d$ | s |
| $p_2$ | `p2` | Delayed fraction of the prompt yield (`TTA_yield=False` only) | — |
| $F$ | `F` | Fano factor | — |

-----

## 8. References

- J.B. Birks, *The Theory and Practice of Scintillation Counting*, Pergamon Press, 1964.
- T.A. King, R. Voltz, "The time dependence of scintillation intensity in aromatic materials",
  *Proc. R. Soc. Lond. A* 289, 424–439 (1966).
- C. Dutsov, P. Cassette, K. Mitev, B. Sabot, "In quest of the optimal coincidence resolving time
  in TDCR LSC", *Nucl. Instrum. Methods Phys. Res. A* (2021).
- D.C. Joy, S. Luo, "An empirical stopping power relationship for low-energy electrons",
  *Scanning* 11, 176–180 (1989).
- ASTAR/ESTAR (NIST), stopping-power reference data: https://dx.doi.org/10.18434/T4NC7P
