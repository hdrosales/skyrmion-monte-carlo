# Magnetic skyrmions with Monte Carlo — a minimal Python example

A classical spin model where **skyrmions** — small, topologically protected whirls of magnetization —
appear by themselves when you cool the system in a magnetic field.

![Spiral, skyrmion and field-polarized states](figures/phases.png)

## The model

Classical unit spins $\mathbf S_i$ on an $L\times L$ square lattice with periodic boundaries:

$$H=-J\sum_{\langle ij\rangle}\mathbf S_i\cdot\mathbf S_j
\;+\;D\sum_i\sum_{\hat d=\hat x,\hat y}\hat d\cdot\left(\mathbf S_i\times\mathbf S_{i+\hat d}\right)
\;-\;B\sum_i S_i^z$$

* $J$: ferromagnetic exchange (sets the energy unit, $J=1$).
* $D$: Dzyaloshinskii–Moriya interaction, present when inversion symmetry is broken. It prefers neighbouring
  spins to twist, with a period $\lambda\approx 2\pi/\arctan(D/J)$ sites ($\approx 13.5$ for $D=0.5$).
* $B$: magnetic field along $z$.

Competition between the three gives a **spiral** at $B=0$, **skyrmions** at intermediate fields and a
**field-polarized** ferromagnet at strong fields.

## Quick start

```bash
pip install -r requirements.txt
python run_demo.py        # about 1 minute; writes the two figures in figures/
```

![Number of skyrmions and magnetization vs field](figures/charge_vs_field.png)

## Use it from Python

```python
from skyrmion import ChiralMagnet

m = ChiralMagnet(L=54, D=0.5, B=0.12, seed=0)
m.anneal(T_start=1.0, T_end=0.01, sweeps=4000)   # slow cooling
print(m.topological_charge())                    # ≈ minus the number of skyrmions
print(m.energy() / m.L**2)
```

## How it works

* **Heat-bath updates.** Each spin feels an effective field $\mathbf h_i=-\partial H/\partial\mathbf S_i$.
  The new spin is drawn exactly from $P(\mathbf S)\propto e^{\mathbf S\cdot\mathbf h_i/T}$.
  Spins on the two colours of a checkerboard are updated alternately, all at once with NumPy.
* **Simulated annealing.** The temperature goes down geometrically from $T=1$ to $T=0.01$.
* **Topological charge.** $Q=\frac1{4\pi}\sum\Omega$, where $\Omega$ is the solid angle spanned by the three
  spins of each lattice triangle (Berg–Lüscher). It is an integer: each skyrmion adds $|Q|=1$.

A quick anneal leaves defects. Cool more slowly (more `sweeps`) or use a larger `L` and the skyrmions
order into a triangular crystal.

## Ideas to explore

* Reverse the field ($B<0$): the skyrmions reverse too and $Q$ changes sign.
* Swap the DMI to the Néel type ($\hat d\to\hat z\times\hat d$) and look at the in-plane arrows.
* Track $Q$ while heating: skyrmions survive up to a finite temperature.

---
Part of a set of small, readable physics simulations by [H. Diego Rosales](https://diegorosales.ar)
(CONICET & UNLP), who works on skyrmions and frustrated magnetism. An interactive version, including
skyrmion motion driven by electric currents, runs in the browser at
[diegorosales.ar/simulations](https://diegorosales.ar/simulations.html).
