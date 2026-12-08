"""Anneal a 2D chiral magnet at several magnetic fields and make the figures in figures/.

    python run_demo.py          # about 1 minute on a laptop
"""
import numpy as np
import matplotlib.pyplot as plt
from matplotlib.colors import LinearSegmentedColormap
from skyrmion import ChiralMagnet

L, D, SWEEPS, SEED = 54, 0.5, 4000, 3
# colour = S^z: blue (up) -> white (in-plane) -> pink (down)
cmap = LinearSegmentedColormap.from_list("spin", ["#e0567a", "#f7f7f7", "#2f6db5"])


def draw(ax, m, title):
    sz = m.S[..., 2].T                      # transpose: x horizontal, y vertical
    ax.imshow(sz, cmap=cmap, vmin=-1, vmax=1, origin="lower", interpolation="bilinear")
    k = 2
    X, Y = np.meshgrid(np.arange(0, m.L, k), np.arange(0, m.L, k), indexing="ij")
    ax.quiver(X, Y, m.S[::k, ::k, 0], m.S[::k, ::k, 1], color="0.15", scale=36, width=0.004,
              headwidth=3, pivot="mid")
    ax.set_title(title, fontsize=11)
    ax.set_xticks([]); ax.set_yticks([])


# --- three phases -----------------------------------------------------------
fig, axes = plt.subplots(1, 3, figsize=(12, 4.3))
for ax, (B, name) in zip(axes, [(0.0, "spiral"), (0.12, "skyrmions"), (0.30, "field-polarized")]):
    m = ChiralMagnet(L=L, D=D, B=B, seed=SEED)
    m.anneal(1.0, 0.01, SWEEPS)
    draw(ax, m, f"B = {B:.2f}: {name},  Q = {m.topological_charge():.0f}")
fig.suptitle(f"2D chiral magnet, J = 1, D = {D}, L = {L} (colour: $S^z$, arrows: in-plane spin)")
fig.tight_layout()
fig.savefig("figures/phases.png", dpi=150)

# --- topological charge vs field -------------------------------------------
Bs = np.linspace(0, 0.35, 15)
Q, Mz = [], []
for B in Bs:
    m = ChiralMagnet(L=L, D=D, B=B, seed=SEED)
    m.anneal(1.0, 0.01, SWEEPS // 2)
    Q.append(abs(m.topological_charge()))
    Mz.append(m.S[..., 2].mean())
    print(f"B={B:.3f}  |Q|={Q[-1]:.0f}  <Sz>={Mz[-1]:.3f}")
fig, ax = plt.subplots(figsize=(6.2, 3.8))
ax.plot(Bs, Q, "o-", color="#2f6db5", label="|Q| (number of skyrmions)")
ax.set_xlabel("magnetic field B / J")
ax.set_ylabel("|Q|")
ax2 = ax.twinx()
ax2.plot(Bs, Mz, "s--", color="#e0567a", ms=4, label=r"$\langle S^z\rangle$")
ax2.set_ylabel(r"$\langle S^z\rangle$")
fig.legend(loc="upper left", bbox_to_anchor=(0.12, 0.88), frameon=False, fontsize=9)
ax.set_title("Skyrmions appear at intermediate fields", fontsize=11)
fig.tight_layout()
fig.savefig("figures/charge_vs_field.png", dpi=150)
print("figures written to figures/")
