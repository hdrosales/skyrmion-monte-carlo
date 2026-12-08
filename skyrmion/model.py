"""2D chiral magnet on an L x L square lattice (periodic boundaries), classical unit spins S_i:

    H = -J sum_<ij> S_i . S_j  +  D sum_i sum_{d = x, y} d . (S_i x S_{i+d})  -  B sum_i S_i^z

The Dzyaloshinskii-Moriya (DMI) term with the bond vector d along the bond favours Bloch-type twists;
J = 1 sets the energy unit and k_B = 1. Spins are updated with the exact heat-bath rule on the two
sublattices of a checkerboard (fully vectorized with NumPy).
"""
import numpy as np


class ChiralMagnet:
    def __init__(self, L=54, J=1.0, D=0.5, B=0.1, seed=None):
        self.L, self.J, self.D, self.B = L, J, D, B
        self.rng = np.random.default_rng(seed)
        v = self.rng.normal(size=(L, L, 3))
        self.S = v / np.linalg.norm(v, axis=-1, keepdims=True)
        i, j = np.indices((L, L))
        self._masks = [((i + j) % 2 == c) for c in (0, 1)]

    # ------------------------------------------------------------------ fields
    def local_field(self):
        """Effective field h_i such that the energy of spin i is -S_i . h_i."""
        S, J, D = self.S, self.J, self.D
        xp, xm = np.roll(S, -1, 0), np.roll(S, 1, 0)   # neighbours along x (axis 0)
        yp, ym = np.roll(S, -1, 1), np.roll(S, 1, 1)   # neighbours along y (axis 1)
        h = J * (xp + xm + yp + ym)
        ex, ey = np.array([1.0, 0, 0]), np.array([0, 1.0, 0])
        # D d.(S_i x S_j) = D S_i.(S_j x d)  for the bond to the right,
        # and D d.(S_j x S_i) = -D S_i.(S_j x d) for the bond to the left
        h -= D * (np.cross(xp, ex) - np.cross(xm, ex) + np.cross(yp, ey) - np.cross(ym, ey))
        h[..., 2] += self.B
        return h

    def energy(self):
        """Total energy."""
        return float(-0.5 * np.sum(self.S * (self.local_field() + np.array([0, 0, self.B]))))

    # ---------------------------------------------------------------- dynamics
    def _heat_bath(self, h, beta):
        """Draw new spins from P(S) ~ exp(beta S.h), exactly."""
        hn = np.linalg.norm(h, axis=-1)
        bh = np.maximum(beta * hn, 1e-12)
        u = self.rng.random(hn.shape)
        cos_t = 1.0 + np.log(1.0 - u * (1.0 - np.exp(-2.0 * bh))) / bh
        cos_t = np.clip(cos_t, -1.0, 1.0)
        sin_t = np.sqrt(1.0 - cos_t ** 2)
        phi = 2 * np.pi * self.rng.random(hn.shape)
        z = h / np.maximum(hn, 1e-12)[..., None]                       # new spin is built around h
        a = np.where(np.abs(z[..., :1]) < 0.9, np.array([1.0, 0, 0]), np.array([0, 1.0, 0]))
        x = np.cross(z, a); x /= np.linalg.norm(x, axis=-1, keepdims=True)
        y = np.cross(z, x)
        return cos_t[..., None] * z + (sin_t * np.cos(phi))[..., None] * x + (sin_t * np.sin(phi))[..., None] * y

    def sweep(self, T):
        beta = 1.0 / T
        for mask in self._masks:
            h = self.local_field()
            new = self._heat_bath(h, beta)
            self.S[mask] = new[mask]

    def anneal(self, T_start=1.0, T_end=0.01, sweeps=3000):
        """Cool down geometrically from T_start to T_end."""
        for T in np.geomspace(T_start, T_end, sweeps):
            self.sweep(T)

    # -------------------------------------------------------------- topology
    def topological_charge(self):
        """Integer topological charge Q (Berg-Luescher: signed solid angles of lattice triangles / 4 pi).
        Each skyrmion contributes |Q| = 1."""
        S = self.S
        s1, s2, s3 = S, np.roll(S, -1, 0), np.roll(np.roll(S, -1, 0), -1, 1)
        s4 = np.roll(S, -1, 1)

        def omega(a, b, c):
            num = np.sum(a * np.cross(b, c), axis=-1)
            den = 1 + np.sum(a * b, -1) + np.sum(b * c, -1) + np.sum(c * a, -1)
            return 2 * np.arctan2(num, den)

        return float((omega(s1, s2, s3) + omega(s1, s3, s4)).sum() / (4 * np.pi))
