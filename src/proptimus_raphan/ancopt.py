import numpy as np
import scipy.linalg
from ase.constraints import FixAtoms
from ase.units import Bohr, Hartree
from scipy.linalg.blas import dsyr, dsymv
from scipy.sparse.linalg import LinearOperator, eigsh
from scipy.spatial import cKDTree


ANC_MAX_STEP = 0.2  # A, maximum displacement of one atom per step
ANC_MIN_EIGENVALUE = 2.0  # eV/A^2, lower bound of model Hessian eigenvalues
ANC_DENSE_LIMIT = 1500  # above this dimension the RFO eigenproblem is solved iteratively (Lanczos)

# Lindh model Hessian (Lindh, Bernhardsson, Karlstrom, Malmqvist, Chem. Phys. Lett. 241 (1995) 423)
# Units: positions in bohr, Hessian in Eh/bohr^2.
LINDH_K_R, LINDH_K_PHI, LINDH_K_TAU = 0.45, 0.15, 0.005
LINDH_ALPHA = np.array([[1.0000, 0.3949, 0.3949], [0.3949, 0.2800, 0.2800], [0.3949, 0.2800, 0.2800]])
LINDH_R_REF = np.array([[1.35, 2.10, 2.53], [2.10, 2.87, 3.40], [2.53, 3.40, 3.40]])


class _HessianAccumulator:
    def __init__(self, n, active):
        local = -np.ones(n, dtype=np.int64)
        local[np.nonzero(active)[0]] = np.arange(active.sum())
        self.local, self.dim = local, 3 * int(active.sum())
        self.flat, self.weight = [], []

    def add(self, atoms, B, k):
        """atoms (T, m), B (T, m, 3), k (T,): H += sum_t k_t b_t b_t^T (restricted to the active block)."""
        if len(k) == 0:
            return
        T, m = atoms.shape
        loc = self.local[atoms]  # (T, m), -1 = not active
        idx = (3 * loc[:, :, None] + np.arange(3)).reshape(T, 3 * m)
        keep_c = (np.repeat(loc, 3, axis=1) >= 0)
        b = B.reshape(T, 3 * m)
        w = k[:, None, None] * b[:, :, None] * b[:, None, :]
        mask = keep_c[:, :, None] & keep_c[:, None, :]
        rows = np.broadcast_to(idx[:, :, None], w.shape)[mask]
        cols = np.broadcast_to(idx[:, None, :], w.shape)[mask]
        self.flat.append(rows * self.dim + cols)
        self.weight.append(w[mask])

    def matrix(self):
        if not self.flat:
            return np.zeros((self.dim, self.dim))
        flat = np.concatenate(self.flat)
        weight = np.concatenate(self.weight)
        return np.bincount(flat, weights=weight, minlength=self.dim * self.dim).reshape(self.dim, self.dim)


def _expand_neighbours(src_rows, starts, dst):
    """For every entry r in src_rows, list all neighbours of r: returns (owner position, neighbour)."""
    deg = starts[src_rows + 1] - starts[src_rows]
    owner = np.repeat(np.arange(len(src_rows)), deg)
    offs = np.arange(deg.sum()) - np.repeat(np.cumsum(deg) - deg, deg)
    return owner, dst[starts[src_rows][owner] + offs]


def lindh_hessian(numbers, xyz, active, rho_cut=1e-3, r_max=6.0):
    """Lindh model Hessian of the active atoms (active-active block only)."""
    n = len(numbers)
    z = np.asarray(numbers)
    rows = np.where(z <= 2, 0, np.where(z <= 10, 1, 2))
    act = np.asarray(active, bool)
    acc = _HessianAccumulator(n, act)
    pairs = cKDTree(xyz).query_pairs(r_max / Bohr, output_type="ndarray")
    if len(pairs) == 0:
        return acc.matrix()
    i, j = pairs[:, 0], pairs[:, 1]
    r2 = ((xyz[i] - xyz[j]) ** 2).sum(1)
    rho = np.exp(LINDH_ALPHA[rows[i], rows[j]] * (LINDH_R_REF[rows[i], rows[j]] ** 2 - r2))
    keep = rho > rho_cut
    i, j, rho = i[keep], j[keep], rho[keep]
    rho_matrix = np.zeros((n, n))
    rho_matrix[i, j] = rho
    rho_matrix[j, i] = rho

    # stretches
    m = act[i] | act[j]
    a, b = i[m], j[m]
    d = xyz[a] - xyz[b]
    u = d / np.linalg.norm(d, axis=1)[:, None]
    acc.add(np.stack([a, b], 1), np.stack([u, -u], 1), LINDH_K_R * rho[m])

    # neighbour lists (CSR of directed pairs)
    src = np.concatenate([i, j])
    dst = np.concatenate([j, i])
    order = np.argsort(src, kind="stable")
    src, dst = src[order], dst[order]
    starts = np.searchsorted(src, np.arange(n + 1))
    near = act.copy()
    near[src[act[dst]]] = True

    # bends a-b-c (centre b, a<c)
    centres = np.nonzero(near)[0]
    own, nb = _expand_neighbours(centres, starts, dst)
    deg = np.bincount(own, minlength=len(centres))
    first = np.cumsum(deg) - deg
    pair_owner = np.repeat(np.arange(len(centres)), deg * deg)
    pos = np.arange((deg * deg).sum()) - np.repeat(np.cumsum(deg * deg) - deg * deg, deg * deg)
    dsel = np.repeat(deg, deg * deg)
    A = nb[first[pair_owner] + pos // np.maximum(dsel, 1)]
    C = nb[first[pair_owner] + pos % np.maximum(dsel, 1)]
    Bc = centres[pair_owner]
    m = A < C
    A, Bc, C = A[m], Bc[m], C[m]
    if len(A):
        k = LINDH_K_PHI * rho_matrix[A, Bc] * rho_matrix[Bc, C]
        m = (k > LINDH_K_PHI * rho_cut) & (act[A] | act[Bc] | act[C])
        A, Bc, C, k = A[m], Bc[m], C[m], k[m]
        uu = xyz[A] - xyz[Bc]
        vv = xyz[C] - xyz[Bc]
        lu = np.linalg.norm(uu, axis=1)[:, None]
        lv = np.linalg.norm(vv, axis=1)[:, None]
        uu, vv = uu / lu, vv / lv
        cos = np.clip((uu * vv).sum(1), -1, 1)[:, None]
        sin = np.sqrt(np.maximum(1 - cos ** 2, 1e-8))
        ga = (cos * uu - vv) / (lu * sin)
        gc = (cos * vv - uu) / (lv * sin)
        acc.add(np.stack([A, Bc, C], 1), np.stack([ga, -ga - gc, gc], 1), k)

    # torsions a-b-c-d over bonds b-c (b<c) touching the active neighbourhood
    bm = near[i] | near[j]
    tb, tc = i[bm], j[bm]
    db = starts[tb + 1] - starts[tb]
    dc = starts[tc + 1] - starts[tc]
    tot = db * dc
    owner = np.repeat(np.arange(len(tb)), tot)
    pos = np.arange(tot.sum()) - np.repeat(np.cumsum(tot) - tot, tot)
    dcs = np.maximum(dc[owner], 1)
    a = dst[starts[tb][owner] + pos // dcs]
    d_ = dst[starts[tc][owner] + pos % dcs]
    b, c = tb[owner], tc[owner]
    m = (a != c) & (d_ != b) & (a != d_)
    a, b, c, d_ = a[m], b[m], c[m], d_[m]
    if len(a):
        k = LINDH_K_TAU * rho_matrix[a, b] * rho_matrix[b, c] * rho_matrix[c, d_]
        m = (k > LINDH_K_TAU * rho_cut) & (act[a] | act[b] | act[c] | act[d_])
        a, b, c, d_, k = a[m], b[m], c[m], d_[m], k[m]
        F = xyz[a] - xyz[b]
        G = xyz[b] - xyz[c]
        Hv = xyz[d_] - xyz[c]
        Av = np.cross(F, G)
        Bv = np.cross(Hv, G)
        A2 = (Av ** 2).sum(1)
        B2 = (Bv ** 2).sum(1)
        lg = np.linalg.norm(G, axis=1)
        ok = (A2 > 1e-8) & (B2 > 1e-8)
        F, G, Hv, Av, Bv, A2, B2, lg, k = F[ok], G[ok], Hv[ok], Av[ok], Bv[ok], A2[ok], B2[ok], lg[ok], k[ok]
        a, b, c, d_ = a[ok], b[ok], c[ok], d_[ok]
        FG = (F * G).sum(1)
        HG = (Hv * G).sum(1)
        ga = -(lg / A2)[:, None] * Av
        gd = (lg / B2)[:, None] * Bv
        gb = (lg / A2)[:, None] * Av + (FG / (A2 * lg))[:, None] * Av - (HG / (B2 * lg))[:, None] * Bv
        gc = -(lg / B2)[:, None] * Bv - (FG / (A2 * lg))[:, None] * Av + (HG / (B2 * lg))[:, None] * Bv
        acc.add(np.stack([a, b, c, d_], 1), np.stack([ga, gb, gc, gd], 1), k)
    return acc.matrix()


def ancopt(atoms, fmax, steps, trajectory=None):
    """ANCopt-like optimiser of ASE atoms (with calculator); atoms fixed by FixAtoms are not moved.
    Lindh model Hessian of the free atoms (eigenvalues bounded from below) as the initial Hessian,
    rational function optimisation (RFO) steps, per-atom step limit and BFGS Hessian updates.
    With fixed atoms removed the free-atom Hessian has no translational/rotational modes, so working in its
    eigenbasis (ANC) is equivalent to Cartesian free coordinates.
    With trajectory (file path), the structure of every step (the starting one included) is written there
    as multi-frame xyz with energy (Eh) and the largest force (eV/A) in the comment line (as xtbopt.log of xtb).
    Returns (converged, number_of_steps)."""
    free = np.ones(len(atoms), dtype=bool)
    for constraint in atoms.constraints:
        if isinstance(constraint, FixAtoms):
            free[constraint.index] = False
    n_free = int(free.sum())
    dim = 3 * n_free
    numbers = atoms.get_atomic_numbers()
    positions = atoms.get_positions()

    symbols = atoms.get_chemical_symbols()
    trajectory_file = open(trajectory, "w") if trajectory is not None else None

    def forces_of(positions):
        atoms.set_positions(positions)
        forces = atoms.get_forces()
        if trajectory_file is not None:
            largest_force = np.sqrt((forces[free] ** 2).sum(1)).max() if n_free else 0.0
            trajectory_file.write(f"{len(symbols)}\n energy: {atoms.get_potential_energy() / Hartree:.12f} fmax: {largest_force:.6f}\n")
            trajectory_file.writelines(f"{symbol:2s} {x:14.8f} {y:14.8f} {z:14.8f}\n" for symbol, (x, y, z) in zip(symbols, positions))
        return forces[free].ravel()

    def model_hessian(positions):
        """Lindh model Hessian of the free atoms (eV/A^2), eigenvalues bounded from below.
        Fortran-ordered; only its upper triangle is kept up to date by the in-place updates."""
        Hm = lindh_hessian(numbers, positions / Bohr, active=free) * (Hartree / Bohr ** 2)
        if dim <= ANC_DENSE_LIMIT:
            eigval, eigvec = np.linalg.eigh(Hm)
            Hm = (eigvec * np.maximum(eigval, ANC_MIN_EIGENVALUE)) @ eigvec.T
        else:  # large systems: shift instead of eigendecomposition (Lindh Hessian is positive semidefinite)
            Hm[np.diag_indices(dim)] += ANC_MIN_EIGENVALUE
        return np.asfortranarray(Hm)

    def bfgs_update(H, s, y):
        """In-place BFGS update of the upper triangle: H += y y^T/(y.s) - Hs Hs^T/(s.Hs)."""
        ys = y @ s
        if ys <= 1e-10:
            return H
        Hs = dsymv(1.0, H, s, lower=0)
        H = dsyr(1.0 / ys, y, a=H, lower=0, overwrite_a=True)
        H = dsyr(-1.0 / (s @ Hs), Hs, a=H, lower=0, overwrite_a=True)
        return H

    H = model_hessian(positions)
    x = positions[free].ravel().copy()
    f = forces_of(positions)
    n_steps = 0
    converged = bool(np.sqrt((f.reshape(-1, 3) ** 2).sum(1)).max() < fmax)
    dense = dim <= ANC_DENSE_LIMIT
    if dense:
        augmented = np.zeros((dim + 1, dim + 1))
    v_previous = None
    while not converged and n_steps < steps:
        g = -f
        # RFO step: lowest eigenpair of the augmented Hessian
        if dense:
            augmented[:dim, :dim] = H
            augmented[:dim, dim] = g
            augmented[dim, :dim] = g
            augmented[dim, dim] = 0.0
            _, v = scipy.linalg.eigh(augmented, subset_by_index=[0, 0], lower=False)
            v = v[:, 0]
        else:
            operator = LinearOperator((dim + 1, dim + 1), dtype=float,
                                      matvec=lambda z: np.concatenate([dsymv(1.0, H, z[:dim], lower=0) + g * z[dim], [g @ z[:dim]]]))
            _, v = eigsh(operator, k=1, which="SA", v0=v_previous, tol=1e-6)
            v = v[:, 0]
            v_previous = v
        s = v[:dim] / v[dim] if abs(v[dim]) > 1e-8 else -g / np.maximum(np.abs(np.diag(H)), ANC_MIN_EIGENVALUE)
        longest = np.sqrt((s.reshape(-1, 3) ** 2).sum(1)).max()
        if longest > ANC_MAX_STEP:
            s *= ANC_MAX_STEP / longest
        x_new = x + s
        positions[free] = x_new.reshape(-1, 3)
        f_new = forces_of(positions)
        n_steps += 1
        H = bfgs_update(H, s, f - f_new)
        x, f = x_new, f_new
        converged = bool(np.sqrt((f.reshape(-1, 3) ** 2).sum(1)).max() < fmax)
    if trajectory_file is not None:
        trajectory_file.close()
    return converged, n_steps


# L-ANCopt of xtb 6.7.1 (relaxation_engine.f90: l_ancopt, lbfgs_relax, lbfgs_step; optimizer.f90: get_optthr),
# default settings of "xtb --opt" (optimisation level normal) with GFN-FF. Atomic units (Eh, bohr) inside.
LANC_E_THR = 5.0e-6  # Eh, energy change (optimisation level normal)
LANC_G_THR = 1.0e-3  # Eh/bohr, norm of the gradient in ANC (optimisation level normal)
LANC_MICRO_CYCLE = 20  # lifetime of the ANC (Hessian reset), grows by factor 1.1 up to 2 * LANC_MICRO_CYCLE
LANC_MEMORY = 20  # L-BFGS images
LANC_MAX_DISPLACEMENT = 1.0  # bohr, maximum length of one step (norm in ANC)
LANC_HMAX = 5.0  # Eh/bohr^2, upper eigenvalue cutoff of the model Hessian


def _lbfgs_step(iteration, memory, gradient, glast, displacement, hdiag, s, y, rho, a):
    """xtb lbfgs_step (including its indexing), returns the new displacement."""
    this = (iteration - 1) % memory
    s[:, this] = displacement
    y[:, this] = gradient - glast
    rho[this] = 1.0 / max(abs(s[:, this] @ y[:, this]), np.finfo(float).eps)
    q = gradient.copy()
    for mem in range(iteration, max(1, iteration - memory) - 1, -1):
        i = (mem - 1) % memory
        a[i] = rho[i] * (s[:, i] @ q)
        q -= a[i] * y[:, i]
    d = hdiag * q
    for mem in range(max(1, iteration - memory), iteration + 1):
        i = (mem - 1) % memory
        b = rho[i] * (y[:, i] @ d)
        d += s[:, i] * (a[i] - b)
    return -d


def _rf_step_diagonal(eigenvalues, gradient):
    """Rational function step for a diagonal Hessian: lowest root mu of mu = -sum g_i^2 / (lambda_i - mu)."""
    g2 = gradient ** 2
    upper = eigenvalues.min()
    lower = upper - 1.0
    while lower + (g2 / (eigenvalues - lower)).sum() > 0:  # f(mu) = mu + sum g^2/(lambda - mu) is increasing below min(lambda)
        lower = upper - 2 * (upper - lower)
    for _ in range(200):  # bisection
        mu = 0.5 * (lower + upper)
        if mu + (g2 / (eigenvalues - mu)).sum() > 0:
            upper = mu
        else:
            lower = mu
    return -gradient / (eigenvalues - 0.5 * (lower + upper))


def l_ancopt(atoms, maxcycle=None):
    """Port of the xtb L-ANC optimiser for ASE atoms with a GFN-FF calculator; atoms fixed by FixAtoms are not moved.
    Approximate normal coordinates (eigenvectors of the model Hessian of the free atoms, eigenvalues clamped to
    [hlow, hmax]) are rebuilt every micro cycle; in them the first step is a rational function step and the
    following ones are L-BFGS steps with the inverse eigenvalues as the initial inverse Hessian.
    Converged when the energy decreased by less than LANC_E_THR and the gradient norm is below LANC_G_THR.
    Difference from xtb: the generic Lindh model Hessian is used instead of the GFN-FF topology-based one
    (gff_ddvopt), which is not accessible from Python; it only changes the preconditioning.
    Returns (converged, number_of_steps)."""
    free = np.ones(len(atoms), dtype=bool)
    for constraint in atoms.constraints:
        if isinstance(constraint, FixAtoms):
            free[constraint.index] = False
    n_atoms = len(atoms)
    nvar = 3 * int(free.sum())
    numbers = atoms.get_atomic_numbers()
    if maxcycle is None:
        maxcycle = min(max(3 * n_atoms, 200), 10000)
    hlow = 0.02  # xtb with GFN-FF
    if n_atoms > 2000:
        hlow = min(0.02 + (n_atoms - 2000) * 5.0e-6, 0.05)
    positions = atoms.get_positions() / Bohr  # bohr

    def energy_gradient(positions):
        atoms.set_positions(positions * Bohr)
        energy = atoms.get_potential_energy() / Hartree
        gradient = -atoms.get_forces()[free].ravel() * Bohr / Hartree
        return energy, gradient

    energy, gradient = energy_gradient(positions)
    iteration, this_cycle, converged = 0, LANC_MICRO_CYCLE, False
    while not converged and iteration < maxcycle:
        # new ANC: eigenvectors of the model Hessian at the current geometry (single precision as in xtb)
        hessian = lindh_hessian(numbers, positions, active=free).astype(np.float32)
        eigenvalues, trafo = scipy.linalg.eigh(hessian, overwrite_a=True, check_finite=False)
        eigenvalues = np.clip(eigenvalues.astype(np.float64), hlow, LANC_HMAX)
        trafo = trafo.astype(np.float64)
        hdiag = 1.0 / eigenvalues
        x0 = positions[free].ravel().copy()
        anc = np.zeros(nvar)

        # lbfgs_relax
        memory = min(LANC_MEMORY, this_cycle)
        s, y = np.zeros((nvar, memory)), np.zeros((nvar, memory))
        rho, a = np.zeros(memory), np.zeros(memory)
        g_anc = trafo.T @ gradient
        gnorm = np.linalg.norm(g_anc)
        displacement = _rf_step_diagonal(eigenvalues, g_anc)
        for cycle in range(1, this_cycle + 1):
            iteration += 1
            alpha = 1.5 if gnorm < 0.002 else 1.0  # as in xtb (its further branches are never reached)
            step_length = alpha * np.linalg.norm(displacement)
            if step_length > LANC_MAX_DISPLACEMENT:
                displacement = LANC_MAX_DISPLACEMENT * displacement / step_length
            anc += displacement * alpha
            positions[free] = (x0 + trafo @ anc).reshape(-1, 3)
            glast, elast = g_anc, energy
            energy, gradient = energy_gradient(positions)
            g_anc = trafo.T @ gradient
            ediff = energy - elast
            gnorm = np.linalg.norm(g_anc)
            converged = bool(ediff < 0.0 and abs(ediff) < LANC_E_THR and gnorm < LANC_G_THR)
            if converged:
                break
            displacement = _lbfgs_step(cycle, memory, g_anc, glast, displacement, hdiag, s, y, rho, a)
        this_cycle = min(int(np.ceil(this_cycle * 1.1)), 2 * LANC_MICRO_CYCLE)
    return converged, iteration
