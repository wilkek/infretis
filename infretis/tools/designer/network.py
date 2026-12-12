"""Rate networks: populations, free energies, detailed balance, first-passage times and, for
periodic (crystal) networks, the diffusion tensor (see ROADMAP.md, section 2).

A network is a list of state ids and a list of edges::

    {"source": "P1", "target": "P2", "rate": 2.1e9, "sigma": 0.15e9,
     "dr": [[2.9, 0, 4.1], [-2.9, 0, 4.1], ...], "origin": "retis"}

- ``rate`` is the total rate of the channel (1/time), e.g. escape rate × branching fraction of a
  RETIS run; it is split equally over the hop vectors in ``dr`` (one vector per symmetry-equivalent
  neighbour). Channels with different rates between the same two states are separate edges.
- ``target == source`` is a hop to a symmetry copy of the start site (A→A′): it does not change the
  populations but it moves the defect, so it counts for the diffusion tensor.
- ``sigma`` (optional, absolute 1σ of ``rate``) is used by ``bootstrap``.
- ``dr`` is optional; without it the edge carries no displacement.

Convention: the generator K has columns = source, rows = target, so dp/dt = K p and 1ᵀK = 0.
"""

from __future__ import annotations

from typing import Any, Dict, List, Optional, Sequence

import numpy as np

KB_EV_PER_K = 8.617333262145e-5


# ------------------------------------------------------------------ building blocks

def _index(states: Sequence[str]) -> Dict[str, int]:
    idx = {s: i for i, s in enumerate(states)}
    if len(idx) != len(states):
        raise ValueError("duplicate state ids")
    return idx


def _edges(states: Sequence[str], edges: Sequence[Dict[str, Any]]):
    """(i, j, rate, vectors (n_v × dim) or None) per edge, validated."""
    idx = _index(states)
    out = []
    for e in edges:
        if e["source"] not in idx or e["target"] not in idx:
            raise ValueError(f"edge {e['source']}->{e['target']}: unknown state")
        k = float(e["rate"])
        if not np.isfinite(k) or k < 0:
            raise ValueError(f"edge {e['source']}->{e['target']}: rate must be finite and >= 0, got {k}")
        dr = e.get("dr")
        vec = None
        if dr is not None and len(dr):
            vec = np.atleast_2d(np.asarray(dr, dtype=float))
        out.append((idx[e["source"]], idx[e["target"]], k, vec))
    return out


def has_hops(edges: Sequence[Dict[str, Any]]) -> bool:
    return any(e.get("dr") is not None and len(e.get("dr")) for e in edges)


def generator(states: Sequence[str], edges: Sequence[Dict[str, Any]]) -> np.ndarray:
    """Rate matrix K (columns = source); loops (A→A′) do not enter."""
    n = len(states)
    K = np.zeros((n, n))
    for i, j, k, _ in _edges(states, edges):
        if i != j:
            K[j, i] += k
            K[i, i] -= k
    return K


def components(K: np.ndarray) -> Dict[str, Any]:
    """Strongly connected components of the network; ``closed`` are those nothing leaves
    (recurrent), the others are transient. A well-posed network has exactly one component."""
    from scipy.sparse.csgraph import connected_components

    adj = (K.T > 0).astype(int)          # adj[i, j] = 1 if i -> j
    np.fill_diagonal(adj, 0)
    ncomp, lab = connected_components(adj, directed=True, connection="strong")
    comps = [np.flatnonzero(lab == c).tolist() for c in range(ncomp)]
    closed = []
    for c, members in enumerate(comps):
        if not any(adj[i, j] and lab[j] != c for i in members for j in range(len(lab))):
            closed.append(c)
    return {"labels": lab.tolist(), "members": comps, "closed": closed}


def populations(K: np.ndarray) -> np.ndarray:
    """Stationary populations (Kp = 0, Σp = 1) of an irreducible network.
    Raises ValueError when the network is not one strongly connected component."""
    comp = components(K)
    if len(comp["members"]) != 1:
        raise ValueError(f"network is not strongly connected: {len(comp['members'])} components "
                         f"({len(comp['closed'])} closed)")
    n = K.shape[0]
    A = np.vstack([K, np.ones((1, n))])
    b = np.zeros(n + 1)
    b[-1] = 1.0
    p, *_ = np.linalg.lstsq(A, b, rcond=None)
    p = np.clip(p, 0.0, None)
    return p / p.sum()


def group_inverse(K: np.ndarray, p: np.ndarray) -> np.ndarray:
    """Group (Drazin) inverse K# of an irreducible generator: K# = (K − p1ᵀ)⁻¹ + p1ᵀ."""
    n = K.shape[0]
    P = np.outer(p, np.ones(n))
    return np.linalg.inv(K - P) + P


def free_energies(p: np.ndarray, kT: float = 1.0) -> np.ndarray:
    """F_i = −kT ln p_i, shifted so that the most populated state is 0 (inf for p = 0)."""
    with np.errstate(divide="ignore"):
        F = -kT * np.log(p)
    return F - np.min(F[np.isfinite(F)])


def detailed_balance(states: Sequence[str], edges: Sequence[Dict[str, Any]], p: np.ndarray) -> List[Dict[str, Any]]:
    """For every unordered pair with a rate in at least one direction: the flux ratio
    p_a k_ab / (p_b k_ba) (1 in equilibrium; None with one direction only). Loops are skipped."""
    K = generator(states, edges)
    out = []
    n = len(states)
    for i in range(n):
        for j in range(i + 1, n):
            kij, kji = K[j, i], K[i, j]
            if kij > 0 and kji > 0:
                out.append({"a": states[i], "b": states[j], "k_ab": float(kij), "k_ba": float(kji),
                            "flux_ratio": float(p[i] * kij / (p[j] * kji))})
            elif kij > 0 or kji > 0:
                out.append({"a": states[i], "b": states[j], "k_ab": float(kij), "k_ba": float(kji),
                            "flux_ratio": None, "note": "one direction only"})
    return out


def mfpt(K: np.ndarray, targets: Sequence[int]) -> np.ndarray:
    """Mean first-passage times from every state into the set ``targets`` (0 for the targets).
    Backward equation: Σ_j k_ij (τ_j − τ_i) = −1 for i outside the targets."""
    n = K.shape[0]
    tgt = set(int(t) for t in targets)
    rest = [i for i in range(n) if i not in tgt]
    tau = np.zeros(n)
    if rest:
        A = K.T[np.ix_(rest, rest)]
        tau[rest] = np.linalg.solve(A, -np.ones(len(rest)))
    return tau


# ------------------------------------------------------------------ diffusion

def moments(states: Sequence[str], edges: Sequence[Dict[str, Any]], dim: Optional[int] = None):
    """First and second displacement moments of the edges per source/target:
    K1[μ][j, i] = Σ k Δr_μ / n_v and K2[μ, ν][j, i] = Σ k Δr_μ Δr_ν / n_v (loops on the diagonal)."""
    ed = _edges(states, edges)
    if dim is None:
        dims = {v.shape[1] for *_, v in ed if v is not None}
        if len(dims) > 1:
            raise ValueError("hop vectors of different dimension")
        dim = dims.pop() if dims else 3
    n = len(states)
    K1 = np.zeros((dim, n, n))
    K2 = np.zeros((dim, dim, n, n))
    for i, j, k, vec in ed:
        if vec is None:
            continue
        if vec.shape[1] != dim:
            raise ValueError("hop vectors of different dimension")
        w = k / len(vec)
        K1[:, j, i] += w * vec.sum(axis=0)
        K2[:, :, j, i] += w * np.einsum("vm,vn->mn", vec, vec)
    return K1, K2


def diffusion(states: Sequence[str], edges: Sequence[Dict[str, Any]], p: Optional[np.ndarray] = None,
              dim: Optional[int] = None) -> Dict[str, Any]:
    """Diffusion tensor of a periodic network (length²/time in the units of dr and rate).

    - ``D_pw``: population-weighted estimator ½ Σ_i p_i Σ_j k_ij ΔrΔrᵀ (Eq. 1 of the CsPbBr3 letter),
      exact only when no site has a net local drift;
    - ``D``: exact long-time limit, −½ of the second derivative of the leading eigenvalue of
      K(q)_ji = Σ k_ij e^{iq·Δr}: D = D_pw − sym(1ᵀ A K# A p) with A = K1 − v (second-order
      perturbation theory; K# the group inverse);
    - ``drift``: v = 1ᵀK1p, the mean velocity (zero for a network without bias).
    """
    K = generator(states, edges)
    if p is None:
        p = populations(K)
    K1, K2 = moments(states, edges, dim)
    d = K1.shape[0]
    n = len(states)
    one = np.ones(n)
    v = np.array([one @ K1[m] @ p for m in range(d)])
    D_pw = 0.5 * np.einsum("mnji,i->mn", K2, p)
    G = group_inverse(K, p)
    A = [K1[m] - v[m] * np.eye(n) for m in range(d)]
    corr = np.array([[one @ A[m] @ G @ A[k] @ p for k in range(d)] for m in range(d)])
    D = D_pw - 0.5 * (corr + corr.T)
    return {"D": D, "D_pw": D_pw, "drift": v, "populations": p}


def fourier_generator(states: Sequence[str], edges: Sequence[Dict[str, Any]], q: np.ndarray) -> np.ndarray:
    """K(q)_ji = Σ k_ij ⟨e^{iq·Δr}⟩ − δ_ij escape_i (loops included)."""
    n = len(states)
    Kq = np.zeros((n, n), dtype=complex)
    for i, j, k, vec in _edges(states, edges):
        ph = np.exp(1j * vec @ q).mean() if vec is not None else 1.0
        Kq[j, i] += k * ph
        Kq[i, i] -= k
    return Kq


def diffusion_numeric(states: Sequence[str], edges: Sequence[Dict[str, Any]], h: float = 1e-3,
                      dim: Optional[int] = None) -> np.ndarray:
    """D from finite differences of the leading eigenvalue of K(q) (a check of ``diffusion``):
    Re λ(q) ≈ −qᵀDq for small q."""
    K1, _ = moments(states, edges, dim)
    d = K1.shape[0]

    def lam(q):
        ev = np.linalg.eigvals(fourier_generator(states, edges, q))
        return ev[np.argmax(ev.real)].real

    def quad(q):                         # −Re λ(q) / |q|² · |q|² = qᵀDq
        return -lam(q)

    D = np.zeros((d, d))
    for m in range(d):
        e = np.zeros(d)
        e[m] = h
        D[m, m] = quad(e) / h**2
    for m in range(d):
        for k in range(m + 1, d):
            e = np.zeros(d)
            e[m] = e[k] = h
            D[m, k] = D[k, m] = 0.5 * (quad(e) / h**2 - D[m, m] - D[k, k])
    return D


# ------------------------------------------------------------------ summary + errors

def analyse(states: Sequence[str], edges: Sequence[Dict[str, Any]], kT: Optional[float] = None,
            T: Optional[float] = None) -> Dict[str, Any]:
    """Everything the Rates page shows for one network at one temperature, JSON-ready.
    ``kT`` in the energy unit of the free energies (default k_B T in eV when ``T`` is given, else 1)."""
    if kT is None:
        kT = KB_EV_PER_K * T if T else 1.0
    K = generator(states, edges)
    comp = components(K)
    out: Dict[str, Any] = {"states": list(states), "kT": kT,
                           "escape": {s: float(-K[i, i]) for i, s in enumerate(states)},
                           "components": [[states[i] for i in c] for c in comp["members"]]}
    if len(comp["members"]) != 1:
        out["problem"] = ("the network is not strongly connected: populations need every state reachable "
                          "from every other (add the missing arrows or mark them 'does not occur')")
        return out
    p = populations(K)
    out["populations"] = {s: float(p[i]) for i, s in enumerate(states)}
    out["free_energy"] = {s: float(f) for s, f in zip(states, free_energies(p, kT))}
    out["detailed_balance"] = detailed_balance(states, edges, p)
    if has_hops(edges):
        d = diffusion(states, edges, p)
        out["D"] = d["D"].tolist()
        out["D_pw"] = d["D_pw"].tolist()
        out["drift"] = d["drift"].tolist()
    return out


def bootstrap(states: Sequence[str], edges: Sequence[Dict[str, Any]], n: int = 500, seed: int = 0) -> Dict[str, Any]:
    """1σ of populations and D from log-normal resampling of the edge rates with their ``sigma``
    (mean preserved). Edges without sigma stay fixed."""
    rng = np.random.default_rng(seed)
    pops, Ds = [], []
    hops = has_hops(edges)
    for _ in range(n):
        smp = []
        for e in edges:
            e2 = dict(e)
            s, k = e.get("sigma"), float(e["rate"])
            if s and k > 0:
                sl = np.sqrt(np.log1p((float(s) / k) ** 2))
                e2["rate"] = k * np.exp(rng.normal(-0.5 * sl**2, sl))
            smp.append(e2)
        p = populations(generator(states, smp))
        pops.append(p)
        if hops:
            Ds.append(diffusion(states, smp, p)["D"])
    out: Dict[str, Any] = {"populations": {s: float(x) for s, x in zip(states, np.std(pops, axis=0))}}
    if Ds:
        out["D"] = np.std(Ds, axis=0).tolist()
    return out


def tensor_summary(D: Any) -> Dict[str, float]:
    """Trace/3, in-plane mean (xx, yy), zz and z/xy ratio of a 3×3 tensor."""
    D = np.asarray(D, dtype=float)
    dxy = 0.5 * (D[0, 0] + D[1, 1])
    return {"mean": float(np.trace(D) / 3), "xy": float(dxy), "z": float(D[2, 2]),
            "z_over_xy": float(D[2, 2] / dxy) if dxy else float("nan")}
