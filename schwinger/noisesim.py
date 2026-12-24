"""
Phase 5 noisy simulation (local simulators and offline fake backends only).

MEASUREMENT (3 circuits per energy, number-resolving)
  H = sum_hops -x (X_a X_b + Y_a Y_b)/2 + diagonal.  Hops join adjacent modes of one flavor
  (blocked order: no Jordan-Wigner string), so the Pauli terms fall into three commuting
  groups: 'z' (every diagonal term), 'even' (XX and YY on pairs (n, n+1), n even, both
  flavors) and 'odd' (n odd).  The XX+YY pair of a hop is measured jointly by a real Givens
  rotation by pi/4 on {|01>, |10>} (`GIVENS`), which keeps |00> and |11>: every circuit then
  still reads N_0 and N_1 exactly, so all three postselection levels apply to all three
  circuits.  Qubit-wise-commuting Pauli grouping would also need 3 circuits (Z..Z, X..X,
  Y..Y) but its X and Y circuits do not resolve the particle number.

NOISE MODELS (`noise_model`), each scalable by alpha (ZNE noise amplification):
  dep      2q depolarizing p on cz (Aer's depolarizing_error parameter), 1q p/10 on sx and x,
           rz noiseless; readout P(1|0) = 0.01, P(0|1) = 0.02 on every qubit.  alpha: p -> alpha p.
  thermal  dep plus thermal relaxation at the fake device's median T1, T2 on every gate
           (gate durations from the device) and on idle periods (scheduled delays,
           Aer RelaxationNoisePass); same readout as dep.  alpha: p -> alpha p, T -> T/alpha.
  device   per-qubit / per-pair calibration of the fake backend: depolarizing part chosen as
           in Aer's NoiseModel.from_backend so that the gate error matches the reported error
           after the relaxation part; per-qubit T1, T2; per-qubit asymmetric readout.
  Readout is applied to the exact distributions classically (`apply_readout`).

VARIANTS
  twirl    exact Pauli twirl of every 2q gate's error channel (the infinite-randomization
           limit of Pauli twirling); identical to the base model for 'dep'.
  dd       X-X dynamical decoupling in idle windows (PadDynamicalDecoupling, ALAP).
  fold     every cz replaced by cz^alpha (alpha odd): gate folding, the ZNE cross-check.

The transpiled circuit lives on 120 or 156 physical qubits; `compact` keeps the active
qubits only (and the map to physical indices), so density-matrix simulation is exact and
idle qubits get no spurious relaxation.
"""
from __future__ import annotations

import numpy as np

from . import lattice as lat

BASES = ("z", "even", "odd")
_c = 1 / np.sqrt(2)
GIVENS = np.array([[1, 0, 0, 0], [0, _c, -_c, 0], [0, _c, _c, 0], [0, 0, 0, 1]], dtype=complex)
DEP_READOUT = (0.01, 0.02)            # (P(1|0), P(0|1)) for the dep and thermal models


# --- measurement groups and lookup tables ---------------------------------------------

def pairs(N, basis):
    start = {"even": 0, "odd": 1}[basis]
    return [(lat.mode(n, f, N), lat.mode(n + 1, f, N)) for f in (0, 1) for n in range(start, N - 1, 2)]


def givens_values():
    """diag(U O U^dag) for O = (XX+YY)/2 on (a, b), index = bit_a + 2 bit_b; U O U^dag is diagonal."""
    O = np.zeros((4, 4)); O[1, 2] = O[2, 1] = 1
    D = GIVENS @ O @ GIVENS.conj().T
    assert np.allclose(D, np.diag(np.diag(D)))
    return np.diag(D).real


def tables(N, x):
    """Per full-space label: diagonal energy (K = 0), hop energies of the even / odd circuits,
    N0, N1.  Diagonal at K: add 2 sqrt(x) K N0."""
    s = np.arange(4 ** N, dtype=np.int64)
    S = lat.strings(N)
    d = lat._diagonal(N, x, 0.0, None, S, S)                 # [s0, s1]
    diag = d.T.ravel().astype(float)                         # label = s1 2^N + s0
    D = givens_values()
    hop = {}
    for b in ("even", "odd"):
        v = np.zeros(len(s))
        for a, c in pairs(N, b):
            v += -x * D[((s >> a) & 1) + 2 * ((s >> c) & 1)]
        hop[b] = v
    return dict(z=diag, even=hop["even"], odd=hop["odd"], n0=lat.number_diag(N, 0).astype(float),
                n1=lat.number_diag(N, 1).astype(float))


def masks(N, sector):
    n0, n1 = lat.number_diag(N, 0), lat.number_diag(N, 1)
    return dict(none=np.ones(4 ** N, bool), total=(n0 + n1) == lat.neutral_filling(N),
                full=(n0 == sector[0]) & (n1 == sector[1]))


def swap_flavors_qubits(N):
    """Qubit list that maps a circuit for (a, b) onto (b, a): flavor registers exchanged."""
    return list(range(N, 2 * N)) + list(range(N))


# --- circuits ---------------------------------------------------------------------

def state_circuit(N, sector, orbitals, op=None, swap=False):
    """UHF determinant (+ LUCJ operator `op`) in ffsim's qubit order; swap: flavor-exchanged."""
    import ffsim
    from qiskit import QuantumCircuit
    qc = QuantumCircuit(2 * N)
    qubits = swap_flavors_qubits(N) if swap else list(range(2 * N))
    qc.append(ffsim.qiskit.PrepareSlaterDeterminantJW(N, (range(sector[0]), range(sector[1])),
                                                      orbital_rotation=tuple(orbitals)), qubits)
    if op is not None:
        qc.append(ffsim.qiskit.UCJOpSpinUnbalancedJW(op), qubits)
    return qc


def measurement_circuit(state_qc, N, basis):
    from qiskit import ClassicalRegister, QuantumCircuit
    from qiskit.circuit.library import UnitaryGate
    qc = QuantumCircuit(*state_qc.qregs, ClassicalRegister(2 * N, "c"))
    qc.compose(state_qc, inplace=True)
    if basis != "z":
        for a, b in pairs(N, basis):
            qc.append(UnitaryGate(GIVENS, label="G"), [a, b])
    qc.measure(range(2 * N), range(2 * N))
    return qc


def transpile_to(qc, backend, seed=7):
    import ffsim
    from qiskit.transpiler import generate_preset_pass_manager
    pm = generate_preset_pass_manager(3, target=backend.target, seed_transpiler=seed)
    pm.pre_init = ffsim.qiskit.PRE_INIT
    return pm.run(qc)


def two_qubit_count(qc):
    return int(sum(1 for i in qc.data if i.operation.num_qubits == 2 and i.operation.name not in ("barrier",)))


def compact(tqc):
    """(circuit on the active qubits only, physical index of each compact qubit,
    compact qubit measured into each clbit)."""
    from qiskit import QuantumCircuit
    active = sorted({tqc.find_bit(q).index for ins in tqc.data if ins.operation.name not in ("delay", "barrier")
                     for q in ins.qubits})
    idx = {p: i for i, p in enumerate(active)}
    out = QuantumCircuit(len(active), tqc.num_clbits)
    meas = [None] * tqc.num_clbits
    for ins in tqc.data:
        if ins.operation.name in ("delay", "barrier"):
            continue
        qs = [idx[tqc.find_bit(q).index] for q in ins.qubits]
        cs = [tqc.find_bit(c).index for c in ins.clbits]
        out.append(ins.operation, qs, cs)
        if ins.operation.name == "measure":
            meas[cs[0]] = qs[0]
    return out, active, meas


def fold(cq, alpha):
    from qiskit import QuantumCircuit
    out = QuantumCircuit(cq.num_qubits, cq.num_clbits)
    for ins in cq.data:
        reps = alpha if ins.operation.name == "cz" else 1
        for _ in range(reps):
            out.append(ins.operation, ins.qubits, ins.clbits)
    return out


# --- device data ------------------------------------------------------------------

def backend(name):
    from qiskit_ibm_runtime import fake_provider
    return getattr(fake_provider, name)()


def device_data(be, phys):
    """Per compact qubit: T1, T2 (<= 2 T1), readout (P(1|0), P(0|1)); gate errors/durations."""
    t = be.target
    props = be.properties()
    T1 = np.array([t.qubit_properties[p].t1 for p in phys])
    T2 = np.minimum(np.array([t.qubit_properties[p].t2 for p in phys]), 2 * T1)
    ro = [(props.qubit_property(p)["prob_meas1_prep0"][0], props.qubit_property(p)["prob_meas0_prep1"][0]) for p in phys]

    def gate(name, qs):
        for key in (tuple(qs), tuple(qs[::-1])):
            if key in t[name] and t[name][key] is not None:
                return t[name][key]
        raise KeyError((name, qs))
    return dict(T1=T1, T2=T2, readout=ro, gate=gate, dt=be.dt)


def medians(be):
    t = be.target
    qp = [t.qubit_properties[i] for i in range(be.num_qubits)]
    T1 = float(np.median([q.t1 for q in qp]))
    T2 = float(np.median([q.t2 for q in qp]))
    dur = {n: float(np.median([v.duration for v in t[n].values() if v is not None and v.duration]))
           for n in ("cz", "sx", "x")}
    return dict(T1=T1, T2=min(T2, 2 * T1), duration=dur)


# --- error channels ---------------------------------------------------------------

def pauli_twirl(err):
    """Exact Pauli twirl of a QuantumError: the Pauli channel with the same Pauli-transfer
    diagonal, p_Q = 4^-n sum_P lambda_P (-1)^{<P,Q>}."""
    from qiskit.quantum_info import Kraus, Pauli, pauli_basis
    from qiskit_aer.noise import QuantumError
    n = err.num_qubits
    kraus = Kraus(err.to_quantumchannel()).data
    P = pauli_basis(n)
    mats = [p.to_matrix() for p in P]
    d = 2 ** n
    lam = np.array([np.trace(M @ sum(K @ M @ K.conj().T for K in kraus)).real / d for M in mats])
    comm = np.array([[0 if P[i].commutes(P[j]) else 1 for j in range(len(P))] for i in range(len(P))])
    p = ((-1.0) ** comm).T @ lam / d ** 2
    p = np.clip(p, 0, None)
    p /= p.sum()
    return QuantumError([(Pauli(P[j].to_label()), float(p[j])) for j in range(len(P)) if p[j] > 1e-15])


def _device_depol(n, error, relax):
    """Aer's from_backend rule: depolarizing parameter so that the composed error matches `error`."""
    from qiskit.quantum_info import average_gate_fidelity
    dim = 2 ** n
    relax_fid = 1.0 if relax is None else average_gate_fidelity(relax.to_quantumchannel())
    relax_infid = 1 - relax_fid
    if error <= relax_infid:
        return 0.0
    p = dim * (error - relax_infid) / (dim * relax_fid - 1)
    return float(min(p, 4 ** n / (4 ** n - 1)))


def noise_model(kind, cq, phys, alpha=1, twirl=False, p=None, be=None):
    """(NoiseModel or None, (T1, T2) per compact qubit for idle relaxation or None, readout list)."""
    from qiskit_aer.noise import NoiseModel, depolarizing_error, thermal_relaxation_error
    n = cq.num_qubits
    nm = NoiseModel(basis_gates=["cz", "sx", "x", "rz"])
    cz_pairs = sorted({tuple(cq.find_bit(q).index for q in ins.qubits) for ins in cq.data if ins.operation.name == "cz"})
    cap1, cap2 = 4 / 3, 16 / 15
    if kind in ("dep", "thermal"):
        relax = None
        if kind == "thermal":
            m = medians(be)
            T1, T2 = m["T1"] / alpha, m["T2"] / alpha
            r1 = {g: thermal_relaxation_error(T1, T2, m["duration"][g]) for g in ("sx", "x")}
            r2 = thermal_relaxation_error(T1, T2, m["duration"]["cz"])
            r2 = r2.expand(r2)
            relax = (np.full(n, T1), np.full(n, T2))
        e2 = depolarizing_error(min(alpha * p, cap2), 2)
        e1 = depolarizing_error(min(alpha * p / 10, cap1), 1)
        if kind == "thermal":
            e2 = e2.compose(r2)
            e1s = {g: e1.compose(r1[g]) for g in ("sx", "x")}
        else:
            e1s = {"sx": e1, "x": e1}
        if twirl:
            e2 = pauli_twirl(e2)
        nm.add_all_qubit_quantum_error(e2, ["cz"])
        for g, e in e1s.items():
            nm.add_all_qubit_quantum_error(e, [g])
        return nm, relax, [DEP_READOUT] * n
    if kind != "device":
        raise ValueError(kind)
    dd = device_data(be, phys)
    T1, T2 = dd["T1"] / alpha, dd["T2"] / alpha
    for q in range(n):
        for g in ("sx", "x"):
            prop = dd["gate"](g, [phys[q]])
            r = thermal_relaxation_error(T1[q], T2[q], prop.duration)
            r0 = thermal_relaxation_error(dd["T1"][q], dd["T2"][q], prop.duration)
            dp = _device_depol(1, prop.error or 0.0, r0)
            nm.add_quantum_error(depolarizing_error(min(alpha * dp, cap1), 1).compose(r), g, [q])
    for a, b in cz_pairs:
        prop = dd["gate"]("cz", [phys[a], phys[b]])
        r = thermal_relaxation_error(T1[a], T2[a], prop.duration).expand(thermal_relaxation_error(T1[b], T2[b], prop.duration))
        r0 = thermal_relaxation_error(dd["T1"][a], dd["T2"][a], prop.duration).expand(
            thermal_relaxation_error(dd["T1"][b], dd["T2"][b], prop.duration))
        dp = _device_depol(2, prop.error or 0.0, r0)
        e = depolarizing_error(min(alpha * dp, cap2), 2).compose(r)
        if twirl:
            e = pauli_twirl(e)
        nm.add_quantum_error(e, "cz", [a, b])
    return nm, (T1, T2), dd["readout"]


# --- scheduling, DD, simulation ---------------------------------------------------

def durations_for(cq, phys, be):
    """InstructionDurations (in dt) for the compact circuit, from the physical qubits."""
    from qiskit.transpiler import InstructionDurations
    t, dt = be.target, be.dt
    rows = []
    for q in range(cq.num_qubits):
        for g in ("sx", "x", "measure"):
            pr = t[g].get((phys[q],))
            rows.append((g, [q], int(round(pr.duration / dt))))
        rows.append(("rz", [q], 0))
    for ins in cq.data:
        if ins.operation.name == "cz":
            a, b = (cq.find_bit(x).index for x in ins.qubits)
            pr = t["cz"].get((phys[a], phys[b])) or t["cz"].get((phys[b], phys[a]))
            d = int(round(pr.duration / dt))
            rows += [("cz", [a, b], d), ("cz", [b, a], d)]
    return InstructionDurations(rows, dt=dt)


def schedule(cq, phys, be, dd=False):
    from qiskit.circuit.library import XGate
    from qiskit.transpiler import PassManager
    from qiskit.transpiler.passes import ALAPScheduleAnalysis, PadDelay, PadDynamicalDecoupling
    dur = durations_for(cq, phys, be)
    last = [ALAPScheduleAnalysis(durations=dur)]
    last.append(PadDynamicalDecoupling(durations=dur, dd_sequence=[XGate(), XGate()]) if dd else PadDelay(durations=dur))
    return PassManager(last).run(cq)


def strip_measure(qc, meas):
    """Drop measurements (and anything after them on that qubit); append save_probabilities
    on the measured qubits in clbit order (index bit i = clbit i)."""
    from qiskit import QuantumCircuit
    out = QuantumCircuit(qc.num_qubits)
    done = set()
    for ins in qc.data:
        qs = [qc.find_bit(q).index for q in ins.qubits]
        if ins.operation.name == "measure":
            done.update(qs)
            continue
        if any(q in done for q in qs):
            continue
        out.append(ins.operation, qs)
    out.save_probabilities(meas, label="p")
    return out


def simulate(cq, meas, nm=None, relax=None, dt=None):
    """Exact output distribution over the clbits (no readout error)."""
    from qiskit.circuit import Delay
    from qiskit.transpiler import PassManager
    from qiskit_aer import AerSimulator
    from qiskit_aer.noise import RelaxationNoisePass
    c = strip_measure(cq, meas)
    if relax is not None and any(i.operation.name == "delay" for i in c.data):
        c = PassManager([RelaxationNoisePass(list(relax[0]), list(relax[1]), dt=dt, op_types=[Delay])]).run(c)
    sim = AerSimulator(method="density_matrix", noise_model=nm) if nm is not None else AerSimulator(method="statevector")
    res = sim.run(c, shots=1).result()
    p = np.asarray(res.data(0)["p"], dtype=float)
    return np.clip(p, 0, None) / p.sum()


# --- readout ----------------------------------------------------------------------

def confusion(ro):
    """2x2 per qubit, A[measured, prepared], from (P(1|0), P(0|1))."""
    return [np.array([[1 - e01, e10], [e01, 1 - e10]]) for e01, e10 in ro]


def apply_per_qubit(p, mats):
    """Apply one 2x2 matrix per bit (bit i <-> mats[i]) to distributions p[..., 2^n]."""
    n = len(mats)
    lead = p.shape[:-1]
    t = p.reshape(lead + (2,) * n)
    L = len(lead)
    for i, A in enumerate(mats):
        ax = L + n - 1 - i
        t = np.moveaxis(np.tensordot(t, A, axes=([ax], [1])), -1, ax)
    return t.reshape(p.shape)


def apply_readout(p, ro):
    return apply_per_qubit(p, confusion(ro))


def mitigate_readout(p, ro_est):
    return apply_per_qubit(p, [np.linalg.inv(A) for A in confusion(ro_est)])
