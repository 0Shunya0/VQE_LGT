"""Phase 5 tests: measurement grouping, estimators, readout, twirl, ZNE (noisesim, estimators)."""
import os
import sys

import numpy as np
import pytest

import schwinger.ansatze as az
import schwinger.estimators as est
import schwinger.freefermion as ff
import schwinger.lattice as lat
import schwinger.noisesim as ns

ffsim = pytest.importorskip("ffsim")
pytest.importorskip("qiskit_aer")
sys.path.insert(0, os.path.join(os.path.dirname(os.path.dirname(os.path.abspath(__file__))), "scripts"))


def uhf(N, x, s):
    return ff.hartree_fock(ff.Model(N, x), "U", s, n_random=4, seed=20261218, tol=1e-10)


def exact_dists(st, N):
    from qiskit import QuantumCircuit
    from qiskit.circuit.library import UnitaryGate
    from qiskit.quantum_info import Statevector
    out = {}
    for b in ns.BASES:
        qc = QuantumCircuit(2 * N)
        qc.compose(st, inplace=True)
        if b != "z":
            for a, c in ns.pairs(N, b):
                qc.append(UnitaryGate(ns.GIVENS), [a, c])
        out[b] = Statevector(qc).probabilities()
    return out


def test_givens_values():
    assert np.allclose(np.sort(ns.givens_values()), [-1, 0, 0, 1])


@pytest.mark.parametrize("pattern", ["local", "heavyhex"])
def test_grouped_measurement_reproduces_energy(pattern):
    N, x = 3, 16.0
    tab = ns.tables(N, x)
    for s, swap in (((1, 1), False), ((2, 0), False), ((2, 0), True)):
        U = uhf(N, x, s)
        A = az.LUCJPairs(N, x, s, 1, pattern, U["orbitals"])
        th = np.random.default_rng(1).normal(0, 0.3, A.n_params)
        st = ns.state_circuit(N, s, U["orbitals"], A.ffsim_operator(th), swap=swap)
        d = exact_dists(st, N)
        sec = (s[1], s[0]) if swap else s
        for ps in est.POSTSEL:
            c = est.components(d, tab, ns.masks(N, sec)[ps])
            assert abs(est.energy(c) - A.energy(th)) < 1e-9
            assert abs(c["n0"] - sec[0]) < 1e-9
            assert abs(c["kept_z"] - 1) < 1e-9


def test_kc_general_formula():
    x = 16.0
    cA = dict(z=1.0, even=-3.0, odd=-1.0, n0=1.2)
    cB = dict(z=2.0, even=-2.0, odd=-0.5, n0=0.3)
    K = est.kc(cA, cB, x)
    EA = lambda k: est.energy(cA) + 8 * cA["n0"] * k        # noqa: E731
    EB = lambda k: est.energy(cB) + 8 * cB["n0"] * k        # noqa: E731
    assert abs(EA(K) - EB(K)) < 1e-12


def test_readout_roundtrip_and_batch():
    from phase5_analysis import mitigate_batch
    rng = np.random.default_rng(2)
    p = rng.dirichlet(np.ones(2 ** 6))
    ro = [(0.01 * (i + 1), 0.02 + 0.005 * i) for i in range(6)]
    q = ns.apply_readout(p, ro)
    assert np.allclose(ns.mitigate_readout(q, ro), p, atol=1e-12)
    R = np.array([q, q])
    cal = np.array([ro, ro])
    assert np.allclose(mitigate_batch(R, cal), np.array([p, p]), atol=1e-12)
    # bit i <-> qubit i: a readout error on qubit 0 only moves weight from label 0 to label 1
    q0 = ns.apply_readout(np.eye(4)[0], [(0.1, 0.0), (0.0, 0.0)])
    assert np.allclose(q0, [0.9, 0.1, 0, 0])


def test_pauli_twirl():
    from qiskit.quantum_info import PTM
    from qiskit_aer.noise import amplitude_damping_error, depolarizing_error
    e = depolarizing_error(0.05, 2)
    t = ns.pauli_twirl(e)
    assert np.allclose(PTM(t.to_quantumchannel()).data, PTM(e.to_quantumchannel()).data, atol=1e-12)
    a = amplitude_damping_error(0.2).expand(amplitude_damping_error(0.1))
    ta = ns.pauli_twirl(a)
    da, dt = np.diag(PTM(a.to_quantumchannel()).data), np.diag(PTM(ta.to_quantumchannel()).data)
    assert np.allclose(da, dt, atol=1e-12)
    off = PTM(ta.to_quantumchannel()).data - np.diag(dt)
    assert np.abs(off).max() < 1e-12


def test_zne_exponential_is_exact():
    al = [1, 3, 5]
    asym = dict(z=2.0, even=0.0, odd=0.0, n0=0.5)
    truth = dict(z=5.0, even=-3.0, odd=-1.5, n0=1.0)
    comps = [{k: asym[k] + (truth[k] - asym[k]) * np.exp(-0.07 * a) for k in truth} for a in al]
    out, jk, nlin = est.zne(al, comps, asym)
    assert nlin == 0
    for k in truth:
        assert abs(out[k] - truth[k]) < 1e-10
        assert est.jackknife_se([j[k] for j in jk]) < 1e-9


def test_compact_simulate_noiseless_transpiled():
    N, x, s = 3, 1.0, (1, 1)
    U = uhf(N, x, s)
    be = ns.backend("FakeMarrakesh")
    st = ns.state_circuit(N, s, U["orbitals"])
    tab = ns.tables(N, x)
    d = {}
    for b in ns.BASES:
        cq, phys, meas = ns.compact(ns.transpile_to(ns.measurement_circuit(st, N, b), be))
        assert len(phys) >= 2 * N and sorted(meas) == sorted(set(meas))
        d[b] = ns.simulate(cq, meas)
    c = est.components(d, tab, ns.masks(N, s)["full"])
    assert abs(est.energy(c) - U["E"]) < 1e-8


def test_noise_lowers_kept_fraction():
    N, x, s = 3, 1.0, (1, 1)
    U = uhf(N, x, s)
    be = ns.backend("FakeMarrakesh")
    t = ns.transpile_to(ns.measurement_circuit(ns.state_circuit(N, s, U["orbitals"]), N, "z"), be)
    cq, phys, meas = ns.compact(t)
    m = ns.masks(N, s)["full"]
    kept = []
    for al in (1, 3):
        nm, relax, _ = ns.noise_model("thermal", cq, phys, al, False, p=1e-2, be=be)
        c = ns.schedule(cq, phys, be)
        kept.append(ns.simulate(c, meas, nm, relax, be.dt)[m].sum())
    assert 1 > kept[0] > kept[1] > 0
