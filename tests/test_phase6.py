"""Phase 5b and 6 tests: crossover fit, UHF ball, hardware scripts (offline), Melzer parser."""
import os
import sys
from types import SimpleNamespace

import numpy as np
import pytest

pytest.importorskip("ffsim")
pytest.importorskip("qiskit_ibm_runtime")
ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, os.path.join(ROOT, "scripts"))
import ibm_common as ic
import schwinger.ansatze as az
import schwinger.estimators as est
import schwinger.lattice as lat
import schwinger.noisesim as ns


@pytest.fixture(autouse=True)
def no_ibm(monkeypatch):
    """Any attempt to open a runtime service fails the test."""
    import qiskit_ibm_runtime

    def boom(*a, **k):
        raise AssertionError("IBM service contacted")
    monkeypatch.setattr(qiskit_ibm_runtime, "QiskitRuntimeService", boom)


@pytest.fixture(scope="module")
def isa():
    be = ns.backend("FakeMarrakesh")
    st, sector, E = ic.states(3, 16.0, "heavyhex")["B"]
    return be, st, sector, E, ns.transpile_to(st, be)


# --- 5b ---

def test_project_local_equals_zeroed_phases():
    from phase3_lucj import reference
    from phase5b_lucj import project_local
    N, L, s = 5, 2, (2, 2)
    U = reference(N, 1.0, s)["orbitals"]
    A, H = (az.LUCJPairs(N, 1.0, s, L, p, U) for p in ("local", "heavyhex"))
    th = np.random.default_rng(0).normal(0, 0.3, A.n_params)
    z = th.copy()
    for k in range(L):
        for p in (q for q in range(N) if q % 4):
            z[k * A.n_layer + 2 * N * N + N - 1 + p] = 0
    assert abs(A.energy(z) - H.energy(project_local(th, N, L))) < 1e-10


def test_noise_law_recovers_synthetic_parameters():
    from phase5b_crossover import fit_law, law, window
    p0 = dict(local=1e-3, heavyhex=3e-3)
    rows = [dict(n=n, p=p, pattern=q, err=-0.8 * (n * (p + p0[q])) ** 0.9) for n in (30, 50, 60, 100) for p in (1e-3, 3e-3, 1e-2) for q in p0]
    f = fit_law(rows, "thermal")
    assert abs(f["b"] - 0.9) < 0.02 and abs(f["a"] - 0.8) < 0.03
    assert abs(law(f, 80, 3e-3, "local")[0] / (0.8 * (80 * 4e-3) ** 0.9) - 1) < 0.02
    assert window([2, 3, 4, 5], [True, False, True, True]) == [4, 5] and window([2, 3], [False, False]) is None


def test_ball_radius():
    from phase5b_gradvar import ball
    r = np.linalg.norm(ball(np.random.default_rng(1), 4000, 6, 0.3), axis=1)
    assert r.max() <= 0.3
    assert abs(np.mean(r < 0.15) - 0.5 ** 6) < 0.01


# --- circuits ---

def test_pauli_pieces_match_lattice():
    from qiskit.quantum_info import SparsePauliOp
    for N, x in ((2, 1.0), (3, 16.0)):
        P = ic.pauli_pieces(N, x)
        dense = lambda k: P[k][0].to_matrix() + P[k][1] * np.eye(4 ** N)      # noqa: E731
        H = dense("z") + dense("even") + dense("odd")
        assert np.abs(H - lat.build_H(N, x).toarray()).max() < 1e-10
        assert np.abs(dense("n0") - np.diag(lat.number_diag(N, 0))).max() < 1e-12
        obs, labels = ic.observables(N, x)
        assert len(obs) == 4 + len(labels) and all(isinstance(o, SparsePauliOp) for o in obs)


def test_fold_keeps_state_and_multiplies_cz(isa):
    be, st, sector, E, _ = isa
    t = ns.transpile_to(ns.measurement_circuit(st, 3, "even"), be)
    d = {}
    for a in (1, 3):
        f = ic.fold_isa(t, a)
        assert f.count_ops()["cz"] == a * t.count_ops()["cz"]
        assert ic.measured_qubits(f) == ic.measured_qubits(t)
        cq, _, meas = ns.compact(f)
        d[a] = ns.simulate(cq, meas)
    assert np.allclose(d[1], d[3], atol=1e-10)
    with pytest.raises(ValueError):
        ic.fold_isa(t, 2)


def test_mirror_returns_to_zero(isa):
    m = ic.mirror_isa(isa[4])
    assert set(m.count_ops()) <= ic.ISA and m.count_ops()["cz"] == 2 * isa[4].count_ops()["cz"]
    cq, _, meas = ns.compact(m)
    assert abs(ns.simulate(cq, meas)[0] - 1) < 1e-10


def test_calibration_circuits():
    c0, c1 = ic.calibration_isa(10, [2, 5, 7])
    assert "x" not in c0.count_ops() and c1.count_ops()["x"] == 3
    assert ic.measured_qubits(c1) == [2, 5, 7]


def test_dry_estimator_limit_is_exact(isa, monkeypatch):
    """With the noise switched off the dry-run estimator reproduces the energy and N0 of the state."""
    be, st, sector, E, t = isa

    def clean(qc, be, alpha=1, twirl=False):
        cq, _, meas = ns.compact(qc)
        return ns.simulate(cq, meas), np.zeros((len(meas), 2))
    monkeypatch.setattr(ic, "_dist", clean)
    ev, sd = ic._dry_estimate((t, 3, 16.0, 10 ** 8, [1], "FakeMarrakesh", 0))
    P = ic.pauli_pieces(3, 16.0)
    assert abs(ev[:3].sum() + sum(P[k][1] for k in ("z", "even", "odd")) - E) < 5 * np.sqrt((sd[:3] ** 2).sum()) + 1e-9
    assert abs(ev[3, 0] + P["n0"][1] - sector[0]) < 1e-6


# --- safety ---

def args(**k):
    a = dict(retrieve=None, backend_type="heron", mode="submit", confirm=True, backend="x", max_seconds=600.0, run_id=None)
    return SimpleNamespace(**(a | k))


def test_submit_refused_above_limit_before_any_contact():
    build = lambda be: ([], [], ic.estimate(dict(data=10 ** 8)))        # noqa: E731
    with pytest.raises(SystemExit) as e:
        ic.run("B", args(), build, {}, {})
    assert e.value.code == 2


@pytest.mark.parametrize("bad", [dict(confirm=False), dict(backend=None)])
def test_submit_needs_confirm_and_backend(bad):
    with pytest.raises(SystemExit) as e:
        ic.run("B", args(**bad), lambda be: pytest.fail("built"), {}, {})
    assert "--confirm" in str(e.value)


def test_submit_reaches_the_service_only_below_the_limit():
    build = lambda be: ([], [], ic.estimate(dict(data=1000)))           # noqa: E731
    with pytest.raises(AssertionError, match="IBM service contacted"):
        ic.run("B", args(), build, {}, {})


def test_family_check():
    ic.check_family(ns.backend("FakeMarrakesh"), "heron")
    ic.check_family(ns.backend("FakeNighthawk"), "nighthawk")
    with pytest.raises(SystemExit):
        ic.check_family(ns.backend("FakeNighthawk"), "heron")


def test_runtime_accepts_the_options():
    from qiskit_ibm_runtime import EstimatorV2, SamplerV2
    from ibm_plan_a import options
    from ibm_plan_b import OPTIONS
    be = ns.backend("FakeMarrakesh")
    e = EstimatorV2(mode=be, options=dict(options(1000, [1, 3, 5]), max_execution_time=300))
    assert e.options.resilience.zne.amplifier == "pea" and e.options.resilience.measure_mitigation is True
    assert e.options.twirling.enable_gates is True and tuple(e.options.resilience.zne.noise_factors) == (1, 3, 5)
    s = SamplerV2(mode=be, options=dict(OPTIONS, max_execution_time=300))
    assert s.options.twirling.enable_gates is False and s.options.max_execution_time == 300


@pytest.fixture(scope="module", params=["heron", "nighthawk"])
def plan_a_pubs(request):
    fam = ic.FAMILY[request.param]
    be = ns.backend(fam["fake"])
    pubs = []
    for role, (st, sector, E) in ic.states(3, 16.0, fam["pattern"]).items():
        t = ns.transpile_to(st, be)
        pubs.append(ic.entry(f"N3_{role}", "data", t, 1000, N=3, role=role))
        pubs[-1]["info"]["measured_qubits"] = t.layout.final_index_layout(filter_ancillas=True)
    return be, request.param, pubs


def test_pea_layers_can_be_learned(plan_a_pubs):
    """Every layer passes the noise learner's own validation, and the shot count is bases x factors x shots."""
    from ibm_plan_a import options
    from qiskit_ibm_runtime.noise_learner_v3.find_learning_protocol import find_learning_protocol
    from qiskit_ibm_runtime.noise_learner_v3.validation import validate_instruction
    be, _, pubs = plan_a_pubs
    layers, refs, data, trex = ic.pea_plan(be, ic.estimator_pubs(pubs, 16.0), options(9600, [1, 3, 5]))
    assert len(set(refs)) == len(layers) > 0 and trex > 0
    assert data == len(pubs) * 3 * 3 * 9600
    for q in layers:
        validate_instruction(q, be.target)
        assert "PAULI_LINDBLAD" in str(find_learning_protocol(q))


# --- extraction and analysis: the same code for hardware and dry run ---

def test_submit_and_retrieve_with_a_stub_service(tmp_path, monkeypatch):
    """The whole submit path against a local stub: ids saved first, results stored, no overwrite."""
    import qiskit_ibm_runtime
    from qiskit import QuantumCircuit
    from qiskit.primitives import BitArray, DataBin, PrimitiveResult, PubResult
    monkeypatch.setattr(ic, "IBM_DIR", str(tmp_path))
    be = ns.backend("FakeMarrakesh")
    seen = {}

    class Job:
        def __init__(self, pubs):
            self.pubs = pubs

        def job_id(self):
            return "stub1"

        def result(self):
            assert ic.read_json(str(tmp_path / "r"), "manifest.json")["jobs"][0]["job_id"] == "stub1"
            return PrimitiveResult([PubResult(DataBin(c=BitArray.from_counts({"01": s}, num_bits=2))) for _, _, s in self.pubs])

        def metrics(self):
            return dict(timestamps=dict(created="2027-01-01T00:00:00Z", finished="2027-01-01T00:01:00Z"), usage=dict(quantum_seconds=1))

    class Sampler:
        def __init__(self, mode, options):
            seen.update(options)

        def run(self, pubs):
            seen["job"] = Job(pubs)
            return seen["job"]
    monkeypatch.setattr(qiskit_ibm_runtime, "SamplerV2", Sampler)
    monkeypatch.setattr(ic, "_service", lambda: SimpleNamespace(backend=lambda name: be, job=lambda i: seen["job"]))
    qc = QuantumCircuit(156, 2)
    qc.x(0); qc.measure([0, 1], [0, 1])
    a = args(run_id="r", x=16.0, shots=100, cal_shots=100, seed=0, max_seconds=60)

    def build(be):
        return [ic.entry("c", "data", qc, 100)], [], ic.estimate(dict(data=100))
    ic.run("B", a, build, dict(noise_factors=[1]), {})
    m = ic.read_json(str(tmp_path / "r"), "manifest.json")
    assert m["status"] == "complete" and m["jobs"][0]["qpu_seconds"] == 1 and seen["max_execution_time"] <= 60
    assert ic.read_json(str(tmp_path / "r"), "sampler_counts.json")["circuits"][0]["counts"] == {"01": 100}
    with pytest.raises(SystemExit, match="never overwritten"):
        ic.run("B", a, build, {}, {})


def test_plan_a_submission_chain_with_stubs(tmp_path, monkeypatch, plan_a_pubs):
    """sampler -> noise learner -> estimator.  The estimator stub runs the package's real client-side preparation on the circuits
    reloaded from disk and the noise model reloaded from JSON, so only the network calls are replaced."""
    import qiskit_ibm_runtime
    import qiskit_ibm_runtime.noise_learner_v3 as nlm
    from ibm_plan_a import DEPTHS, options
    from qiskit.primitives import BitArray, DataBin, PrimitiveResult, PubResult
    from qiskit.quantum_info import PauliLindbladMap
    from qiskit_ibm_runtime.executor_estimator.prepare import prepare
    from qiskit_ibm_runtime.options_models import NoiseLearnerV3Options
    be, family, pubs = plan_a_pubs
    monkeypatch.setattr(ic, "IBM_DIR", str(tmp_path))
    jobs, limits, learned = {}, {}, []

    def job(kind, result):
        jobs[kind] = SimpleNamespace(job_id=lambda: kind, result=lambda: result, metrics=lambda: dict(usage=dict(quantum_seconds=2)))
        return jobs[kind]

    class Sampler:
        def __init__(self, mode, options):
            limits["s"] = options["max_execution_time"]

        def run(self, pubs):
            return job("S", PrimitiveResult([PubResult(DataBin(c=BitArray.from_counts({"0": s}))) for _, _, s in pubs]))

    class Learner:
        def __init__(self, mode, options):
            limits["n"] = NoiseLearnerV3Options(**options).max_execution_time

        def run(self, layers):
            learned[:] = [PauliLindbladMap.from_sparse_list([("X", [0], 1e-3 * (i + 1)), ("ZZ", [0, 1], 2e-3)], num_qubits=len(q.qubits))
                          for i, q in enumerate(layers)]
            return job("N", SimpleNamespace(to_pauli_lindblad_maps=lambda: learned))
    Real = qiskit_ibm_runtime.EstimatorV2

    class Estimator(Real):
        def run(self, ready):
            limits["e"] = self.options.max_execution_time
            prog, _ = prepare(ready, self.options, backend=be)
            assert len(prog.items) == len(ready) + 1
            assert [m.simplify() for _, m in self.options.resilience.layer_noise_model] == [m.simplify() for m in learned]
            n = [len(o) for _, o in ready]
            return job("E", PrimitiveResult([PubResult(DataBin(evs=np.ones(k), stds=np.ones(k), evs_noise_factors=np.ones((k, 3)),
                                                               stds_noise_factors=np.ones((k, 3)))) for k in n]))
    monkeypatch.setattr(qiskit_ibm_runtime, "SamplerV2", Sampler)
    monkeypatch.setattr(qiskit_ibm_runtime, "EstimatorV2", Estimator)
    monkeypatch.setattr(nlm, "NoiseLearnerV3", Learner)
    monkeypatch.setattr(ic, "_service", lambda: SimpleNamespace(backend=lambda name: be, job=lambda i: jobs[i]))
    opts = options(1000, [1, 3, 5])
    learn = dict(num_randomizations=32, shots_per_randomization=128, layer_pair_depths=DEPTHS)

    def build(be):
        e = ic.estimate(dict(c=1000, l=9000, d=10_000), dict(l="noise_learner", d="estimator"))
        return [ic.entry("cal0", "calibration", ic.calibration_isa(be.num_qubits, [0])[0], 100)], pubs, e
    settings = dict(noise_factors=[1, 3, 5], estimator_options=opts, learner_options=learn)
    a = args(run_id="r", backend_type=family, x=16.0, shots=1000, cal_shots=100, seed=0, max_seconds=60)
    ic.run("A", a, build, settings, {}, opts)
    m = ic.read_json(str(tmp_path / "r"), "manifest.json")
    assert m["status"] == "complete" and [j["kind"] for j in m["jobs"]] == ["sampler", "noise_learner", "estimator"]
    assert sum(limits.values()) <= 60 and len(limits) == 3
    assert len(ic.read_json(str(tmp_path / "r"), "estimator_results.json")["pubs"]) == len(pubs)
    # interrupted after learning: the estimator job is only sent with --confirm
    m["jobs"], m["status"] = m["jobs"][:2], "submitted"
    ic.write_json(str(tmp_path / "r"), "manifest.json", m)
    with pytest.raises(SystemExit, match="--confirm"):
        ic.retrieve("r")
    ic.retrieve("r", confirm=True)
    assert len(ic.read_json(str(tmp_path / "r"), "manifest.json")["jobs"]) == 3


def test_plan_b_analysis_recovers_noiseless_crossing():
    """Noiseless counts through the Plan B analysis give the exact K_c at every setting."""
    import ibm_analyze as an
    N, x, S = 3, 16.0, 10 ** 7
    man = dict(x=x, sampler_circuits=[dict(name=f"cal{b}", kind="calibration", measured_qubits=list(range(6))) for b in (0, 1)])
    counts = {"cal0": dict(shots=S, counts={"0" * 6: S}), "cal1": dict(shots=S, counts={"1" * 6: S})}
    rng = np.random.default_rng(3)
    from qiskit.quantum_info import Statevector
    for r, (st, sector, E) in ic.states(N, x, "heavyhex").items():
        for b in ns.BASES:
            qc = ns.measurement_circuit(st, N, b).remove_final_measurements(inplace=False)
            c = rng.multinomial(S, ic._norm(Statevector(qc).probabilities()))
            for al in (1, 3, 5):
                nm = f"{r}{b}{al}"
                man["sampler_circuits"].append(dict(name=nm, kind="data", N=N, role=r, basis=b, alpha=al, sector=sector, measured_qubits=list(range(6))))
                counts[nm] = dict(shots=S, counts={format(i, "06b"): int(v) for i, v in enumerate(c) if v})
    rows, _ = an.plan_b(man, counts, rng)
    assert len(rows) == 12
    assert all(abs(r["rel_error"]) < 2e-3 and abs(r["kept_A"] - 1) < 1e-6 for r in rows)


def test_plan_a_flags_a_dead_measurement_group():
    import ibm_analyze as an
    N, x = 3, 16.0
    P = ic.pauli_pieces(N, x)
    _, labels = ic.observables(N, x)
    rng = np.random.default_rng(4)
    pubs, info = [], []
    for r in "AB":
        t = {l: rng.uniform(0.1, 0.9) for l in labels}
        top = [sum(c * t[l] for l, c in zip(P[k][0].paulis.to_labels(), P[k][0].coeffs.real)) for k in ic.PIECES]
        ev = np.array([[v * np.exp(-0.1 * a) for a in (1, 3, 5)] for v in top + [t[l] for l in labels]])
        pubs.append(dict(name=f"N3_{r}", evs=ev[:, 0].tolist(), evs_noise_factors=ev.tolist(), stds_noise_factors=(0 * ev + 1e-3).tolist()))
        info.append(dict(name=f"N3_{r}", N=N))
    man, res = dict(x=x, estimator_pubs=info), dict(noise_factors=[1, 3, 5], pubs=pubs)
    assert an.plan_a(man, res, rng)[1] == []
    pubs[0]["evs_noise_factors"][4] = pubs[0]["stds_noise_factors"][4] = [0.0, 0.0, 0.0]
    assert any("exactly 0" in p for p in an.plan_a(man, res, rng)[1])


# --- Melzer ---

def test_melzer_parser_and_prediction(tmp_path):
    """Synthetic rows built from this repository's own exact values: a format test, not published data."""
    import melzer_check as mc
    p = mc.predict(16.0, 0.0, "FakeMarrakesh")
    assert abs(p["exact"]["E"] + 30.5644) < 1e-3 and abs(p["noiseless"]["E"] - p["exact"]["E"]) < 1e-5
    assert p["raw"]["E"] > p["readout_mitigated"]["E"] > p["exact"]["E"]
    f = tmp_path / "m.md"
    f.write_text(f"text\n\n| quantity | x | K | value | error | source |\n|---|---|---|---|---|---|\n| E | 16 | 0 | {p['exact']['E'] + 0.1} | 0.2 | synthetic |\n")
    assert mc.check(mc.parse(str(f)), "FakeMarrakesh")[0]["consistent"]
    f.write_text("| a | b |\n")
    with pytest.raises(ValueError):
        mc.parse(str(f))
