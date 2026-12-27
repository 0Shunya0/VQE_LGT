"""
Phase 6: shared code of the IBM hardware scripts (ibm_plan_a.py, ibm_plan_b.py, ibm_analyze.py).

SAFETY.  The default mode is `dry-run`: an offline fake backend, simulated locally, no network.  Only
`_service()` creates a QiskitRuntimeService, and it is reached only with `--mode submit --confirm` or
`--retrieve`.  Before anything is sent the QPU time is estimated twice (offline on the fake device, then on
the circuits compiled for the real one); above --max-seconds the script refuses and exits with code 2.  Each
job also carries a server-side `max_execution_time`.

BACKEND FAMILY (--backend-type)
  heron      heavy-hex lattice, heavyhex LUCJ pattern (dry run: FakeMarrakesh)
  nighthawk  square lattice, local LUCJ pattern       (dry run: FakeNighthawk)

RUN DIRECTORY results/v2/ibm/<run_id>/, the same files in both modes:
  manifest.json            settings, circuits, QPU estimate, qubit calibration snapshot, job ids and timestamps
  circuits.qpy             every circuit sent (compiled for the device)
  sampler_counts.json      counts per circuit: readout calibration, mirror circuits, Plan B data
  estimator_results.json   Plan A only: expectation values and errors at every noise factor
  noise_model.json         Plan A on hardware only: learned Pauli-Lindblad noise (record; the analysis does not read it)
Dry-run results are wrapped in the same PrimitiveResult containers as hardware results and go through the same
extraction code (`save_sampler`, `save_estimator`).

CONTROLS in every run, same job batch as the data
  calibration  all used qubits prepared in |0> and in |1>, giving P(1|0) and P(0|1) per qubit
  mirror       U followed by U^-1 for each branch-A state circuit; the ideal outcome is all zeros
"""
import argparse
import datetime
import json
import os
import sys

for _v in ("OMP_NUM_THREADS", "OPENBLAS_NUM_THREADS", "MKL_NUM_THREADS", "RAYON_NUM_THREADS"):
    os.environ.setdefault(_v, "1")

import numpy as np

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, ROOT)
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import schwinger.ansatze as az
import schwinger.estimators as est
import schwinger.lattice as lat
import schwinger.noisesim as ns
from schwinger.results_io import PACKAGES, V2_DIR, _git, _version
from phase3_lucj import reference, sectors  # noqa: E402

IBM_DIR = os.path.join(V2_DIR, "ibm")
FAMILY = dict(heron=dict(pattern="heavyhex", fake="FakeMarrakesh", max_degree=3),
              nighthawk=dict(pattern="local", fake="FakeNighthawk", max_degree=4))
RATE = 13.0 / (5 * 8192)             # s per shot, measured on ibm_marrakesh (phase5_qpu.json meta)
ISA = {"cz", "sx", "x", "rz", "measure", "barrier"}


def arguments(doc, shots):
    ap = argparse.ArgumentParser(description=doc, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--mode", choices=("dry-run", "submit"), default="dry-run")
    ap.add_argument("--confirm", action="store_true", help="required together with --mode submit")
    ap.add_argument("--retrieve", metavar="RUN_ID", help="fetch the results of a submitted run (contacts IBM)")
    ap.add_argument("--backend-type", choices=sorted(FAMILY), default="heron")
    ap.add_argument("--backend", help="device name; required with --mode submit")
    ap.add_argument("--x", type=float, choices=(1.0, 16.0), default=16.0, help="couplings with Phase 5 parameters")
    ap.add_argument("--shots", type=int, default=shots)
    ap.add_argument("--cal-shots", type=int, default=10_000, help="shots of each calibration and mirror circuit")
    ap.add_argument("--max-seconds", type=float, default=600.0, help="refuse to submit above this QPU estimate")
    ap.add_argument("--run-id")
    ap.add_argument("--seed", type=int, default=20261231, help="dry-run sampling seed")
    return ap


def now():
    return datetime.datetime.now(datetime.timezone.utc).isoformat(timespec="seconds")


# --- IBM access (never reached in dry-run mode) ------------------------------------

def _service():
    from qiskit_ibm_runtime import QiskitRuntimeService
    return QiskitRuntimeService()


def check_family(backend, family):
    """The LUCJ pattern must fit the lattice: heavy-hex has maximum degree 3, a square lattice 4."""
    deg = {}
    for a, b in {tuple(sorted(e)) for e in backend.coupling_map.get_edges()}:
        deg[a], deg[b] = deg.get(a, 0) + 1, deg.get(b, 0) + 1
    if max(deg.values()) != FAMILY[family]["max_degree"]:
        raise SystemExit(f"{backend.name}: maximum qubit degree {max(deg.values())} does not match --backend-type {family}")


# --- circuits ----------------------------------------------------------------------

def states(N, x, pattern, L=1):
    """{'A','B'}: (state circuit, sector, noiseless energy) at the Phase 5 parameters."""
    P = np.load(os.path.join(V2_DIR, "phase5_params.npz"))
    out = {}
    for role, s in zip("AB", sectors(N)):
        th = P[f"N{N}_x{x:g}_{pattern}_s{s[0]}-{s[1]}_L{L}"]
        U = reference(N, x, s)["orbitals"]
        A = az.LUCJPairs(N, x, s, L, pattern, U)
        out[role] = (ns.state_circuit(N, s, U, A.ffsim_operator(th), swap=(role == "B")),
                     list(s) if role == "A" else [s[1], s[0]], A.energy(th))
    return out


def fold_isa(qc, alpha):
    """cz -> cz^alpha on a compiled circuit, with barriers so that nothing can merge the copies."""
    if alpha % 2 == 0:
        raise ValueError("gate folding needs an odd factor")
    out = qc.copy_empty_like()
    for ins in qc.data:
        for r in range(alpha if ins.operation.name == "cz" else 1):
            if r:
                out.barrier(ins.qubits)
            out.append(ins.operation, ins.qubits, ins.clbits)
    return out


def mirror_isa(state_isa):
    """U, barrier, U^-1, measure: inverse built from the same native gates (sx^-1 = rz(pi) sx rz(pi))."""
    from qiskit import QuantumCircuit
    idx = lambda ins: [state_isa.find_bit(q).index for q in ins.qubits]        # noqa: E731
    body = [ins for ins in state_isa.data if ins.operation.name != "barrier"]
    active = sorted({q for ins in body for q in idx(ins)})
    out = QuantumCircuit(state_isa.num_qubits, len(active))
    for ins in body:
        out.append(ins.operation, idx(ins))
    out.barrier(active)
    for ins in reversed(body):
        q, name = idx(ins), ins.operation.name
        if name == "rz":
            out.rz(-float(ins.operation.params[0]), q[0])
        elif name == "sx":
            out.rz(np.pi, q[0]); out.sx(q[0]); out.rz(np.pi, q[0])
        elif name in ("x", "cz"):
            getattr(out, name)(*q)
        else:
            raise ValueError(name)
    out.barrier(active)
    out.measure(active, range(len(active)))
    return out


def calibration_isa(n_phys, qubits):
    from qiskit import QuantumCircuit
    out = []
    for b in (0, 1):
        qc = QuantumCircuit(n_phys, len(qubits))
        if b:
            qc.x(qubits)
        qc.barrier(qubits)
        qc.measure(qubits, range(len(qubits)))
        out.append(qc)
    return out


def measured_qubits(isa):
    m = [None] * isa.num_clbits
    for ins in isa.data:
        if ins.operation.name == "measure":
            m[isa.find_bit(ins.clbits[0]).index] = isa.find_bit(ins.qubits[0]).index
    return m


def entry(name, kind, isa, shots, **info):
    bad = set(isa.count_ops()) - ISA
    if bad:
        raise ValueError(f"{name}: gates outside the expected native set: {sorted(bad)}")
    cz = lambda g: g.operation.num_qubits == 2 and g.operation.name != "barrier"      # noqa: E731
    return dict(name=name, kind=kind, circuit=isa, shots=shots,
                info=dict(info, cz=int(isa.count_ops().get("cz", 0)), cz_depth=int(isa.depth(cz)), measured_qubits=measured_qubits(isa)))


def controls(state_isas, used, cal_shots):
    """Calibration (two preparations) of all used qubits and one mirror circuit per state circuit given."""
    n = next(iter(state_isas.values())).num_qubits
    mir = {k: mirror_isa(c) for k, c in state_isas.items()}
    used = sorted(set(used).union(*[measured_qubits(c) for c in mir.values()]))
    out = [entry(f"cal{b}", "calibration", c, cal_shots, prepared=b) for b, c in enumerate(calibration_isa(n, used))]
    return out + [entry(f"mirror_{k}", "mirror", c, cal_shots) for k, c in mir.items()]


def snapshot(backend, qubits, circuits):
    """Reported calibration of the used qubits and couplers at compile time."""
    t = backend.target
    pairs = sorted({tuple(c.find_bit(q).index for q in i.qubits) for c in circuits for i in c.data if i.operation.name == "cz"})
    props = backend.properties()

    def get(d, k):
        v = d.get(k)
        return None if v is None else v.error
    return dict(last_update=str(getattr(props, "last_update_date", None)),
                qubits=[dict(q=int(q), t1=t.qubit_properties[q].t1, t2=t.qubit_properties[q].t2, sx_error=get(t["sx"], (q,)),
                             readout_error=get(t["measure"], (q,))) for q in qubits],
                cz=[dict(pair=list(p), error=get(t["cz"], p) if p in t["cz"] else get(t["cz"], p[::-1])) for p in pairs])


# --- dry-run execution ------------------------------------------------------------------

def _dist(isa, be, alpha=1, twirl=False):
    """Exact outcome distribution with the Phase 5 'device' noise model (gates, idle relaxation), without readout
    error, and the per-clbit readout rates."""
    cq, phys, meas = ns.compact(isa)
    nm, relax, ro = ns.noise_model("device", cq, phys, alpha, twirl, be=be)
    p = ns.simulate(ns.schedule(cq, phys, be), meas, nm, relax, be.dt)
    return p, np.array([ro[q] for q in meas])


def _dry_sample(task):
    """Boolean outcomes (shots, clbits) of one circuit."""
    kind, isa, shots, fake, prepared, seed = task
    be, rng = ns.backend(fake), np.random.default_rng(seed)
    if kind == "calibration":                       # product state: every qubit independent
        q = measured_qubits(isa)
        ro = np.array(ns.device_data(be, q)["readout"])
        p1 = 1 - ro[:, 1] if prepared else ro[:, 0]
        return rng.random((shots, len(q))) < p1
    p, ro = _dist(isa, be)
    lab = rng.choice(len(p), size=shots, p=_norm(ns.apply_readout(p, ro)))
    return ((lab[:, None] >> np.arange(isa.num_clbits)) & 1).astype(bool)


def _norm(p):
    p = np.clip(p, 0, None)
    return p / p.sum()


def dry_sampler(entries, fake, seed, workers):
    """PrimitiveResult with one BitArray 'c' per circuit, as SamplerV2 returns."""
    from concurrent.futures import ProcessPoolExecutor
    from qiskit.primitives import BitArray, DataBin, PrimitiveResult, PubResult
    tasks = [(e["kind"], e["circuit"], e["shots"], fake, e["info"].get("prepared"), [seed, i]) for i, e in enumerate(entries)]
    with ProcessPoolExecutor(workers) as pool:
        bits = list(pool.map(_dry_sample, tasks))
    return PrimitiveResult([PubResult(DataBin(c=BitArray.from_bool_array(b, order="little"))) for b in bits])


def pauli_pieces(N, x):
    """{piece: (SparsePauliOp without its identity part, constant)} for H(K=0) = z + even + odd, and for N_0.
    Qubit q of the operator is lattice mode q (blocked order)."""
    from qiskit.quantum_info import SparsePauliOp
    n_q = 2 * N
    I = SparsePauliOp("I" * n_q)
    n = lambda q: (I - SparsePauliOp.from_sparse_list([("Z", [q], 1.0)], n_q)) / 2      # noqa: E731
    bg, link, z = lat.background(N), 0 * I, 0 * I
    for j in range(N - 1):
        link = (link + n(lat.mode(j, 0, N)) + n(lat.mode(j, 1, N)) - float(bg[j]) * I).simplify()
        z = z + link @ link
    ops = dict(z=z, n0=sum((n(lat.mode(j, 0, N)) for j in range(N)), 0 * I))
    for b in ("even", "odd"):
        ops[b] = SparsePauliOp.from_sparse_list([(P, list(pr), -x / 2) for pr in ns.pairs(N, b) for P in ("XX", "YY")], n_q)
    out = {}
    for k, op in ops.items():
        op = op.simplify()
        ident = ~(op.paulis.x.any(1) | op.paulis.z.any(1))
        const = float(op.coeffs[ident].real.sum())
        out[k] = (SparsePauliOp(op.paulis[~ident], op.coeffs[~ident].real), const)
    return out


PIECES = ("z", "even", "odd", "n0")


def observables(N, x):
    """The four summed observables first (z, even, odd, n0), then every distinct Pauli term alone.  The single terms cost no
    extra shots and expose a missing measurement group (v1's Estimator jobs returned 0 +/- 0 for one group)."""
    from qiskit.quantum_info import SparsePauliOp
    P = pauli_pieces(N, x)
    labels = sorted({l for k in PIECES for l in P[k][0].paulis.to_labels()})
    return [P[k][0] for k in PIECES] + [SparsePauliOp(l) for l in labels], labels


def _dry_estimate(task):
    """evs and stds at each noise factor for one state circuit: Pauli-twirled device noise scaled by the factor, twirled
    readout corrected as TREX does (symmetrized flips, divided out per Pauli)."""
    isa, N, x, shots, factors, fake, seed = task
    be, rng = ns.backend(fake), np.random.default_rng(seed)
    layout = isa.layout.final_index_layout(filter_ancillas=True)
    obs, _ = observables(N, x)
    lab = np.arange(4 ** N)
    evs, var = np.zeros((len(obs), len(factors))), np.zeros((len(obs), len(factors)))
    for basis in "ZXY":
        qc = isa.copy()
        from qiskit import ClassicalRegister
        qc.add_register(ClassicalRegister(2 * N, "c"))
        for i, q in enumerate(layout):
            if basis == "Y":
                qc.rz(-np.pi / 2, q)
            if basis != "Z":
                qc.rz(np.pi / 2, q); qc.sx(q); qc.rz(np.pi / 2, q)
            qc.measure(q, i)
        for j, al in enumerate(factors):
            p, ro = _dist(qc, be, al, twirl=True)
            flip = ro.mean(1)
            cnt = rng.multinomial(shots, _norm(ns.apply_readout(p, np.stack([flip, flip], 1)))) / shots
            sgn = [(1 - 2.0 * ((lab >> q) & 1)) / (1 - 2 * flip[q]) for q in range(2 * N)]
            for i, op in enumerate(obs):
                v = np.zeros(4 ** N)
                for l, c in zip(op.paulis.to_labels(), op.coeffs.real):
                    if set(l) <= {"I", basis}:
                        v += c * np.prod([sgn[2 * N - 1 - k] for k, ch in enumerate(l) if ch != "I"], axis=0)
                m = cnt @ v
                evs[i, j] += m
                var[i, j] += (cnt @ v ** 2 - m ** 2) / shots
    return evs, np.sqrt(var)


def dry_estimator(pubs, x, shots, factors, fake, seed, workers):
    """PrimitiveResult with the data fields EstimatorV2 returns when ZNE is on."""
    from concurrent.futures import ProcessPoolExecutor
    from qiskit.primitives import DataBin, PrimitiveResult, PubResult
    tasks = [(p["circuit"], p["info"]["N"], x, shots, factors, fake, [seed, 1000 + i]) for i, p in enumerate(pubs)]
    with ProcessPoolExecutor(min(workers, len(tasks))) as pool:
        out = list(pool.map(_dry_estimate, tasks))
    res = []
    for e, s in out:
        v, _ = est._fit_exp(factors, e.T, np.zeros(len(e)))
        jk = [est._fit_exp(np.delete(factors, i), np.delete(e.T, i, 0), np.zeros(len(e)))[0] for i in range(len(factors))]
        res.append(PubResult(DataBin(evs=v, stds=est.jackknife_se(jk), evs_noise_factors=e, stds_noise_factors=s, shape=(len(e),))))
    return PrimitiveResult(res)


# --- files --------------------------------------------------------------------------------

def write_json(run_dir, name, obj):
    path = os.path.join(run_dir, name)
    with open(path + ".tmp", "w", encoding="utf-8", newline="\n") as f:
        json.dump(obj, f, indent=1)
        f.write("\n")
    os.replace(path + ".tmp", path)


def read_json(run_dir, name):
    with open(os.path.join(run_dir, name), encoding="utf-8") as f:
        return json.load(f)


def save_sampler(run_dir, manifest, result):
    rows = []
    for e, pub in zip(manifest["sampler_circuits"], result, strict=True):
        counts = {k: int(v) for k, v in pub.data.c.get_counts().items()}
        rows.append(dict(name=e["name"], kind=e["kind"], shots=int(sum(counts.values())), counts=counts))
    write_json(run_dir, "sampler_counts.json", dict(bit_order="rightmost character = clbit 0", circuits=rows))


def save_estimator(run_dir, manifest, result):
    rows = []
    for e, pub in zip(manifest["estimator_pubs"], result, strict=True):
        d = pub.data
        rows.append(dict(name=e["name"], evs=np.asarray(d.evs).tolist(), stds=np.asarray(d.stds).tolist(),
                         evs_noise_factors=np.asarray(d.evs_noise_factors).tolist(),
                         stds_noise_factors=np.asarray(d.stds_noise_factors).tolist()))
    write_json(run_dir, "estimator_results.json", dict(noise_factors=manifest["settings"]["noise_factors"], pubs=rows))


def estimator_pubs(pubs, x):
    """(circuit, observables on the physical qubits) for EstimatorV2."""
    return [(p["circuit"], [op.apply_layout(p["info"]["measured_qubits"], p["circuit"].num_qubits) for op in observables(p["info"]["N"], x)[0]])
            for p in pubs]


def pea_plan(be, ready, options):
    """What a PEA run needs, from the runtime package's own client-side code (offline): the layers whose noise must be learned,
    their reference names, and the shots of the data and TREX programs."""
    from qiskit.quantum_info import PauliLindbladMap
    from qiskit_ibm_runtime import EstimatorV2
    from qiskit_ibm_runtime.executor_estimator.prepare import prepare
    e = EstimatorV2(mode=be, options=options)
    layers = e.find_unique_layers(ready, types="gates")
    e.options.resilience.layer_noise_model = [(q, PauliLindbladMap.identity(len(q.qubits))) for q in layers]          # placeholder
    prog, _ = prepare(ready, e.options, backend=be)
    shots = [prog.shots * int(np.prod(i.shape)) for i in prog.items]                # one item per pub, then the TREX calibration
    return layers, layer_refs(layers), sum(shots[:len(ready)]), sum(shots[len(ready):])


def layer_refs(layers):
    from qiskit_ibm_runtime.executor_estimator.prepare import InjectNoise, get_annotation
    return [get_annotation(q.operation, InjectNoise).ref for q in layers]


def save_noise(run_dir, man, result):
    maps = result.to_pauli_lindblad_maps()
    if len(maps) != len(man["layer_refs"]):
        raise SystemExit("the noise learner returned a different number of layers than requested")
    write_json(run_dir, "noise_model.json", dict(layers=[dict(ref=r, num_qubits=m.num_qubits, terms=[[p, list(map(int, q)), float(c)] for p, q, c in m.to_sparse_list()])
                                                 for r, m in zip(man["layer_refs"], maps)]))


def print_estimate(e, max_seconds):
    print("QPU-time estimate (%.3g s per shot, measured on ibm_marrakesh in v1):" % RATE)
    for k, v in e["shots"].items():
        print(f"  {k:<28s} {v:>12,d} shots  {v * RATE:8.1f} s")
    print(f"  {'total':<28s} {sum(e['shots'].values()):>12,d} shots  {e['seconds']:8.1f} s   (limit {max_seconds:g} s)", flush=True)


def estimate(shots, jobs=None):
    """shots: {what: shots}; jobs: {what: job kind}, default everything in the sampler job."""
    by = {}
    for k, v in shots.items():
        kind = (jobs or {}).get(k, "sampler")
        by[kind] = by.get(kind, 0.0) + float(v * RATE)
    return dict(shots={k: int(v) for k, v in shots.items()}, seconds=float(sum(shots.values()) * RATE), jobs=by, rate_s_per_shot=RATE)


def run(plan, a, build, settings, sampler_options, estimator_options=None):
    """Prepare, estimate, then dry-run or submit.  build(backend) -> (sampler entries, estimator pubs, estimate)."""
    from qiskit import qpy
    if a.retrieve:
        return retrieve(a.retrieve, confirm=a.confirm)
    fam = FAMILY[a.backend_type]
    be, submit = ns.backend(fam["fake"]), a.mode == "submit"
    if submit and not (a.confirm and a.backend):
        raise SystemExit("--mode submit needs --backend NAME and --confirm")
    entries, pubs, e = build(be)
    print(f"Plan {plan}, {a.mode}, {a.backend_type} ({fam['pattern']} LUCJ), compiled for {be.name}")
    print_estimate(e, a.max_seconds)

    def refuse(e):
        if e["seconds"] > a.max_seconds:
            print(f"REFUSED: estimate {e['seconds']:.0f} s is above --max-seconds {a.max_seconds:g}. Nothing was submitted.")
            raise SystemExit(2)
    if submit:
        refuse(e)
        service = _service()
        be = service.backend(a.backend)
        check_family(be, a.backend_type)
        entries, pubs, e = build(be)
        print(f"Recompiled for {be.name}")
        print_estimate(e, a.max_seconds)
        refuse(e)
    elif e["seconds"] > a.max_seconds:
        print("(dry run: a real submission with these settings would be refused)")
    run_id = a.run_id or f"plan{plan}_{a.mode}_{be.name}_{datetime.datetime.now(datetime.timezone.utc):%Y%m%dT%H%M%S}"
    run_dir = os.path.join(IBM_DIR, run_id)
    if os.path.exists(os.path.join(run_dir, "manifest.json")) and (submit or read_json(run_dir, "manifest.json")["mode"] == "submit"):
        raise SystemExit(f"{run_dir} exists; a hardware run is never overwritten, choose another --run-id")
    os.makedirs(run_dir, exist_ok=True)
    circuits = [q["circuit"] for q in entries + pubs]
    with open(os.path.join(run_dir, "circuits.qpy"), "wb") as f:
        qpy.dump(circuits, f)
    used = sorted({q for c in circuits for i in c.data if i.operation.name != "barrier" for q in (c.find_bit(b).index for b in i.qubits)})
    strip = lambda rows: [dict(name=q["name"], kind=q["kind"], shots=q["shots"], **q["info"]) for q in rows]      # noqa: E731
    man = dict(plan=plan, run_id=run_id, mode=a.mode, status="prepared", backend=be.name, backend_type=a.backend_type,
               pattern=fam["pattern"], x=a.x, L=1, created_utc=now(), settings=dict(settings, shots=a.shots, cal_shots=a.cal_shots),
               qpu_estimate=e, max_seconds=a.max_seconds, git_commit=_git("rev-parse", "HEAD"),
               packages={p: _version(p) for p in PACKAGES + ("qiskit-ibm-runtime",) if _version(p)},
               dry_run_seed=None if submit else a.seed, calibration_snapshot=snapshot(be, used, circuits),
               sampler_circuits=strip(entries), estimator_pubs=strip(pubs), jobs=[])
    write_json(run_dir, "manifest.json", man)
    if submit:
        _submit(run_dir, man, be, entries, pubs, sampler_options, estimator_options)
        return retrieve(run_id, service, confirm=True)
    workers = min(8, os.cpu_count() or 1)
    t = now()
    save_sampler(run_dir, man, dry_sampler(entries, fam["fake"], a.seed, workers))
    man["jobs"].append(dict(kind="sampler", job_id="dry-run", created=t, finished=now(), qpu_seconds=None))
    if pubs:
        t = now()
        save_estimator(run_dir, man, dry_estimator(pubs, a.x, a.shots, settings["noise_factors"], fam["fake"], a.seed, workers))
        man["jobs"].append(dict(kind="estimator", job_id="dry-run", created=t, finished=now(), qpu_seconds=None))
    man["status"] = "complete"
    write_json(run_dir, "manifest.json", man)
    print("wrote", run_dir)
    return run_dir


def _record(run_dir, man, kind, job):
    """Job ids are written to the manifest as soon as each job exists."""
    man["jobs"].append(dict(kind=kind, job_id=job.job_id(), created=now(), finished=None, qpu_seconds=None))
    man["status"] = "submitted"
    write_json(run_dir, "manifest.json", man)
    print(kind, "job", job.job_id(), flush=True)


def _limit(man, kind):
    """Server-side limit of one job: its estimate scaled so that all limits together stay within --max-seconds."""
    e = man["qpu_estimate"]
    return max(1, int(e["jobs"][kind] * man["max_seconds"] / e["seconds"]))


def _submit(run_dir, man, be, entries, pubs, sampler_options, estimator_options):
    """Hardware only.  Sampler job, then for Plan A the noise-learning job; the estimator job needs its result and is sent by
    `retrieve`."""
    from qiskit_ibm_runtime import SamplerV2
    s = SamplerV2(mode=be, options=dict(sampler_options, max_execution_time=_limit(man, "sampler")))
    _record(run_dir, man, "sampler", s.run([(q["circuit"], None, q["shots"]) for q in entries]))
    if pubs:
        from qiskit_ibm_runtime.noise_learner_v3 import NoiseLearnerV3
        layers, man["layer_refs"], _, _ = pea_plan(be, estimator_pubs(pubs, man["x"]), estimator_options)
        nl = NoiseLearnerV3(mode=be, options=dict(man["settings"]["learner_options"], max_execution_time=_limit(man, "noise_learner")))
        _record(run_dir, man, "noise_learner", nl.run(layers))


def _submit_estimator(run_dir, man, be):
    """Hardware only.  Estimator job with the learned noise, from the stored circuits, so it also works after an interruption."""
    from qiskit import qpy
    from qiskit.quantum_info import PauliLindbladMap
    from qiskit_ibm_runtime import EstimatorV2
    with open(os.path.join(run_dir, "circuits.qpy"), "rb") as f:
        circuits = qpy.load(f)[len(man["sampler_circuits"]):]
    ready = estimator_pubs([dict(circuit=c, info=i) for c, i in zip(circuits, man["estimator_pubs"], strict=True)], man["x"])
    options = man["settings"]["estimator_options"]
    layers, refs, _, _ = pea_plan(be, ready, options)
    learned = {q["ref"]: q for q in read_json(run_dir, "noise_model.json")["layers"]}
    if set(refs) != set(learned):
        raise SystemExit("the layers of the stored circuits differ from the learned ones; nothing submitted")
    e = EstimatorV2(mode=be, options=dict(options, max_execution_time=_limit(man, "estimator")))
    e.options.resilience.layer_noise_model = [
        (q, PauliLindbladMap.from_sparse_list([(p, i, c) for p, i, c in learned[r]["terms"]], num_qubits=learned[r]["num_qubits"]))
        for q, r in zip(layers, refs)]
    _record(run_dir, man, "estimator", e.run(ready))


def retrieve(run_id, service=None, confirm=False):
    """Wait for and store the results of a submitted run.  Safe to repeat.  If a Plan A run was interrupted before its estimator
    job was sent, `--retrieve RUN_ID --confirm` sends it."""
    run_dir = os.path.join(IBM_DIR, run_id)
    man = read_json(run_dir, "manifest.json")
    if man["mode"] != "submit":
        raise SystemExit("not a hardware run")
    service = service or _service()
    save = dict(sampler=save_sampler, noise_learner=save_noise, estimator=save_estimator)
    i = 0
    while i < len(man["jobs"]):
        j = man["jobs"][i]
        job = service.job(j["job_id"])
        result = job.result()
        save[j["kind"]](run_dir, man, result)
        m = job.metrics()
        j.update(created=m.get("timestamps", {}).get("created"), finished=m.get("timestamps", {}).get("finished"),
                 qpu_seconds=m.get("usage", {}).get("quantum_seconds"))
        write_json(run_dir, "manifest.json", man)
        i += 1
        if i == len(man["jobs"]) and j["kind"] == "noise_learner":
            if not confirm:
                raise SystemExit("noise learned, estimator job not sent yet: repeat with --confirm to submit it")
            _submit_estimator(run_dir, man, service.backend(man["backend"]))
    missing = set(man["qpu_estimate"]["jobs"]) - {j["kind"] for j in man["jobs"]}
    if missing:
        raise SystemExit(f"jobs never submitted: {sorted(missing)}; start a new run")
    man["status"] = "complete"
    write_json(run_dir, "manifest.json", man)
    print("wrote", run_dir)
    return run_dir
