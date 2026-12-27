"""
Phase 6, Plan A: Estimator with PEA zero-noise extrapolation, Pauli twirling (gates and measurement) and TREX; no
postselection.  N = 3 and 4, both sectors of the inner crossing, L = 1.

Three jobs: sampler (readout calibration and mirror circuits); NoiseLearnerV3 (Pauli-Lindblad noise of every distinct cz layer);
estimator with the learned noise: 4 circuits (N x sector), observables z, even, odd, N0 and every Pauli term separately, 3
qubit-wise commuting measurement bases, noise factors 1, 3, 5.  The estimator job can only be sent after learning has finished.
Every layer must be learned, and that usually dominates the QPU time (see the printed estimate); --learn-randomizations and
--learn-shots reduce it at the cost of a noisier noise model.

The dry run scales the fake device's twirled gate noise directly, i.e. it assumes perfect noise learning.

Run:  python scripts/ibm_plan_a.py [--backend-type heron|nighthawk]          (dry run, no network)
      python scripts/ibm_plan_a.py --mode submit --confirm --backend NAME --max-seconds S
Output: results/v2/ibm/<run_id>/ ; then  python scripts/ibm_analyze.py <run_id>
"""
import ibm_common as ic
import schwinger.noisesim as ns

DEPTHS = [0, 1, 2, 4, 16, 32]        # NoiseLearnerV3 default
LEARN_BASES = 9                     # measurement settings per layer and depth (NoiseLearnerV3 documentation)


def options(shots, factors):
    return dict(default_shots=shots,
                resilience=dict(measure_mitigation=True, zne_mitigation=True,
                                zne=dict(amplifier="pea", noise_factors=list(factors), extrapolator=["exponential", "linear"])),
                twirling=dict(enable_gates=True, enable_measure=True), dynamical_decoupling=dict(enable=False))


def main(argv=None):
    ap = ic.arguments(__doc__, shots=20_000)
    ap.add_argument("--Ns", type=int, nargs="+", choices=(3, 4), default=[3, 4])
    ap.add_argument("--noise-factors", type=float, nargs="+", default=[1, 3, 5])
    ap.add_argument("--learn-randomizations", type=int, default=32)
    ap.add_argument("--learn-shots", type=int, default=128, help="shots per learning circuit")
    a = ap.parse_args(argv)
    pattern = ic.FAMILY[a.backend_type]["pattern"]
    opts = options(a.shots, a.noise_factors)
    learn = dict(num_randomizations=a.learn_randomizations, shots_per_randomization=a.learn_shots, layer_pair_depths=DEPTHS)

    def build(be):
        pubs, mir, used = [], {}, set()
        for N in a.Ns:
            for role, (st, sector, E) in ic.states(N, a.x, pattern).items():
                isa = ns.transpile_to(st, be)
                pubs.append(ic.entry(f"N{N}_{role}", "data", isa, a.shots, N=N, role=role, sector=sector, E_noiseless=E))
                pubs[-1]["info"]["measured_qubits"] = isa.layout.final_index_layout(filter_ancillas=True)
                used |= set(pubs[-1]["info"]["measured_qubits"])
                if role == "A":
                    mir[f"N{N}_A"] = isa
        ctl = ic.controls(mir, used, a.cal_shots)
        layers, _, data, trex = ic.pea_plan(be, ic.estimator_pubs(pubs, a.x), opts)
        learning = f"noise learning ({len(layers)} layers)"
        return ctl, pubs, ic.estimate({"calibration and mirrors": sum(c["shots"] for c in ctl), "data": data, "TREX calibration": trex,
                                       learning: len(layers) * len(DEPTHS) * LEARN_BASES * a.learn_randomizations * a.learn_shots},
                                      {"data": "estimator", "TREX calibration": "estimator", learning: "noise_learner"})
    return ic.run("A", a, build, dict(primitive="EstimatorV2", noise_factors=a.noise_factors, estimator_options=opts, learner_options=learn), {}, opts)


if __name__ == "__main__":
    main()
