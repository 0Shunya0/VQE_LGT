"""
Phase 6, Plan B: Sampler with gate folding (cz -> cz^alpha, alpha = 1, 3, 5) and readout mitigation, analysed at all three
postselection levels.  N = 3, both sectors of the inner crossing, L = 1.

One sampler job: 2 sectors x 3 number-resolving measurement circuits x 3 folding factors = 18 data circuits, plus the
readout calibration (|0>, |1> on every used qubit) and a mirror circuit.  No twirling, no dynamical decoupling: this is the
'sampler' stack of Phase 5.

Run:  python scripts/ibm_plan_b.py [--backend-type heron|nighthawk]          (dry run, no network)
      python scripts/ibm_plan_b.py --mode submit --confirm --backend NAME --max-seconds S
Output: results/v2/ibm/<run_id>/ ; then  python scripts/ibm_analyze.py <run_id>
"""
import ibm_common as ic
import schwinger.noisesim as ns

N = 3
ALPHAS = (1, 3, 5)
OPTIONS = dict(twirling=dict(enable_gates=False, enable_measure=False), dynamical_decoupling=dict(enable=False))


def main(argv=None):
    a = ic.arguments(__doc__, shots=100_000).parse_args(argv)
    pattern = ic.FAMILY[a.backend_type]["pattern"]

    def build(be):
        data, mir, used = [], {}, set()
        for role, (st, sector, E) in ic.states(N, a.x, pattern).items():
            if role == "A":
                mir[f"N{N}_A"] = ns.transpile_to(st, be)
            for b in ns.BASES:
                isa = ns.transpile_to(ns.measurement_circuit(st, N, b), be)
                used |= set(ic.measured_qubits(isa))
                data += [ic.entry(f"N{N}_{role}_{b}_a{al}", "data", ic.fold_isa(isa, al), a.shots, N=N, role=role, basis=b, alpha=al,
                                  sector=sector, E_noiseless=E) for al in ALPHAS]
        ctl = ic.controls(mir, used, a.cal_shots)
        return ctl + data, [], ic.estimate({"calibration and mirror": sum(c["shots"] for c in ctl), "data": len(data) * a.shots})
    return ic.run("B", a, build, dict(primitive="SamplerV2", noise_factors=list(ALPHAS), sampler_options=OPTIONS), OPTIONS)


if __name__ == "__main__":
    main()
