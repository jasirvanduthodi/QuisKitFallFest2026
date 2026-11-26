"""Audit 32 train–test kernel entries with a simulated or IBM Runtime sampler."""

import argparse
import json
import os
from pathlib import Path

import numpy as np
from qiskit import QuantumCircuit
from qiskit.circuit import ParameterVector
from qiskit.transpiler.preset_passmanagers import generate_preset_pass_manager
from qiskit_aer import AerSimulator
from qiskit_ibm_runtime import QiskitRuntimeService, SamplerV2
from qiskit_ibm_runtime.fake_provider import FakeManilaV2

from benchmark import N_QUBITS, SEED, compact_split, encode, feature_map, transform

PAIR_COUNT = 32


def distribution(counts):
    values = np.zeros(2**N_QUBITS)
    for bits, count in counts.items():
        values[int(bits, 2)] = count
    return values / values.sum()


def prepare(path, backend):
    splits, _ = compact_split(path)
    (train, _, test), _, _, _ = transform(splits)
    rng = np.random.default_rng(SEED)
    left = train[rng.choice(len(train), PAIR_COUNT, replace=False)]
    right = test[rng.choice(len(test), PAIR_COUNT, replace=False)]
    circuit = feature_map()
    left_params = ParameterVector("left", N_QUBITS)
    right_params = ParameterVector("right", N_QUBITS)
    overlap = circuit.assign_parameters(left_params).compose(
        circuit.assign_parameters(right_params).inverse()
    )
    overlap.measure_all()
    manager = generate_preset_pass_manager(
        backend=backend, optimization_level=3, seed_transpiler=SEED
    )
    compiled = manager.run(overlap)
    pairs = [
        compiled.assign_parameters(dict(zip([*left_params, *right_params], [*x, *y])))
        for x, y in zip(left, right)
    ]
    measured = {
        compiled.find_bit(op.clbits[0]).index: compiled.find_bit(op.qubits[0]).index
        for op in compiled.data
        if op.operation.name == "measure"
    }
    layout = [measured[index] for index in range(N_QUBITS)]
    calibration = []
    for basis in range(2**N_QUBITS):
        readout = QuantumCircuit(N_QUBITS)
        for bit in range(N_QUBITS):
            if basis & (1 << bit):
                readout.x(bit)
        readout.measure_all()
        calibration.append(readout)
    calibrator = generate_preset_pass_manager(
        backend=backend, optimization_level=1, initial_layout=layout, seed_transpiler=SEED
    )
    ideal = np.abs(np.sum(encode(circuit, left) * encode(circuit, right).conj(), axis=1)) ** 2
    stats = {
        "logical_qubits": N_QUBITS,
        "measured_physical_qubits": layout,
        "transpiled_depth": compiled.depth(),
        "two_qubit_gates": sum(len(op.qubits) == 2 for op in compiled.data),
    }
    return [*pairs, *calibrator.run(calibration)], ideal, stats


def run(path, shots=2048, hardware=None):
    if hardware:
        token = os.environ.get("IBM_QUANTUM_API_KEY")
        config = {"channel": "ibm_quantum_platform", "token": token} if token else {}
        if os.environ.get("IBM_QUANTUM_INSTANCE"):
            config["instance"] = os.environ["IBM_QUANTUM_INSTANCE"]
        backend = QiskitRuntimeService(**config).backend(hardware)
    else:
        backend = FakeManilaV2()

    circuits, ideal, stats = prepare(path, backend)
    if hardware:
        job = SamplerV2(mode=backend).run(circuits, shots=shots)
        job_id = job.job_id()
        print(f"IBM Runtime job ID {job_id}", flush=True)
        counts = [pub.data.meas.get_counts() for pub in job.result()]
    else:
        simulator = AerSimulator.from_backend(backend)
        result = simulator.run(circuits, shots=shots, seed_simulator=SEED).result()
        counts = result.get_counts()
        job_id = None

    probs = np.stack([distribution(sample) for sample in counts])
    raw = probs[:PAIR_COUNT]
    confusion = probs[PAIR_COUNT:].T
    corrected = np.clip(raw @ np.linalg.pinv(confusion).T, 0, 1)
    corrected /= corrected.sum(axis=1, keepdims=True)
    return {
        "mode": "IBM hardware" if hardware else "Aer calibration-snapshot noise simulation",
        "backend": backend.name,
        "job_id": job_id,
        "shots_per_circuit": shots,
        "circuits": len(circuits),
        **stats,
        "raw_mean_absolute_error": float(np.mean(np.abs(raw[:, 0] - ideal))),
        "corrected_mean_absolute_error": float(np.mean(np.abs(corrected[:, 0] - ideal))),
        "pairs": [
            {"ideal": float(exact), "raw": float(observed), "corrected": float(mitigated)}
            for exact, observed, mitigated in zip(ideal, raw[:, 0], corrected[:, 0])
        ],
    }


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("dataset", type=Path)
    parser.add_argument("--shots", type=int, default=2048)
    parser.add_argument("--backend", help="Submit to this named IBM backend and wait for results")
    parser.add_argument("--output", type=Path)
    args = parser.parse_args()
    if args.shots <= 0:
        parser.error("--shots must be positive")
    result = run(args.dataset, args.shots, args.backend)
    output = args.output or Path("hardware_results.json" if args.backend else "noise_results.json")
    output.write_text(json.dumps(result, indent=2, allow_nan=False) + "\n")
    print(json.dumps({key: value for key, value in result.items() if key != "pairs"}, indent=2))


if __name__ == "__main__":
    main()
