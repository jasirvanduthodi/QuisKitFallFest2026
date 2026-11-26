"""Fast checks for the kernel and analyst review policy."""

import unittest

import numpy as np
from qiskit.quantum_info import Statevector
from sklearn.svm import SVC

from benchmark import encode, feature_map, fidelity, review_threshold
from hardware_audit import distribution


class BenchmarkTests(unittest.TestCase):
    def test_fidelity_matches_compute_uncompute(self):
        circuit = feature_map()
        angles = np.array([[0.1, 0.5, 0.8], [0.8, 0.2, 1.5], [0.1, 0.5, 0.8]])
        states = encode(circuit, angles)
        kernel = fidelity(states, states)
        overlap = circuit.assign_parameters(angles[0]).compose(
            circuit.assign_parameters(angles[1]).inverse()
        )
        self.assertAlmostEqual(kernel[0, 1], abs(Statevector.from_instruction(overlap)[0]) ** 2)
        np.testing.assert_allclose(kernel.diagonal(), np.ones(3))
        np.testing.assert_allclose(kernel[:, 0], kernel[:, 2])

    def test_support_only_scoring_matches_svc(self):
        angles = np.random.default_rng(42).uniform(0, 1, (24, 3))
        states = encode(feature_map(), angles)
        labels = np.tile([0, 1], 10)
        model = SVC(kernel="precomputed").fit(fidelity(states[:20], states[:20]), labels)
        support_scores = fidelity(states[20:], states[model.support_]) @ model.dual_coef_[0]
        np.testing.assert_allclose(
            support_scores + model.intercept_[0],
            model.decision_function(fidelity(states[20:], states[:20])),
        )

    def test_review_threshold_respects_tied_scores(self):
        scores = np.array([4.0, 3.0, 3.0, 1.0])
        weights = np.array([1.0, 1.0, 1.0, 197.0])
        self.assertEqual(review_threshold(scores, weights), 4.0)
        self.assertGreater(review_threshold(scores, weights * [3, 1, 1, 1]), 4.0)

    def test_counts_use_qiskit_bit_order(self):
        expected = np.array([0.25, 0, 0, 0, 0.75, 0, 0, 0])
        np.testing.assert_allclose(distribution({"000": 1, "100": 3}), expected)


if __name__ == "__main__":
    unittest.main()
