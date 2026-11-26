"""Reproducible temporal comparison of RBF-SVM and a Qiskit fidelity-kernel SVM."""

import argparse
import hashlib
import json
from pathlib import Path
from time import perf_counter

import numpy as np
import pandas as pd
from qiskit.circuit.library import zz_feature_map
from qiskit.quantum_info import Statevector
from sklearn.decomposition import PCA
from sklearn.feature_selection import SelectKBest, f_classif
from sklearn.metrics import (
    accuracy_score,
    average_precision_score,
    precision_score,
    recall_score,
)
from sklearn.preprocessing import MinMaxScaler, StandardScaler
from sklearn.svm import SVC

SEED = 42
TYPES = ["CASH_OUT", "DEBIT", "PAYMENT", "TRANSFER", "CASH_IN"]
REVIEW_BUDGET = 0.01
C_VALUES = (0.1, 1, 10)
N_QUBITS = 3
CARD_COMPONENTS = [f"V{i}" for i in range(1, 29)]


def load_transactions(path):
    columns = set(pd.read_csv(path, nrows=0).columns)
    if {"Time", "Amount", "Class", *CARD_COMPONENTS} <= columns:
        columns = ["Time", "Amount", "Class", *CARD_COMPONENTS]
        data = pd.read_csv(path, usecols=columns)
        if not np.isfinite(data[columns]).to_numpy().all():
            raise ValueError("Expected finite values in the ULB–Worldline release.")
        return data.rename(columns={"Time": "step", "Amount": "amount", "Class": "isFraud"})

    data = pd.read_csv(
        path,
        usecols=["step", "type", "amount", "isFraud"],
        dtype={"step": "int16", "type": "category", "isFraud": "int8"},
    )
    if not data["type"].isin(TYPES).all():
        raise ValueError("Expected the original PaySim transaction types.")
    return data


def compact_split(path):
    """Split by time, with a compact fit set and full ULB evaluation windows."""
    data = load_transactions(path)
    is_card_data = "V1" in data
    if not data["isFraud"].isin([0, 1]).all():
        raise ValueError("Expected binary fraud labels.")
    if not np.isfinite(data["amount"]).all() or (data["amount"] < 0).any():
        raise ValueError("Expected finite nonnegative PaySim amounts.")
    if is_card_data:
        # Split by transaction volume and keep transactions tied by timestamp together.
        times = np.sort(data["step"].to_numpy())
    else:
        times = np.sort(data["step"].unique())
    train_stop, validation_stop = times[[int(len(times) * 0.6), int(len(times) * 0.8)]]
    step = data["step"].to_numpy()
    windows = [
        data[step < train_stop],
        data[(step >= train_stop) & (step < validation_stop)],
        data[step >= validation_stop],
    ]
    splits = []
    summary = []
    caps_by_window = (
        [(384, 128), (None, None), (None, None)] if is_card_data
        else [(384, 128), (12000, None), (16000, None)]
    )
    for name, window, caps in zip(["train", "validation", "test"], windows, caps_by_window):
        parts = []
        for label, cap in enumerate(caps):
            rows = window[window["isFraud"] == label]
            if rows.empty:
                raise ValueError(f"The {name} window needs both fraud and legitimate rows.")
            sample = rows.sample(n=min(cap, len(rows)), random_state=SEED) if cap else rows.copy()
            sample["weight"] = len(rows) / len(sample) if name != "train" else 1.0
            parts.append(sample)
        sample = pd.concat(parts).sort_index()
        splits.append(sample)
        summary.append(
            {
                "split": name,
                "first_time": int(window["step"].min()),
                "last_time": int(window["step"].max()),
                "population": len(window),
                "fraud": int(window["isFraud"].sum()),
                "evaluated": len(sample),
                "evaluated_fraud": int(sample["isFraud"].sum()),
            }
        )
    return splits, summary


def features(rows):
    if "V1" in rows:
        return np.column_stack([np.log1p(rows["amount"]), rows[CARD_COMPONENTS]])
    angle = (rows["step"].to_numpy() % 24) * 2 * np.pi / 24
    types = rows["type"].to_numpy()[:, None] == np.array(TYPES)
    return np.column_stack([np.log1p(rows["amount"]), np.sin(angle), np.cos(angle), types])


def transform(splits):
    train, validation, test = map(features, splits)
    standard = StandardScaler().fit(train)
    standardized = [standard.transform(x) for x in (train, validation, test)]
    selected = standardized
    selected_columns = None
    if "V1" in splits[0]:
        # Filter noisy dimensions using only the labeled training sample.
        selector = SelectKBest(f_classif, k=8).fit(standardized[0], splits[0]["isFraud"])
        selected = [selector.transform(x) for x in standardized]
        selected_columns = np.array(["log_amount", *CARD_COMPONENTS])[selector.get_support()].tolist()
    pca = PCA(n_components=N_QUBITS, svd_solver="full").fit(selected[0])
    projected = [pca.transform(x) for x in selected]
    # Hold the encoding range fixed from training. Both SVMs see the same coordinates.
    angles = MinMaxScaler(feature_range=(0, np.pi / 2), clip=True).fit(projected[0])
    return (
        [angles.transform(x) for x in projected],
        standardized,
        float(pca.explained_variance_ratio_.sum()),
        selected_columns,
    )


def feature_map():
    return zz_feature_map(feature_dimension=N_QUBITS, reps=2, entanglement="linear")


def encode(circuit, angles):
    unique, index = np.unique(angles, axis=0, return_inverse=True)
    states = np.stack(
        [Statevector.from_instruction(circuit.assign_parameters(row)).data for row in unique]
    )
    return states[index]


def fidelity(left, right):
    return np.abs(left @ right.conj().T) ** 2


def fit_svm(x_train, x_validation, y_train, y_validation, weights, kernel):
    best = None
    gammas = ("scale", 0.25, 1, 4) if kernel == "rbf" else ("scale",)
    for c in C_VALUES:
        for gamma in gammas:
            model = SVC(kernel=kernel, C=c, gamma=gamma, class_weight="balanced")
            model.fit(x_train, y_train)
            scores = model.decision_function(x_validation)
            ap = average_precision_score(y_validation, scores, sample_weight=weights)
            if best is None or ap > best[0]:
                best = (ap, model, scores)
    return best


def review_threshold(scores, weights, budget=REVIEW_BUDGET):
    """Include score ties only when the entire group fits the review budget."""
    order = np.argsort(-scores, kind="stable")
    ranked = scores[order]
    group_ends = np.r_[np.flatnonzero(ranked[:-1] != ranked[1:]), len(ranked) - 1]
    eligible = group_ends[np.cumsum(weights[order])[group_ends] <= budget * weights.sum()]
    return float(ranked[eligible[-1]]) if eligible.size else float(np.nextafter(ranked[0], np.inf))


def evaluate(scores, labels, weights, amounts, threshold):
    predictions = scores >= threshold
    fraud = labels == 1
    flagged_fraud = fraud & predictions
    false_flags = (~fraud) & predictions
    return {
        "accuracy": accuracy_score(labels, predictions, sample_weight=weights),
        "precision": precision_score(labels, predictions, sample_weight=weights, zero_division=0),
        "recall": recall_score(labels, predictions, sample_weight=weights),
        "average_precision": average_precision_score(labels, scores, sample_weight=weights),
        "review_rate": np.average(predictions, weights=weights),
        "fraud_flags": float(weights[flagged_fraud].sum()),
        "legitimate_flags_per_10k": 10000 * weights[false_flags].sum() / weights.sum(),
        "fraud_amount_flagged_share": np.dot(weights[flagged_fraud], amounts[flagged_fraud])
        / np.dot(weights[fraud], amounts[fraud]),
    }


def run(path):
    path = Path(path)
    splits, populations = compact_split(path)
    angles, standardized, variance, selected_columns = transform(splits)
    y_train, y_validation, y_test = [rows["isFraud"].to_numpy() for rows in splits]
    val_weights, test_weights = [rows["weight"].to_numpy() for rows in splits[1:]]
    amounts = splits[2]["amount"].to_numpy()
    rows = []
    models = [("RBF-SVM", "rbf", angles), ("QSVM (ideal statevector)", "precomputed", angles)]
    if selected_columns is not None:
        models.append(("RBF-SVM (all features)", "rbf", standardized))

    for label, kernel, (train, validation, test) in models:
        start = perf_counter()
        if kernel == "precomputed":
            circuit = feature_map()
            train_states = encode(circuit, train)
            train_inputs = fidelity(train_states, train_states)
            validation_inputs = fidelity(encode(circuit, validation), train_states)
        else:
            train_inputs, validation_inputs = train, validation
        val_ap, model, val_scores = fit_svm(
            train_inputs, validation_inputs, y_train, y_validation, val_weights, kernel
        )
        threshold = review_threshold(val_scores, val_weights)
        fit_seconds = perf_counter() - start

        start = perf_counter()
        if kernel == "precomputed":
            support_kernel = fidelity(encode(circuit, test), train_states[model.support_])
            # Binary SVC scores only depend on support columns.
            test_scores = support_kernel @ model.dual_coef_[0] + model.intercept_[0]
        else:
            test_scores = model.decision_function(test)
        score_seconds = perf_counter() - start
        capacity_threshold = review_threshold(test_scores, test_weights)
        capacity = evaluate(test_scores, y_test, test_weights, amounts, capacity_threshold)
        budget_curve = []
        for budget in (0.001, 0.0025, 0.005, REVIEW_BUDGET, 0.02):
            threshold_at_budget = review_threshold(test_scores, test_weights, budget)
            metrics = evaluate(test_scores, y_test, test_weights, amounts, threshold_at_budget)
            budget_curve.append({"budget": budget, **metrics})
        rows.append(
            {
                "model": label,
                **evaluate(test_scores, y_test, test_weights, amounts, threshold),
                "capacity_review_rate": capacity["review_rate"],
                "capacity_precision": capacity["precision"],
                "capacity_recall": capacity["recall"],
                "capacity_fraud_flags": capacity["fraud_flags"],
                "capacity_legitimate_flags_per_10k": capacity["legitimate_flags_per_10k"],
                "capacity_fraud_amount_flagged_share": capacity["fraud_amount_flagged_share"],
                "fit_and_validation_seconds": fit_seconds,
                "test_scoring_seconds": score_seconds,
                "C": model.C,
                "gamma": model.gamma if kernel == "rbf" else None,
                "threshold": threshold,
                "validation_ap": val_ap,
                "budget_curve": budget_curve,
            }
        )

    with path.open("rb") as source:
        checksum = hashlib.file_digest(source, "sha256").hexdigest()
    return {
        "dataset": path.name,
        "sha256": checksum,
        "seed": SEED,
        "qubits": N_QUBITS,
        "splits": populations,
        "pca_variance_retained": variance,
        "selected_columns_before_pca": selected_columns,
        "time_unit": "elapsed seconds" if selected_columns else "simulated hours",
        "validation_review_budget": REVIEW_BUDGET,
        "test_no_skill_ap": float(np.average(y_test, weights=test_weights)),
        "results": rows,
    }


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("dataset", type=Path, help="Original ULB–Worldline or PaySim CSV or single-file ZIP")
    parser.add_argument("--output", type=Path, default=Path("benchmark_results.json"))
    args = parser.parse_args()
    result = run(args.dataset)
    args.output.write_text(json.dumps(result, indent=2, allow_nan=False) + "\n")
    print(pd.DataFrame(result["splits"]).to_string(index=False))
    print(pd.DataFrame(result["results"]).drop(columns="budget_curve").to_string(index=False))


if __name__ == "__main__":
    main()
