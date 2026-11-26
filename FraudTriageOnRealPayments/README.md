# QuantumFin | Fraud triage on real payments

**Qiskit Fall Fest 2026 · Financial Inclusion & Resilient Markets · Option A**

Payment operators need to surface fraud while limiting reviews of legitimate payments. QuantumFin tests a three-qubit quantum kernel and two classical RBF baselines on actual fraud labels from anonymized ULB–Worldline card transactions. The prototype prioritizes an analyst queue and does not make payment-blocking decisions.

## Results

The held-out window contained **56,962 payments and 75 frauds**. At 1% review capacity, both matched models flagged **65 of 75** frauds, with 504 legitimate payments also flagged by each model. At 0.1% capacity, the matched RBF model flagged **46 of 75** frauds and the QSVM flagged **28 of 75**. The RBF ranked fraud more effectively when analysts could investigate fewer cases.

| Held-out metric | RBF with matched inputs | Three-qubit QSVM | RBF with all inputs |
| --- | ---: | ---: | ---: |
| Average precision | 72.32% | 41.62% | 59.60% |
| Accuracy at validation threshold | 99.20% | 99.20% | 99.44% |
| Fraud precision at validation threshold | 12.52% | 12.67% | 14.12% |
| Fraud recall at validation threshold | 85.33% | 86.67% | 64.00% |
| Observed review rate at validation threshold | 0.90% | 0.90% | 0.60% |
| Fraud cases flagged at 1% capacity | 65 of 75 | 65 of 75 | 54 of 75 |
| Fraud value flagged at 1% capacity | 69.49% | 69.49% | 61.74% |
| Fraud cases flagged at 0.1% capacity | 46 of 75 | 28 of 75 | 42 of 75 |
| Fit and validation search (seconds) | 2.19 | 14.53 | 8.15 |
| Test scoring (seconds) | 0.41 | 14.05 | 0.42 |

An always-legitimate rule has 99.87% accuracy and catches zero fraud. The no-skill average precision is 0.132%. Fraud value flagged describes transaction value sent for review. The quantum classification results use ideal statevectors. Runtime is measured on the local machine and includes quantum encoding.

## Run the demo

Use Python 3.12 and run from the project directory. Download the original ULB–Worldline archive from Kaggle, or save the publisher's `creditcard.csv` and pass that path to the scripts. The archive is about 66 MiB. The repository license covers the project software and documentation. The original dataset has its own terms and is downloaded separately. [Dataset and license](https://www.kaggle.com/mlg-ulb/creditcardfraud/)

```sh
uv venv --python 3.12
source .venv/bin/activate
uv pip install --build-constraint build-constraints.txt -r requirements.txt
curl --fail --location https://www.kaggle.com/api/v1/datasets/download/mlg-ulb/creditcardfraud --output creditcardfraud.zip
python -m unittest -v
python benchmark.py creditcardfraud.zip
python hardware_audit.py creditcardfraud.zip
jupyter nbconvert --execute --to notebook --inplace fraud_detection.ipynb
```

The executed [notebook](fraud_detection.ipynb) contains the review-capacity curve and the noise audit plot. [Benchmark results](benchmark_results.json) include the split counts, selected features, and dataset archive SHA-256. [Audit results](noise_results.json) include all measured kernel entries.

## Architecture

```mermaid
flowchart LR
    A["Anonymized ULB–Worldline card payments"] --> B["Chronological train / validation / test"]
    B --> C["Train-fitted feature selection and three-component PCA"]
    B --> D["All anonymized features and log amount"]
    C --> E["Matched classical RBF"]
    C --> F["Three-qubit ZZ feature map and fidelity"]
    D --> G["All-feature classical RBF"]
    E --> H["SVM scores and analyst review queue"]
    F --> H
    G --> H
    F --> I["Circuit noise and readout correction audit"]
```

## Evaluation protocol

- The original dataset contains 284,807 anonymized card transactions, with 492 labeled frauds. We split it at elapsed seconds 120,396 and 145,248, preserving common timestamps and chronology. Every validation and test transaction is evaluated at the observed prevalence.
- All models share 512 sampled training transactions, including 128 frauds, with fixed seed 42. For the matched comparison, train-only standardization, supervised selection of eight inputs, PCA, and angle scaling produce three shared coordinates. The all-feature baseline uses the 28 anonymized components plus log amount. Time is reserved for splitting.
- Validation average precision selects each SVM's penalty and the RBF widths. The frozen threshold targets up to 1% review volume in validation. The capacity analysis instead ranks each test batch and selects the highest scores within a common analyst budget before looking at fraud labels.
- Published input components were already anonymized by the dataset creators. The release does not disclose the original signals, when they were available, or how the publisher's transformation was fit.

## Circuit audit

The overlap circuit applies one feature map followed by the inverse of the other. The probability of measuring all zeros gives the kernel value. On a Fake Manila calibration snapshot, 32 train–test kernel entries and eight readout calibration circuits used 2,048 shots each. The transpiled overlap circuit had **depth 39** and **14 two-qubit gates**. Readout correction reduced mean absolute kernel error from **0.1497 to 0.0732**. These are circuit measurements from a calibration-snapshot simulation.

An optional IBM Runtime command uses an account configured locally. The script prints the job ID and saves results after completion. It can also read the `IBM_QUANTUM_API_KEY` and optional `IBM_QUANTUM_INSTANCE` environment variables. [IBM account setup](https://quantum.cloud.ibm.com/docs/en/ibm-quantum-compute/initialize-account)

```sh
python hardware_audit.py creditcardfraud.zip --backend YOUR_BACKEND_NAME --shots 2048
```

## Financial inclusion and limits

Unnecessary reviews can delay legitimate payments. The budget curve makes that trade-off measurable and shows why an operator with a small team should care about ranking the earliest alerts. These data come from two days of European card payments in 2013. They do not establish performance on present-day mobile money or across customer groups. A prospective shadow pilot with a mobile-money operator would measure fraud confirmed, legitimate flags, and payment delays before changing any decisions that affect customers.

## Credits

The real payment dataset was released by the Machine Learning Group at Université Libre de Bruxelles with Worldline. This project uses Qiskit, Qiskit Aer, Qiskit IBM Runtime, scikit-learn, NumPy, pandas, and Matplotlib. [Original release](https://www.kaggle.com/mlg-ulb/creditcardfraud/)
