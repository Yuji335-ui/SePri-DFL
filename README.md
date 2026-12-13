# SePri-DFL

SePri-DFL is a federated broad learning research prototype for heterogeneous clients. The experiments use privacy-preserving incremental learning (PPIL) to add selected public samples, exchange soft predictions on shared data, and adapt each client through two stages of collaborative learning. Selected robustness experiments filter submissions by public-set accuracy and aggregate surviving submissions using confidence weights. The historical accuracy and privacy scripts use maximum-score confidence. The newer inverse-entropy experiments compute weights from temperature-scaled probabilities and aggregate raw BLS scores.

## Repository layout

This release uses a flat layout so historical imports and script names remain usable. Run the commands from the repository root.

| Files | Purpose |
| --- | --- |
| `ori.py`, `bls.py`, `habls.py`, `nodege.py` | BLS variants, feature nodes and incremental updates |
| `Server.py` | Score aggregation, confidence and robust aggregation helpers |
| `tool.py`, `smallNORBpkl_loader.py` | Preprocessing, metrics, Dirichlet partitioning and local dataset loading |
| `mnist_experiment_config.py`, `legacy_threshold_evasion.py` | Import-only snapshots of historical configuration, splitting and threshold-evasion code |
| Other Python files | Experiment and baseline entry points described below |

## Environment

The release checks used Python 3.10 and the package versions in `requirements.txt`. The installed PyTorch build reported `2.8.0+cu129`; the requirement specifies its public version so an appropriate platform build can be installed. The BLS code uses legacy NumPy matrix APIs, so the checked NumPy version is pinned.

```bash
python3.10 -m venv .venv
source .venv/bin/activate
python -m pip install -r requirements.txt
```

## Data

- **MNIST and Fashion-MNIST** use the corresponding Keras dataset loaders. The datasets must be cached locally or accessible to Keras on first use.
- **smallNORB** uses four locally prepared pickle files. Place them in `data/smallnorb/`, or set `SEPRI_NORB_DIR` to their directory. The expected files, in loader order, are `smallnorb_x_train_24300x2048.pkl`, `smallnorb_y_train.pkl`, `smallnorb_x_test_24300x2048.pkl`, and `smallnorb_y_test.pkl`. Feature arrays have shape `(24300, 2048)` and label arrays have shape `(24300,)`. Load pickle files only from a trusted source. Raw-to-pickle conversion and the prepared arrays are not included.
- The historical smallNORB scripts and baseline matrix preserve their original public and private slices, which overlap. Interpret these results under that historical split protocol.

## SePri-DFL experiments

| Experiment | Command or entry points |
| --- | --- |
| MNIST accuracy and per-client class-distribution inference metrics | `python "sepri_mnist_iid.py"`, `python "sepri_mnist_noniid.py"` |
| Fashion-MNIST IID accuracy and class-distribution inference metrics | `python sepri_fashion_mnist_iid.py` |
| smallNORB accuracy and class-distribution inference metrics | `python "sepri_smallnorb_iid.py"`, `python "sepri_smallnorb_noniid.py"` |
| MNIST public-data distribution and pool-size experiments | `python public_data_distribution.py`, `python public_pool_size.py` |
| Clean MNIST IID/Non-IID aggregation ablation | `python confidence_ablation.py` |
| Legacy threshold-evasion aggregation ablation | `python confidence_ablation_threshold_evasion.py` |
| Fixed-target robustness, Our and single-round aggregation comparators | `python sepri_fixed_target_iid.py`, `python baseline_robust_aggregation_iid.py` and their corresponding `*_noniid.py` entry points |
| IID Byzantine client-count sensitivity | `python sepri_fixed_target_ratio_iid.py`, `python sepri_threshold_evasion_ratio_iid.py`. Both accept `--attack-clients 2 4 6`. |
| IID/Non-IID accuracy-threshold sensitivity | `python gamma_sensitivity.py`. The current sweep uses γ = 0.1, 0.5 and 0.9 and Gaussian output-weight perturbations. Log and CSV outputs go into a new directory under `gamma_results/`. |

The privacy experiments compare inferred and actual private class distributions using metrics including KL divergence. They provide empirical evidence about class-distribution leakage under these setups.

## Baselines

- `baseline_fedmd_bl.py` and `baseline_cronus_bl.py` are BLS adaptations. Each defaults to MNIST, Fashion-MNIST and smallNORB with IID and Non-IID splits and two rounds. For a single case, run `python baseline_fedmd_bl.py --dataset mnist --split iid` or `python baseline_cronus_bl.py --dataset mnist --split iid`. The scripts report the unweighted mean of client test accuracies.
- Historical FBL-CL entries are `baseline_fbl_cl_mnist_iid.py` and `baseline_fbl_cl_mnist_noniid.py`. The `baseline_local_*.py` and `baseline_cluster_*.py` entries retain the historical local-only and clustering baselines. The `baseline_fedha_fashion_mnist_iid.py`, `baseline_fedha_fashion_mnist_noniid.py`, `baseline_fedha_smallnorb_iid.py` and `baseline_fedha_smallnorb_noniid.py` entries retain the historical FedHA experiments. Run these individually, for example `python "baseline_local_smallnorb_iid.py"`.
- The `baseline_robust_aggregation_*.py` scripts evaluate Mean, Krum, Trimmed Mean with two values trimmed per side, Median and a prediction-space FLTrust adaptation. These scripts evaluate a single-round public pseudo-label model; the Our scripts report a mean across local models after two stages.

## Release scope

The release excludes dataset archives, logs, model outputs, draft files and transient debug scripts. The configuration and legacy threshold-evasion modules are import-only. A standalone Fashion-MNIST Non-IID Our accuracy entry was not identified in the source snapshot. The release checks cover syntax, imports, references and the path refactor. Full experiment runs and figure-by-figure reproduction were not performed. No license was supplied with the source snapshot; confirm the intended license and release permissions before publication.

## Complete file tree

```text
SePri-DFL-release/
├── .gitignore
├── README.md
├── Server.py
├── baseline_cluster_fashion_mnist_iid.py
├── baseline_cluster_fashion_mnist_noniid.py
├── baseline_cluster_smallnorb_iid.py
├── baseline_cluster_smallnorb_noniid.py
├── baseline_cronus_bl.py
├── baseline_fbl_cl_mnist_iid.py
├── baseline_fbl_cl_mnist_noniid.py
├── baseline_fedha_fashion_mnist_iid.py
├── baseline_fedha_fashion_mnist_noniid.py
├── baseline_fedha_smallnorb_iid.py
├── baseline_fedha_smallnorb_noniid.py
├── baseline_fedmd_bl.py
├── baseline_local_fashion_mnist_iid.py
├── baseline_local_mnist_noniid.py
├── baseline_local_smallnorb_iid.py
├── baseline_local_smallnorb_noniid.py
├── baseline_robust_aggregation_iid.py
├── baseline_robust_aggregation_noniid.py
├── bls.py
├── confidence_ablation.py
├── confidence_ablation_threshold_evasion.py
├── gamma_sensitivity.py
├── habls.py
├── legacy_threshold_evasion.py
├── mnist_experiment_config.py
├── nodege.py
├── ori.py
├── public_data_distribution.py
├── public_pool_size.py
├── requirements.txt
├── sepri_fashion_mnist_iid.py
├── sepri_fixed_target_iid.py
├── sepri_fixed_target_noniid.py
├── sepri_fixed_target_ratio_iid.py
├── sepri_mnist_iid.py
├── sepri_mnist_noniid.py
├── sepri_smallnorb_iid.py
├── sepri_smallnorb_noniid.py
├── sepri_threshold_evasion_ratio_iid.py
├── smallNORBpkl_loader.py
└── tool.py
```
