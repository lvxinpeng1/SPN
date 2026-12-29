# SPN · Strategic Prior-data Fitted Networks

**[When Tabular Foundation Models Meet Strategic Tabular Data: A Prior Alignment Approach](https://proceedings.mlr.press/v306/lv26g.html)**  
ICML 2026 · [arXiv](https://arxiv.org/abs/2605.19662) · [Quick start](#quick-start) · [Experiments](#experiments) · [Datasets](#datasets) · [Citation](#citation)

SPN adapts a frozen TabPFN to strategic changes in tabular inputs. A base model scores feasible changes to each example. SPN pairs the original row with the best response, keeps the label on both rows, and uses the resulting context to predict on new inputs.

This repository reproduces selected experiments from the paper. It includes SPN, TabPFN v2.5, Drift-Resilient TabPFN and CatBoost. The commands print metrics. Data, model weights and precomputed results are stored separately.

## Quick start

Run the Adult experiment for Figure 2 with one dataset and one checkpoint. The example uses Linux, Python 3.12 and a CUDA GPU. The tested [PyTorch build](https://pytorch.org/get-started/previous-versions/) uses CUDA 12.8.

```bash
git clone https://github.com/lvxinpeng1/SPN.git
cd SPN
python3.12 -m venv .venv
source .venv/bin/activate
python -m pip install torch==2.7.1 --index-url https://download.pytorch.org/whl/cu128
python -m pip install -r requirements.txt
python main.py --help
```

Set these two paths in each new shell. `SPN_HOME` holds the checkpoints and benchmark files. `SPN_DATA` holds the strategic datasets listed [below](#datasets).

```bash
export SPN_HOME="$HOME/.local/share/spn"
export SPN_DATA="$SPN_HOME/datasets"
mkdir -p "$SPN_DATA/Adult" "$SPN_HOME/weights"
```

Download the [Adult archive](https://archive.ics.uci.edu/dataset/2/adult) and the [TabPFN v2.5 classifier](https://huggingface.co/Prior-Labs/tabpfn_2_5). If Hugging Face requests access, complete the steps on the model page and run `hf auth login` first.

```bash
curl -fL https://archive.ics.uci.edu/static/public/2/adult.zip -o "$SPN_DATA/Adult/adult.zip"
hf download Prior-Labs/tabpfn_2_5 tabpfn-v2.5-classifier-v2.5_default.ckpt \
  --local-dir "$SPN_HOME/weights"
python main.py figure2 adult
```

The runner reads local files in offline mode. For this example it prints one row per model at each of five strategic fractions, with accuracy and two false-positive metrics.

## Experiments

Use `python main.py TASK [DATASET ...]`. Omit the dataset names to run every dataset supported by the task. Tables 1 and 4 also require [DR-TabPFN](#dr-tabpfn).

| Task | What it measures | Models | Example |
|---|---|---|---|
| Table 1 | ROC-AUC on unmodified queries | SPN, TabPFN, DR-TabPFN | `python main.py table1 blood` |
| Table 3 | Sensitivity to inaccurate, incomplete and approximate responses | SPN | `python main.py table3 spam` |
| Table 4 | Accuracy on clean and 80% strategic queries | SPN, TabPFN, DR-TabPFN, CatBoost | `python main.py table4 german` |
| Figure 2 | Accuracy and false positives as the strategic fraction changes | SPN, TabPFN | `python main.py figure2 adult` |
| Figure 5 | Accuracy across five strategic fractions | SPN, TabPFN, CatBoost | `python main.py figure5 adult` |
| Figure 6 | Accuracy with 10 to 80 context pairs | SPN | `python main.py figure6 census` |
| Figure 7 | Transfer across response models | SPN, TabPFN | `python main.py figure7 credit` |

**Reading the output.** `AUC`, `ACC`, `FPE` and `FPR` are percentages. `FPE` divides false positives by all queries, while `FPR` divides them by the number of negative queries. The strategic fraction is the share of queries eligible to respond. An agent may keep the original input. Each context pair contributes two rows.

**Evaluation scope.** The strategic experiments use fixed development splits. The base TabPFN generates the responses shared by the compared models. German and Credit use random minority-class oversampling with replacement in the training context only. PaySim uses 1,000 queries per class. Task-specific context sizes, class proportions and cost coefficients are in [settings.py](settings.py).

## Code layout

| Directory | Contents |
|---|---|
| [data/](data/) | [Dataset loading and sampling](data/datasets.py) and [feature transformations](data/features.py) |
| [models/](models/) | [TabPFN, SPN and CatBoost predictors](models/predictors.py) and the [DR-TabPFN worker](models/drift.py) |
| [strategy/](strategy/) | [Feasible actions](strategy/actions.py), [response simulation](strategy/simulation.py) and [context selection](strategy/contexts.py) |
| [experiments/](experiments/) | [Standard benchmarks](experiments/benchmark.py) and [strategic evaluations](experiments/strategic.py) |

[main.py](main.py) selects the task and datasets, runs the configured seeds and prints the metrics.

## Datasets

Only the files for the selected datasets are required. Keep ZIP archives intact where a `.zip` path is shown. Links point to the dataset providers.

<details>
<summary><strong>Strategic datasets</strong> · Tables 3 and 4, Figures 2, 5, 6 and 7</summary>

Figures 2 and 5 accept `adult`, `census`, `diabetes` and `paysim`. The other strategic tasks accept all seven datasets. `synthetic` is an alias for `paysim`.

| Name | Source | File |
|---|---|---|
| `adult` | [Adult](https://archive.ics.uci.edu/dataset/2/adult) | `$SPN_DATA/Adult/adult.zip` |
| `census` | [Census-Income (KDD)](https://archive.ics.uci.edu/dataset/117/census+income+kdd) | `$SPN_HOME/inputs/census.zip` |
| `credit` | [Default of Credit Card Clients](https://archive.ics.uci.edu/dataset/350/default+of+credit+card+clients) | `$SPN_DATA/Credit/default of credit card clients.xls` |
| `german` | [Statlog German Credit](https://archive.ics.uci.edu/dataset/144/statlog+german+credit+data) | `$SPN_DATA/German/german.data` |
| `spam` | [Spambase](https://archive.ics.uci.edu/dataset/94/spambase) | `$SPN_DATA/Spam/spambase.data` |
| `diabetes` | [CDC Diabetes Health Indicators](https://www.kaggle.com/datasets/alexteboul/diabetes-health-indicators-dataset) | `$SPN_DATA/Diabetes/diabetes_binary_health_indicators_BRFSS2015.csv` |
| `paysim` | [PaySim](https://www.kaggle.com/datasets/ealaxi/paysim1) | `$SPN_DATA/Synthetic/PS_20174392719_1491204439457_log.csv` |

</details>

<details>
<summary><strong>Standard datasets</strong> · Table 1</summary>

Save each UCI archive in `$SPN_HOME/standard/raw/` under the filename shown.

| Name | Source | Archive |
|---|---|---|
| `bank` | [Bank Marketing](https://archive.ics.uci.edu/dataset/222/bank+marketing) | `bank.zip` |
| `blood` | [Blood Transfusion](https://archive.ics.uci.edu/dataset/176/blood+transfusion+service+center) | `blood.zip` |
| `phishing` | [Phishing Websites, UCI 327](https://archive.ics.uci.edu/dataset/327/phishing+websites) | `phishing.zip` |
| `heart` | [Heart Disease, Cleveland](https://archive.ics.uci.edu/dataset/45/heart+disease) | `heart.zip` |
| `car` | [Car Evaluation](https://archive.ics.uci.edu/dataset/19/car+evaluation) | `car.zip` |
| `coil` | [COIL 2000](https://archive.ics.uci.edu/dataset/125/insurance+company+benchmark+coil+2000) | `coil.zip` |
| `tic` | [Tic-Tac-Toe Endgame](https://archive.ics.uci.edu/dataset/101/tic+tac+toe+endgame) | `tic.zip` |

For `pima`, save the [OpenML data](https://openml.org/data/v1/download/22125232/diabetes.arff) as `pima.arff` and the [task splits](https://openml.org/api_splits/get/363629/Task_363629_splits.arff) as `split.arff` under `$SPN_HOME/joint_v2/pima_check/raw/`.

Two dataset choices differ from the paper's labels. The phishing benchmark uses UCI 327. The Pima benchmark uses [OpenML 46921](https://www.openml.org/api/v1/json/data/46921), a separate prediction task from US hospital readmission.

**Additional checkpoints.** The `blood` and `heart` benchmarks load the following [TabPFN v2.5 weights](https://huggingface.co/Prior-Labs/tabpfn_2_5/tree/main), respectively.

```bash
hf download Prior-Labs/tabpfn_2_5 \
  tabpfn-v2.5-classifier-v2.5_variant.ckpt \
  tabpfn-v2.5-classifier-v2.5_default-2.ckpt \
  --local-dir "$SPN_HOME/joint_v2/models"
```

</details>

## DR-TabPFN

Tables 1 and 4 use [Drift-Resilient TabPFN](https://github.com/automl/Drift-Resilient_TabPFN/tree/a6e75afb82d13e7abb46deade3669c4106b3d636). Its package also uses the name `tabpfn`, so the runner launches it in a separate Python process. The commands below put its source and version-specific dependencies in `$SPN_HOME/drift` and reuse the main environment for PyTorch and NumPy.

```bash
DR="$SPN_HOME/drift"
mkdir -p "$DR"
git clone https://github.com/automl/Drift-Resilient_TabPFN.git "$DR/repo"
git -C "$DR/repo" checkout a6e75afb82d13e7abb46deade3669c4106b3d636
cp "$DR/repo/tabpfn/model_cache/tabpfn_dist_model_1.cpkt" "$DR/stable.cpkt"
python -m pip install --target "$DR/deps" --no-deps \
  scikit-learn==1.5.2 kditransform==0.2.0 numba==0.60.0 llvmlite==0.43.0
```

The worker uses the current Python interpreter by default. Set `DR_PYTHON` to an absolute interpreter path to use a separate environment.

## Citation

```bibtex
@inproceedings{lv2026spn,
  title     = {When Tabular Foundation Models Meet Strategic Tabular Data: A Prior Alignment Approach},
  author    = {Lv, Xinpeng and Mao, Yunxin and Xu, Renzhe and Zheng, Chunyuan and
               Chen, Yikai and Li, Haoxuan and Yang, Jinxuan and Chen, Yuanlong and
               Kuang, Kun and Geng, Mingyang and Liu, Shixuan and Huang, Wanrong and
               Yang, Shaowu and Yang, Wenjing and Lin, Zhouchen and Wang, Haotian},
  booktitle = {Proceedings of the 43rd International Conference on Machine Learning},
  series    = {Proceedings of Machine Learning Research},
  volume    = {306},
  pages     = {83603--83630},
  year      = {2026},
  publisher = {PMLR},
  url       = {https://proceedings.mlr.press/v306/lv26g.html}
}
```
