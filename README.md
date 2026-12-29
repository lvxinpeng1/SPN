# SPN · Strategic Prior-data Fitted Networks

**[When Tabular Foundation Models Meet Strategic Tabular Data: A Prior Alignment Approach](https://proceedings.mlr.press/v306/lv26g.html)**  
ICML 2026 · [arXiv](https://arxiv.org/abs/2605.19662)

SPN adapts a frozen TabPFN to strategic changes in tabular inputs. Each context row is paired with its best response under a decision rule. Both rows keep the original label. The model conditions on these pairs at inference time without updating its weights.

## Installation

Use Python 3.12 and a CUDA-enabled PyTorch installation. From the repository root, install the dependencies and obtain a [TabPFN v2.5 classifier checkpoint](https://huggingface.co/Prior-Labs/tabpfn_2_5).

```bash
python -m pip install -r requirements.txt
```

## Usage

Given an input matrix `X`, labels `y` and the corresponding post-response rows `X_response`, build the paired context and predict on `X_query`.

```python
from spn import fit_spn

model = fit_spn(X, y, X_response, checkpoint=checkpoint_path)
probabilities = model.predict_proba(X_query)
```

To compute `X_response` from feasible actions, place the unchanged rows in `options[0]`. The array `options` has shape `(actions, rows, features)`. Each entry in `scores` gives the decision rule's score for one action and row.

```python
from spn import best_response, mahalanobis_cost

costs = mahalanobis_cost(X, options)
X_response = best_response(options, scores, costs, price)
```

For each row, SPN chooses the action that maximizes `score - price * cost`. The cost coefficient `price` can be a positive scalar or one positive value per row. The Mahalanobis helper expects numeric features. You can also supply your own cost matrix with the same shape as `scores`.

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
