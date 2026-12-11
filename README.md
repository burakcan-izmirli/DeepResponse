# DeepResponse: Large Scale Prediction of Cancer Cell Line Drug Response with Deep Learning Based Pharmacogenomic Modelling

[![Codacy Badge](https://app.codacy.com/project/badge/Grade/2c363a3a149c48fa9b6f75af1307e1b2)](https://www.codacy.com/gh/burakcan-izmirli/DeepResponse/dashboard?utm_source=github.com&amp;utm_medium=referral&amp;utm_content=burakcan-izmirli/DeepResponse&amp;utm_campaign=Badge_Grade)   ![Platform](https://img.shields.io/static/v1?label=platform&message=linux&color=informational)
![License](https://img.shields.io/static/v1?label=license&message=CC-BY-NC-ND-4.0&color=green)

## Abstract

Responses to anticancer drugs vary widely across cancer cell lines, making it difficult to identify promising compounds without extensive experimental testing. Computational models can help prioritize candidates for drug repurposing, but predicting responses to drugs not seen during training remains challenging.

Here, we present DeepResponse, a multimodal deep-learning model that combines molecular sequence and graph representations of drugs with pharmacogenomic profiles of cancer cell lines. Across three held-out drug partitions and two model initializations, DeepResponse achieved the lowest mean prediction error and highest mean within-cell drug-ranking correlation among four evaluated deep-learning methods.

We applied DeepResponse to screen 11,470 DrugBank compounds for hepatocellular carcinoma and selected two candidates for experimental testing. Eprinomectin inhibited growth in all six tested hepatocellular carcinoma cell lines (IC<sub>50</sub>, 3.6–11.6 µM), whereas loperamide oxide showed no detectable activity. These findings demonstrate the potential of DeepResponse to prioritize compounds for experimental drug-repurposing studies.

## Architecture

DeepResponse implements a hybrid architecture consisting of:

- **Dual-view Drug Encoder** — a frozen SELFormer (RoBERTa) encoder for SELFIES and a five-layer GINE network for the molecular graph, concatenated into one drug embedding
- **Multi-scale CNN Cell Encoder** — processes 4-channel multi-omics profiles (gene expression, CRISPR, CNV, methylation) across 978 landmark genes with channel attention and attention pooling
- **FiLM-Bilinear Interaction** — couples drug and cell embeddings via bidirectional feature-wise linear modulation and a low-rank bilinear interaction
- **Additive Response Decomposition** — predicts the response as global mean + drug effect + cell-line effect + drug-cell interaction

<img width="3959" height="1856" alt="deep_response_architecture" src="https://github.com/user-attachments/assets/e1fbd87b-8718-45c7-a2aa-8c25cd9c07ac" />


## Results

All methods were retrained on DepMap (58,668 drug-cell pairs, 212 drugs, 333 cell lines; five-fold cross-validation). In the matched unseen-drug benchmark (three drug partitions, two initializations each), DeepResponse had the lowest mean RMSE and the highest mean per-cell Spearman correlation; the differences to the strongest comparators were not significant after Holm correction.

| Method | RMSE ↓ | Per-cell SCC ↑ |
|---|---|---|
| **DeepResponse** | **1.133** | **0.208** |
| DRPreter | 1.147 | 0.183 |
| Hi-GeoMVP | 1.150 | 0.158 |
| GraphDRP | 1.194 | 0.128 |

## Installation

1. `Anaconda` or `Miniconda` is recommended. DeepResponse is tested on Linux.

2. Create the conda environment (package versions are pinned in `requirements.txt`):

```bash
conda env create -f linux_env.yml
```

3. Activate the environment:

```bash
conda activate deep-response
```

4. Download the datasets from [Google Drive](https://drive.google.com/drive/folders/1xfcCyPMVGzhtBxrfv3VtTyCqsOG9oRQk?usp=sharing) and place them in the repository with the same folder structure, i.e. under `dataset_creator/<source>/processed/`. Alternatively, place the raw files under `dataset_creator/<source>/raw/` and regenerate the processed datasets:

```bash
python -m dataset_creator.depmap.depmap_dataset_creator
python -m dataset_creator.ccle.ccle_dataset_creator
python -m dataset_creator.gdsc.gdsc_dataset_creator
```

5. Download the [SELFormer](https://github.com/HUBioDataLab/SELFormer) pretrained weights and place them under `pretrained/selformer/`.

## Usage

```bash
python deep_response.py [OPTIONS]
```

### Key Arguments

| Argument | Default | Description |
|---|---|---|
| `--data_source` | `depmap` | Training data source (`depmap`, `gdsc`, `ccle`) |
| `--split_type` | `random` | Splitting strategy (see below) |
| `--evaluation_source` | `None` | Evaluation source (required for `cross_domain`) |
| `--trainable_encoder_layers` | `12` | SELFormer layers to fine-tune (`-1`=all, `0`=frozen) |
| `--drug_representation_mode` | `selformer` | Drug encoder (`selformer`, `graph_only`, `dual_view_graph`) |
| `--response_decomposition` | `none` | Response head (`dual_view_additive` in the paper) |
| `--fusion_type` | `film_bilinear` | Fusion head type |
| `--epochs` | `100` | Max training epochs |
| `--batch_size` | `64` | Training batch size |
| `--learning_rate` | `5e-5` | Optimizer learning rate |
| `--patience` | `20` | Early stopping patience |
| `--n_splits` | `5` | Number of CV folds |
| `--use_comet` | `True` | Enable Comet ML tracking |

Full list: `python deep_response.py --help`

### Split Strategies

| Strategy | Description |
|---|---|
| `random` | Random train/val/test split |
| `cell_stratified` | Cell lines are disjoint across splits |
| `drug_stratified` | Drug identities are disjoint across splits |
| `drug_cell_stratified` | Both drugs and cells are stratified |
| `cross_domain` | Train on `--data_source`, evaluate on `--evaluation_source` |

### Examples

```bash
# Paper configuration, unseen drugs (partitions 42, 43, 44 via --random_state)
python deep_response.py --data_source depmap --split_type drug_stratified --random_state 42 \
  --split_order canonical --use_comet false --learning_rate 1e-4 --patience 18 --dropout 0.2 \
  --trainable_encoder_layers 0 --latent_dim 192 --rank_dim 96 \
  --drug_representation_mode dual_view_graph --view_fusion concat \
  --view_balance_loss_weight 0.02 --graph_view_min_weight 0.4 \
  --response_decomposition dual_view_additive --drug_aux_loss_weight 1.0 \
  --drug_correlation_loss_weight 0.35 --cell_aux_loss_weight 0.05 \
  --ranking_weight 0.05 --ranking_group_mode cell --variance_loss_weight 0.2 --variance_loss_min_ratio 1.0

# DepMap with drug-cell stratified 5-fold CV
python deep_response.py --data_source depmap --split_type drug_cell_stratified --n_splits 5

# Cross-domain: train on GDSC, evaluate on CCLE
python deep_response.py --data_source gdsc --evaluation_source ccle --split_type cross_domain

# Frozen encoder
python deep_response.py --trainable_encoder_layers 0 --learning_rate 1e-3

# Staged unfreezing at epoch 15
python deep_response.py --trainable_encoder_layers 6 --unfreeze_epoch 15 --unfreeze_layers 12
```

Checkpoints and per-sample test predictions are written to `checkpoints/<run>/` (`fold<k>.pt`, `results/<k>/sample_predictions.csv`); cross-validation metrics are saved to `logs/<run>_results.json`.

### Advanced Options

| Argument | Default | Description |
|---|---|---|
| `--weight_decay` | `1e-4` | AdamW weight decay |
| `--dropout` | `0.15` | Head dropout rate |
| `--ranking_weight` | `0.0` | Pairwise ranking loss weight |
| `--ranking_group_mode` | `auto` | Ranking group (`auto`, `cell`, `drug`, `both`) |
| `--modality_dropout_drug` | `0.0` | Drug embedding dropout probability |
| `--modality_dropout_cell` | `0.0` | Cell embedding dropout probability |
| `--hard_validation` | `True` | Similarity-aware hard validation split |
| `--ood_weighting` | `True` | Rare-drug + OOD sample weighting |
| `--residual_target` | `False` | Train on residual `y - mean(y_train)` |
| `--checkpoint_metric` | `val_loss` | Metric for best model selection |
| `--unfreeze_epoch` | `-1` | Epoch to unfreeze encoder (`-1`=disabled) |
| `--unfreeze_layers` | `12` | Layers to unfreeze at `unfreeze_epoch` |
| `--unfreeze_lr_factor` | `0.1` | LR multiplier after unfreezing |

### Comet ML Integration

To enable experiment tracking, create a `dev.env` file in the project root:

```
api_key=YOUR_API_KEY
project_name=YOUR_PROJECT
workspace=YOUR_WORKSPACE
```

Then run with `--use_comet True`.

## License

<a rel="license" href="http://creativecommons.org/licenses/by-nc-nd/4.0/"><img alt="Creative Commons License" style="border-width:0" src="https://i.creativecommons.org/l/by-nc-nd/4.0/88x31.png" /></a><br />This work is licensed under a <a rel="license" href="http://creativecommons.org/licenses/by-nc-nd/4.0/">Creative Commons Attribution-NonCommercial-NoDerivatives 4.0 International License</a>.
