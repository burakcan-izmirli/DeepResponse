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
- **Multi-scale CNN Cell Encoder** — processes 4-channel multi-omics profiles (gene expression, CRISPR, CNV, methylation) across the selected landmark genes with channel attention and attention pooling
- **FiLM-Bilinear Interaction** — couples drug and cell embeddings via bidirectional feature-wise linear modulation and a low-rank bilinear interaction
- **Additive Response Decomposition** — predicts the response as global mean + drug effect + cell-line effect + drug-cell interaction

<img width="3959" height="1856" alt="deep_response_architecture" src="https://github.com/user-attachments/assets/e1fbd87b-8718-45c7-a2aa-8c25cd9c07ac" />

## Installation

Run these commands from the repository root on Linux with Anaconda or Miniconda.

```bash
conda env create -f linux_env.yml
conda activate deep-response
```

Download the [SELFormer weights](https://github.com/HUBioDataLab/SELFormer) to `pretrained/selformer/`.
Download the [datasets](https://drive.google.com/drive/folders/1xfcCyPMVGzhtBxrfv3VtTyCqsOG9oRQk?usp=sharing)
and keep the `dataset_creator/<source>/processed/` directory structure.

To build a dataset from raw files, place them in `dataset_creator/<source>/raw/` and run the corresponding command.

```bash
python -m dataset_creator.depmap.depmap_dataset_creator
python -m dataset_creator.ccle.ccle_dataset_creator
python -m dataset_creator.gdsc.gdsc_dataset_creator
```

For GDSC–CCLE evaluation in either direction, download the prepared pair or run this after building both datasets.

```bash
python -m dataset_creator.cross_domain.cross_domain_dataset_creator --sources gdsc ccle
```

This writes the shared genes to `dataset_creator/cross_domain/gdsc_ccle/` and keeps both standalone datasets intact.

## Usage

### Training

Start a five-fold random split on DepMap without [Comet ML](#comet-ml).

```bash
python deep_response.py --data_source depmap --split_type random --use_comet false
```

The default model uses SELFormer alone. For the dual-view model, see the [paper configuration](#examples).
Run `python deep_response.py --help` or `python inference.py --help` for all options.

#### Key Arguments

| Argument | Default | Purpose |
|---|---|---|
| `--data_source` | `depmap` | Training dataset (`depmap`, `gdsc`, `ccle` or `custom`) |
| `--split_type` | `random` | How to split the data |
| `--training_mode` | `standard` | Which validation and test sets to hold out |
| `--n_splits` | `5` | Number of folds |
| `--drug_representation_mode` | `selformer` | `selformer`, `graph_only` or `dual_view_graph` |
| `--omics_mask` | `1,1,1,1` | [Active omics channels](#multi-omics-configuration) |
| `--epochs` | `100` | Maximum training epochs |
| `--batch_size` | `64` | Samples per batch |
| `--learning_rate` | `5e-5` | Initial learning rate |

#### Multi-Omics Configuration

The channel order is gene expression, CRISPR, copy number and methylation.
Use `--omics_mask` for training and fine-tuning, or `--omics-mask` for inference.
You can disable channels after training, but you cannot enable a channel the model never used.

| Mask | Active channels |
|---|---|
| `1,1,1,1` | All four |
| `1,0,0,0` | Gene expression only |
| `0,1,0,0` | CRISPR only |
| `1,0,1,0` | Gene expression and copy number |
| `1,1,0,1` | All except CNV |

#### Split Strategies

| Split | Held-out data |
|---|---|
| `random` | Random drug–cell pairs |
| `cell_stratified` | Unseen cell lines |
| `drug_stratified` | Unseen drugs |
| `drug_cell_stratified` | Unseen drugs and unseen cell lines |
| `cross_domain` | A second dataset specified by `--evaluation_source` |

#### Training Modes

| Mode | Validation | Test | Exported weights |
|---|---|---|---|
| `standard` | Yes | Yes | Selected on validation |
| `validation` | Yes | No | Selected on validation |
| `full` | No | No | Last epoch |

Use `--n_splits 1` for `validation` and `full`. Choose the epoch count on validation data before training on all samples.
Cross-domain evaluation requires `standard` mode.

#### Examples

For the paper's unseen-drug configuration, run once per partition with `--random_state` set to `42`, `43` and `44`.

```bash
python deep_response.py --data_source depmap --split_type drug_stratified --random_state 42 \
  --split_order canonical --use_comet false --learning_rate 1e-4 --patience 18 --dropout 0.2 \
  --trainable_encoder_layers 0 --latent_dim 192 --rank_dim 96 \
  --drug_representation_mode dual_view_graph --view_fusion concat \
  --response_decomposition dual_view_additive --drug_aux_loss_weight 1.0 \
  --drug_correlation_loss_weight 0.35 --cell_aux_loss_weight 0.05 \
  --ranking_weight 0.05 --ranking_group_mode cell --variance_loss_weight 0.2 --variance_loss_min_ratio 1.0
```

Setting `--evaluation_source` automatically selects `cross_domain`.

```bash
python deep_response.py --data_source gdsc --evaluation_source ccle
python deep_response.py --data_source ccle --evaluation_source gdsc
```

Find fold checkpoints and test predictions in `checkpoints/<run>/` and metrics in `logs/<run>_results.json`.

#### Drug-Mean Shrinkage

For `random` and `cell_stratified`, DeepResponse uses validation RMSE to choose between native and available
SWA weights, with or without blending predictions toward each drug's training mean.
Unseen drugs keep the selected model's prediction. Use `--drug_mean_shrinkage false` to disable this step.
Full training skips it because there is no validation set.

#### Comet ML

Experiment tracking is enabled by default. Set these values in `dev.env` at the repository root,
or pass `--use_comet false` to disable tracking.

```dotenv
api_key=YOUR_API_KEY
project_name=YOUR_PROJECT
workspace=YOUR_WORKSPACE
```

### Pretrained Models

The pretrained model has not been published yet. To export your own, choose a new or empty
directory and set `--n_splits 1`. The export contains `model.pt` and `selformer_tokenizer/`.

```bash
# Export the model selected on validation data
python deep_response.py --data_source depmap --split_type drug_stratified --n_splits 1 \
  --training_mode validation --export_model pretrained_models/validation_model

# Train on all samples for a fixed epoch count (15 in this example)
python deep_response.py --data_source depmap --split_type drug_stratified --n_splits 1 \
  --training_mode full --epochs 15 --export_model pretrained_models/deep_response
```

### Inference

Supply cell features separately from the exported model. The [example JSON](config/inference.json)
lists compounds by `name` and `smiles` and specifies the target `cell_lines`.

```bash
python inference.py --model pretrained_models/deep_response \
  --config config/inference.json \
  --extra-cell-features dataset_creator/depmap/processed/cell_line_features.npz \
  --output-dir predictions/
```

To screen a CSV library, include a `smiles` column. This example uses only gene expression
from `my_data/gene_expression.csv` for every available cell line.

```bash
python inference.py --model pretrained_models/deep_response \
  --omics-dir my_data --omics-mask 1,0,0,0 \
  --library compounds.csv --cell-lines all --output-dir predictions/
```

To average fold predictions from a training run, replace `checkpoints/my_run` with the run directory.

```bash
python inference.py --run-dir checkpoints/my_run \
  --library compounds.csv --cell-lines all --output-dir predictions/
```

Use `--checkpoint` for one file or `--checkpoint-channel` for `native`, `swa` or `validation_selected`.
Inference applies stored shrinkage by default. Use `--shrinkage false` for raw predictions.

The output directory contains `predictions_full.csv` with predicted pIC<sub>50</sub> values and
`provenance_full.json` with run details. Rejected or incomplete compounds appear in separate CSVs.

### Fine-Tuning

Fine-tuning reuses the exported model's architecture, gene order and normalization statistics.
This example uses a [custom dataset](#custom-datasets) with gene expression only.

```bash
python deep_response.py --pretrained_model pretrained_models/deep_response \
  --data_source custom --data_dir my_data --omics_mask 1,0,0,0 \
  --finetune_scope cell_head --split_type random --n_splits 1 \
  --learning_rate 1e-5 --epochs 20 --export_model models/my_model
```

| `--finetune_scope` | Trainable components |
|---|---|
| `head` (default) | Fusion and prediction head |
| `cell_head` | Cell encoder, fusion and prediction head |
| `full` | All parameters left trainable during pretraining |

Use `--model models/my_model` for inference with the fine-tuned model.

### Custom Datasets

Place `drug_response_features.csv` and one CSV per active omics channel in `--data_dir`.
The response table needs one row per drug–cell pair. `drug_id` is optional.
Compute `pic50` as `-log10(IC50 in mol/L)`.

```csv
drug_name,smiles,cell_line_name,pic50,drug_id
cudc101,C#Cc1cccc(Nc2ncnc3cc(OC)c(OCCCCCCC(=O)NO)cc23)c1,ACH-000001,4.2467,273
cudc101,C#Cc1cccc(Nc2ncnc3cc(OC)c(OCCCCCCC(=O)NO)cc23)c1,ACH-000004,6.7237,273
```

Each omics file needs one row per cell line. Match `cell_line_name` to the response table
and use gene symbols as column headers.

```csv
cell_line_name,ABCB6,ABCC5,ABCF1
ACH-000001,4.681,3.985,5.738
ACH-000004,4.717,5.031,5.720
```

| File | Expected values |
|---|---|
| `gene_expression.csv` | log2(TPM + 1) |
| `crispr.csv` | CRISPR dependency probabilities |
| `copy_number_variation.csv` | Relative copy number |
| `methylation.csv` | Methylation beta values |

The model fills missing genes with their training means. At least one gene must match.
Alternatively, supply `cell_line_features.npz` with one `(4, n_genes)` array per cell line
and a matching `gene_axis.csv` in the pretrained model's gene order.

## License

<a rel="license" href="http://creativecommons.org/licenses/by-nc-nd/4.0/"><img alt="Creative Commons License" style="border-width:0" src="https://i.creativecommons.org/l/by-nc-nd/4.0/88x31.png" /></a><br />This work is licensed under a <a rel="license" href="http://creativecommons.org/licenses/by-nc-nd/4.0/">Creative Commons Attribution-NonCommercial-NoDerivatives 4.0 International License</a>.
