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

DeepResponse has two entry points: `deep_response.py` for training and fine-tuning, and `inference.py` for prediction.

```bash
python deep_response.py --help
python inference.py --help
```

### Training

```bash
python deep_response.py [OPTIONS]
```

#### Key Arguments

| Argument | Default | Description |
|---|---|---|
| `--data_source` | `depmap` | Training data source (`depmap`, `gdsc`, `ccle`, `custom`) |
| `--data_dir` | `None` | Data directory; required for `--data_source custom` |
| `--split_type` | `random` | Splitting strategy (see below) |
| `--training_mode` | `standard` | How much data trains and what is held out (see below) |
| `--evaluation_source` | `None` | Evaluation source (required for `cross_domain`) |
| `--trainable_encoder_layers` | `12` | SELFormer layers to fine-tune (`-1`=all, `0`=frozen) |
| `--drug_representation_mode` | `selformer` | Drug encoder (`selformer`, `graph_only`, `dual_view_graph`) |
| `--response_decomposition` | `none` | Response head (`dual_view_additive` in the paper) |
| `--fusion_type` | `film_bilinear` | Fusion head type |
| `--omics_mask` | `1,1,1,1` | Active omics channels (see Multi-Omics Configuration) |
| `--epochs` | `100` | Max training epochs |
| `--batch_size` | `64` | Training batch size |
| `--learning_rate` | `5e-5` | Optimizer learning rate |
| `--patience` | `20` | Early stopping patience |
| `--n_splits` | `5` | Number of CV folds |
| `--export_model` | `None` | Directory to write a pretrained model to after training |
| `--use_comet` | `True` | Enable Comet ML tracking |

#### Split Strategies

| Strategy | Description |
|---|---|
| `random` | Random train/val/test split |
| `cell_stratified` | Cell lines are disjoint across splits |
| `drug_stratified` | Drug identities are disjoint across splits |
| `drug_cell_stratified` | Both drugs and cells are stratified |
| `cross_domain` | Train on `--data_source`, evaluate on `--evaluation_source` |

#### Training Modes

| `--training_mode` | Trains on | Holds out | Result |
|---|---|---|---|
| `standard` (default) | ~80% | ~10% validation, ~10% test | Best validation checkpoint, scored on the test split |
| `validation` | ~90% | ~10% validation | Best validation checkpoint, no test metrics |
| `full` | Every eligible sample | Nothing | The weights of the last of `--epochs` epochs |

The percentages are approximate and describe one split of `--n_splits 1`. Cross-validation sizes
follow `--n_splits` instead, and `drug_cell_stratified` reaches its strictly disjoint blocks by
leaving the remaining drug-cell pairs out of every split, so its shares are lower throughout.

`validation` and `full` train a single model, so they require `--n_splits 1`, and they are rejected
for `cross_domain`, whose only result is the held-out evaluation. Both keep the validation logic of
the chosen split: under `drug_stratified` the training and validation drug identities stay
disjoint, and the validation identities are drawn from all eligible data rather than from a
remaining pool. Normalization statistics, the additive global mean and the auxiliary targets are
computed from the training rows of the mode, which in `full` is the whole dataset.

`full` has no validation set, so early stopping, checkpoint selection and validation metrics are
off, SWA defaults to off, and `--epochs` is the only stopping rule; choose it from a `validation`
run rather than from the default. Passing `--swa_start_pct` explicitly still enables averaging, but
the resulting checkpoint is neither selected nor exported. The cosine schedule spans `--epochs`, so
a shorter budget anneals the learning rate over that budget instead of following the first epochs
of a longer one. Training also keeps the final partial batch in this mode, so every sample is seen
each epoch; the one exception is a trailing batch of a single row, which the cell encoder's batch
normalization cannot process.

```bash
# 90/10 with drug-stratified validation, best validation checkpoint exported
python deep_response.py --data_source depmap --split_type drug_stratified --n_splits 1 \
  --training_mode validation --export_model pretrained_models/validation_model

# Every eligible sample, a fixed 15 epochs, last epoch exported
python deep_response.py --data_source depmap --split_type drug_stratified --n_splits 1 \
  --training_mode full --epochs 15 --export_model pretrained_models/deep_response
```

#### Examples

```bash
# Paper configuration, unseen drugs (partitions 42, 43, 44 via --random_state)
python deep_response.py --data_source depmap --split_type drug_stratified --random_state 42 \
  --split_order canonical --use_comet false --learning_rate 1e-4 --patience 18 --dropout 0.2 \
  --trainable_encoder_layers 0 --latent_dim 192 --rank_dim 96 \
  --drug_representation_mode dual_view_graph --view_fusion concat \
  --response_decomposition dual_view_additive --drug_aux_loss_weight 1.0 \
  --drug_correlation_loss_weight 0.35 --cell_aux_loss_weight 0.05 \
  --ranking_weight 0.05 --ranking_group_mode cell --variance_loss_weight 0.2 --variance_loss_min_ratio 1.0

# DepMap with drug-cell stratified 5-fold CV
python deep_response.py --data_source depmap --split_type drug_cell_stratified --n_splits 5

# Cross-domain: train on GDSC, evaluate on CCLE
python deep_response.py --data_source gdsc --evaluation_source ccle --split_type cross_domain

# Staged unfreezing at epoch 15
python deep_response.py --trainable_encoder_layers 6 --unfreeze_epoch 15 --unfreeze_layers 12
```

Checkpoints and per-sample test predictions are written to `checkpoints/<run>/` (`fold<k>.pt`, `results/<k>/sample_predictions.csv`); cross-validation metrics are saved to `logs/<run>_results.json`.

#### Advanced Options

| Argument | Default | Description |
|---|---|---|
| `--weight_decay` | `1e-4` | AdamW weight decay |
| `--dropout` | `0.15` | Head dropout rate |
| `--ranking_weight` | `0.0` | Pairwise ranking loss weight |
| `--ranking_group_mode` | `auto` | Ranking group (`auto`, `cell`, `drug`) |
| `--modality_dropout_drug` | `0.0` | Drug embedding dropout probability |
| `--modality_dropout_cell` | `0.0` | Cell embedding dropout probability |
| `--hard_validation` | `False` | Similarity-aware hard validation split, used by `drug_stratified` |
| `--ood_weighting` | `True` | Rare-drug + OOD sample weighting |
| `--residual_target` | `False` | Train on residual `y - mean(y_train)` |
| `--checkpoint_metric` | `val_loss` | Metric for best model selection |
| `--unfreeze_epoch` | `-1` | Epoch to unfreeze encoder (`-1`=disabled) |
| `--unfreeze_layers` | `12` | Layers to unfreeze at `unfreeze_epoch` |
| `--unfreeze_lr_factor` | `0.1` | LR multiplier after unfreezing |
| `--drug_mean_shrinkage` | per split | Choose a per-fold prediction calibration on validation and store it |

#### Drug-Mean Shrinkage

Drug-mean shrinkage adds one step after a fold has finished training. Each prediction is pulled
towards the mean response of its own drug over that fold's training rows,

```
prediction = train_drug_mean + alpha * (prediction - train_drug_mean)
```

and the strength `alpha` is chosen for the fold over `[0, 1]` in steps of `0.01`, on the validation
rows alone. The candidates are the best validation checkpoint and, where the run produced one, the
SWA average, each with and without shrinkage. The candidate with the lowest validation RMSE wins,
and ties go to the unshrunk native checkpoint. Test data takes no part in the choice.

Training itself is untouched: the loss, the optimizer, early stopping and checkpoint selection run
exactly as they do without the option, and the native and SWA test metrics are reported unchanged
beside the new ones. Each fold writes `results/<fold>/drug_mean_shrinkage.json` with its alpha, the
scored candidates and the training drug means, and a separate test scoring of the winning candidate
under `results/<fold>/validation_selected/`. There is no global-mean or nearest-neighbour fallback.

A drug the fold never trained on has no training mean to shrink towards, so the shrinkage step
leaves its prediction untouched at any alpha. On splits that hold out whole drugs —
`drug_stratified` and `drug_cell_stratified` — the calibration therefore changes nothing on its own.
The prediction can still differ, because the winning candidate may be the SWA average rather than
the native checkpoint, and different weights give different predictions for seen and unseen drugs
alike. The native channel of such a run is unchanged in every case.

The step is therefore on by default where it has something to calibrate and off where it has not:

| Split | Default |
|---|---|
| `random` | on |
| `cell_stratified` | on |
| `drug_stratified` | off |
| `drug_cell_stratified` | off |
| `cross_domain` | off |

`--drug_mean_shrinkage true` and `--drug_mean_shrinkage false` override that for any split.
`--training_mode full` holds out no validation rows, so the step is off there whatever is asked,
with a warning when it was asked for explicitly.

#### Comet ML Integration

To enable experiment tracking, create a `dev.env` file in the project root:

```
api_key=YOUR_API_KEY
project_name=YOUR_PROJECT
workspace=YOUR_WORKSPACE
```

Then run with `--use_comet True`.

### Pretrained Models

A pretrained model is a self-contained directory:

```
pretrained_models/deep_response/
├── model.pt
└── selformer_tokenizer/
```

`model.pt` holds the architecture configuration, the trained weights, the gene axis of the cell
features, the omics mask, the cell-feature normalization statistics, the target transform and the
provenance of the training run. `selformer_tokenizer/` holds the SELFormer tokenizer; the backbone
weights are not copied, since the trained weights already contain them. A model directory therefore
loads without the training data, the training logs or a local SELFormer download.

The pretrained DeepResponse model will be published later. Until then, export a model from your own
run:

```bash
python deep_response.py --data_source depmap --split_type random --n_splits 1 \
  --export_model pretrained_models/deep_response
```

Choose a new or empty output directory for each export. Existing model directories and symbolic links are rejected.

Export writes the checkpoint the run selected — the best validation checkpoint, or the last epoch
under `--training_mode full` — and records the training mode, the number of training samples, the
seed, the epoch count and the selection rule in the model's provenance. It requires `--n_splits 1`;
with cross-validation the choice of fold would be arbitrary, so it is rejected.

When the run was trained with drug-mean shrinkage, export writes the checkpoint that won on
validation — the native one or the SWA average — together with that candidate's alpha and training
drug means, and the provenance names the weights actually written. Inference applies that stored
calibration without being asked to.

### Inference

A pretrained model directory carries no cell line data, so the omics of the cell lines to predict
come from the user: per-channel CSVs with `--omics-dir` (see Custom Datasets) or npz archives with
`--extra-cell-features`, which must be on the model's gene axis.

```bash
# Compounds and cell lines from a configuration file, omics from the processed DepMap archive
python inference.py --model pretrained_models/deep_response \
  --config config/inference.json \
  --extra-cell-features dataset_creator/depmap/processed/cell_line_features.npz \
  --output-dir predictions/

# Gene expression only, for cell lines that are not in the training data
python inference.py --model pretrained_models/deep_response \
  --omics-dir my_data --omics-mask 1,0,0,0 \
  --library compounds.csv --cell-lines all --output-dir predictions/

# A compound library with custom column names, across named cell lines
python inference.py --model pretrained_models/deep_response \
  --library drugbank.csv --smiles-column structure --name-column name \
  --cell-lines MCF7,ACH-000971 \
  --extra-cell-features dataset_creator/depmap/processed/cell_line_features.npz \
  --output-dir predictions/
```

`--cell-lines all` predicts for every cell line that has omics features.

Instead of a pretrained model, the fold checkpoints of a training run can be used directly. Such a
run reads the omics of its own data source and its per-fold statistics are reconstructed from the
training arguments, which works for the `random`, `drug_stratified`, `cell_stratified` and
`drug_cell_stratified` splits:

```bash
# Ensemble of every fold checkpoint of a run
python inference.py --run-dir checkpoints/depmap_drug_stratified_stl0_<timestamp>_pid<pid> \
  --library compounds.csv --cell-lines all --output-dir predictions/

# A single checkpoint
python inference.py --run-dir checkpoints/depmap_drug_stratified_stl0_<timestamp>_pid<pid> \
  --checkpoint checkpoints/depmap_drug_stratified_stl0_<timestamp>_pid<pid>/fold1.pt \
  --library compounds.csv --cell-lines MCF7 --output-dir predictions/
```

`--run-dir` can be repeated to ensemble several runs, and a run's training arguments are read from
the matching `logs/*_pid<pid>_results.json` unless `--run-config` names another file. Without
`--checkpoint` every fold of the directory is used, and predictions are averaged across
checkpoints.

Asked for nothing further, inference predicts a run the way that run's own training decided. A run
trained with drug-mean shrinkage is predicted with the checkpoint each fold chose on validation and
with that fold's alpha, and a run or model without a stored calibration is predicted raw from its
`fold<n>.pt` checkpoints, exactly as before this option existed.

`--checkpoint-channel` names the channel instead: `native` takes `fold<n>.pt`, `swa` takes
`fold<n>_swa.pt`, and `validation_selected` takes whichever of the two that fold chose. A fold with
no SWA file is never dropped quietly from the ensemble, and neither is a fold whose validation
choice was not recorded — the run is rejected instead. `--checkpoint` names the files themselves
and cannot be combined with `--checkpoint-channel`, since each named file already is a channel.

`--shrinkage false` turns the calibration off, and `--shrinkage` turns it on for a run or model that
carries one. The alpha applied always belongs to the weights in use: the native alpha to
`fold<n>.pt`, the SWA alpha to `fold<n>_swa.pt`, and the winning candidate's alpha under
`validation_selected`. It is applied after the target transform is inverted and before the folds are
averaged, so each fold contributes its own alpha and its own training drug means, and compounds no
fold trained on keep their raw prediction. `--shrinkage` on a run or model that stored no
calibration is an error rather than a silent no-op, and so is a run whose folds disagree about
whether they have one.

`provenance_<tag>.json` records the channel, the alpha and the shrinkage state of every checkpoint
that contributed, so a prediction table can be traced back to the weights behind it.

```bash
# Raw native predictions from a run trained with shrinkage
python inference.py --run-dir checkpoints/depmap_random_stl0_<timestamp>_pid<pid> \
  --checkpoint-channel native --shrinkage false \
  --library compounds.csv --cell-lines all --output-dir predictions/
```

A configuration file lists the compounds and, optionally, the cell lines; `id` is optional and
`cell_lines` also accepts `"all"`:

```json
{
  "compounds": [
    {"name": "Aspirin", "smiles": "CC(=O)Oc1ccccc1C(=O)O"},
    {"name": "Caffeine", "smiles": "Cn1cnc2c1c(=O)n(C)c(=O)n2C"}
  ],
  "cell_lines": ["MCF7", "HCT116", "HuH-7"]
}
```

A library CSV needs one column of SMILES (`--smiles-column`, `smiles` by default); compound
identifiers and names are optional (`--id-column`, `--name-column`).

Up to four files are written to `--output-dir`:

| File | Content |
|---|---|
| `predictions_full.csv` | One row per compound, one pIC<sub>50</sub> column per cell line, plus `mean_across_cells` and the number of checkpoints behind each row |
| `rejected_compounds_full.csv` | Compounds dropped before inference, with the reason; written only if any |
| `incomplete_compounds_full.csv` | Compounds whose ensemble value rests on fewer than all checkpoints; written only if any |
| `provenance_full.json` | Command, model, input checksums, device, cell lines, the omics mask actually used and the per-checkpoint records |

The `full` suffix becomes `limit<N>` when `--limit N` is given.

### Fine-Tuning

Fine-tuning starts from a pretrained model directory and uses the same entry point as training. The
architecture, the gene axis and the normalization statistics come from the pretrained model, so the
architecture options need not be repeated. The statistics are reused rather than recomputed, which
is what the frozen cell encoder expects and keeps the user's validation and test rows out of the
preprocessing.

```bash
python deep_response.py \
    --pretrained_model pretrained_models/deep_response \
    --data_source custom \
    --data_dir my_data \
    --omics_mask 1,0,0,0 \
    --finetune_scope cell_head \
    --split_type random \
    --n_splits 1 \
    --learning_rate 1e-5 \
    --epochs 20 \
    --export_model models/my_model
```

| `--finetune_scope` | Trains |
|---|---|
| `head` (default) | Fusion and prediction head only; both encoders stay frozen |
| `cell_head` | Cell encoder, fusion and prediction head |
| `full` | Every parameter the pretrained model left unfrozen |

`--training_mode` applies to fine-tuning as well: `validation` fine-tunes on ~90% of the user's
data and keeps a validation split for checkpoint selection, and `full` fine-tunes on all of it for
a fixed number of epochs. The pretrained normalization statistics are reused in every mode.

A parent model's drug-mean calibration is never carried over. Its alpha and drug means were fitted
on the parent's validation rows and training drugs, and fine-tuning changes both the weights and the
cohort they would have to describe. Fine-tuning on `random` or `cell_stratified` fits a new one on
the run's own validation rows, and `--drug_mean_shrinkage true` asks for one on any split. Without
one the exported model carries no calibration and is predicted raw.

Under the `full` scope, the SELFormer backbone follows the `--trainable_encoder_layers` setting the
model was pretrained with: a model pretrained with `0` keeps its backbone frozen, and only the drug
projections, the graph encoder, the cell encoder and the head are trained. Frozen submodules stay in
evaluation mode, so their batch-normalization statistics and dropout do not drift.

The exported model is itself a pretrained model directory and can be used for prediction directly:

```bash
python inference.py --model models/my_model --omics-dir my_data \
  --library compounds.csv --cell-lines all --output-dir predictions/
```

### Custom Datasets

`--data_source custom --data_dir my_data` reads a drug response table and the omics tables of the
active channels from one directory:

```
my_data/
├── drug_response_features.csv
├── gene_expression.csv
├── crispr.csv
├── copy_number_variation.csv
└── methylation.csv
```

Each drug name must identify one valid molecular structure. Gene columns must have unique headers.
When inference uses both NPZ and CSV files, finite CSV measurements override the corresponding NPZ values.

Only `drug_response_features.csv` and the CSVs of the channels that `--omics_mask` activates are
required; a channel that is switched off is never read, even if its file exists. Alternatively, the
directory may hold a `cell_line_features.npz` of `(4, n_genes)` arrays keyed by cell line, on the
pretrained model's gene axis, which is verified against `gene_axis.csv` and the archive's
`__gene_axis__` entry.

The response table has one row per drug-cell pair:

```csv
drug_name,smiles,cell_line_name,pic50,drug_id
cudc101,C#Cc1cccc(Nc2ncnc3cc(OC)c(OCCCCCCC(=O)NO)cc23)c1,ACH-000001,4.2467,273
cudc101,C#Cc1cccc(Nc2ncnc3cc(OC)c(OCCCCCCC(=O)NO)cc23)c1,ACH-000004,6.7237,273
```

`drug_name`, `smiles`, `cell_line_name` and `pic50` are required; `drug_id` is optional and used
only by `--split_order canonical`. The target is pIC<sub>50</sub>, i.e. `-log10(IC50 in M)`, as in
the processed DepMap data. Drug identity for the stratified splits comes from the SMILES, not the
name.

An omics table has one row per cell line and one column per gene:

```csv
cell_line_name,ABCB6,ABCC5,ABCF1
ACH-000983,2.249,3.609,5.601
ACH-000371,1.816,3.310,5.692
```

- The first column holds the cell line identifiers and must match `cell_line_name` in the response
  table; response rows whose cell line has no omics features are dropped with a warning, as are
  cell lines without a single finite value.
- Gene columns are matched to the model's gene axis after normalization, so `ABCB6`, `abcb6`,
  `ABCB6 (10058)` and `ABCB6_at` resolve to the same gene; several columns of one gene are averaged.
- Missing genes and empty cells take the model's training mean, which is zero on the standardized
  scale the model reads; matched and missing counts are logged, and a table that matches no gene at
  all is rejected.
- Values are expected on the scale of their source, as in the processed DepMap data: log2(TPM+1)
  gene expression, CRISPR dependency probabilities, relative copy number and methylation beta
  values. No scaling is needed, since the model standardizes them with the pretrained statistics.

### Multi-Omics Configuration

The cell encoder reads four omics channels in this order:

```
gene_expression, crispr, copy_number_variation, methylation
```

The mask selects the active channels; the inactive ones are zero after normalization, so the
four-channel architecture is unchanged.

| Mask | Channels |
|---|---|
| `1,1,1,1` | All omics (default) |
| `1,0,0,0` | Gene expression only |
| `0,1,0,0` | CRISPR only |
| `1,0,1,0` | Gene expression + CNV |
| `1,1,0,1` | All except CNV |

Training and fine-tuning take the mask from `--omics_mask`, prediction from `--omics-mask`. At
prediction time it defaults to the mask stored in the model and can only narrow it: a channel that
was inactive during training carries no trained weights and cannot be switched on. Narrowing works
for both CSV and npz inputs, the mask actually used is recorded in the provenance file, and
withholding a channel the model was trained with can change the predictions.

## License

<a rel="license" href="http://creativecommons.org/licenses/by-nc-nd/4.0/"><img alt="Creative Commons License" style="border-width:0" src="https://i.creativecommons.org/l/by-nc-nd/4.0/88x31.png" /></a><br />This work is licensed under a <a rel="license" href="http://creativecommons.org/licenses/by-nc-nd/4.0/">Creative Commons Attribution-NonCommercial-NoDerivatives 4.0 International License</a>.
