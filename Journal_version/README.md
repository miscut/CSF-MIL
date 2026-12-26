# CSF-MIL

This is the journal extension of CSF-MIL for lymph node metastasis (LNM)
prediction in T1 gastric cancer. It combines multiscale primary tumor
features with pathological variables.

## 1. Prepare the data

Run the commands from this directory. Install the dependencies with
`python -m pip install -r requirements.txt`.

The scripts start from precomputed CONCH patch features. For each patient,
save one float32 tensor of shape `[number_of_patches, 512]` at each
magnification with `torch.save`. The patch counts can differ across scales.
Use the same patient ID in the filenames and both CSV files.
If the encoder returns a NumPy array, save it as a tensor with
`torch.save(torch.as_tensor(features, dtype=torch.float32), path)`.
Newer PyTorch versions may reject .pt files containing pickled NumPy arrays.

```text
features/
  internal/
    5x/pt_files/P001.pt
    10x/pt_files/P001.pt
    20x/pt_files/P001.pt
  external/
    5x/pt_files/P101.pt
    10x/pt_files/P101.pt
    20x/pt_files/P101.pt
label/
  fold_internal.csv
  fold_external.csv
  clinical_features_internal.csv
  clinical_features_external.csv
```

**Fold files.** Use five rows for internal cross-validation and one row
for the external cohort, without a header. Each CSV cell contains one
patient ID and a binary label. Example of one row:

```csv
"['P001', 0]","['P002', 1]","['P003', 0]"
```

Keep patients disjoint across folds and cohorts. Include both classes in
each test set. Use enough cases per class for the training/validation split.

**Pathological variables.** Provide encoded values for tumor budding,
Lauren classification, invasion depth, muscularis mucosae status,
tumor-stroma ratio and tumor-infiltrating lymphocytes. Example:

```csv
id,budding,lauren,depth,mm_status,tsr,tils
P001,0,0.5,0.32,1,0.4,0.1
P002,1,0,0.41,1,0.3,0.2
P003,0,1,0.27,0,0.2,0.3
```

The example IDs and values are fictional. Unmatched IDs use the
`DEFAULT_CLINICAL` values defined in the training and test scripts.

## 2. Train CSF-MIL

Edit the paths and training settings at the top of the main block in
`1.1_gate_cs_train.py`. Each feature path points to the parent of `pt_files`.

```bash
python 1.1_gate_cs_train.py
```

Each fold reserves 10% of each remaining class for validation. The three
loss terms supervise the fused prediction, the cross-scale feature and the
six input variables. The script saves checkpoints in `evaluation/` by
validation accuracy (`acc`), loss (`los`) and AUC (`auc`).

## 3. Test CSF-MIL

Set `external` in `1.2_gate_cs_test.py` and check the paths in the selected
block. Keep the training checkpoints in `evaluation/`.

```bash
python 1.2_gate_cs_test.py
```

- `external = False` evaluates each held-out fold using its AUC checkpoint.
- `external = True` evaluates all five models on the same external cohort.
  Folds 0, 1, 3 and 4 use loss checkpoints. Fold 2 uses the AUC checkpoint.

The script saves patient probabilities, fold metrics and five-fold summary
statistics under `evaluation/internal/` or `evaluation/external/`.

For the exploratory LVSI task, use `label/fold_lvsi.csv` in both scripts
and run internal evaluation. Keep a separate copy of the LNM checkpoints
and results before training on another task.
