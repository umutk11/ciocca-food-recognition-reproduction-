# GT-only Ciocca food recognition pipeline

This repo rebuilds the ground-truth branch of Ciocca, Napoletano and
Schettini, "Food recognition: a new dataset, experiments and results".

Scope is intentionally narrow:

- use UNIMIB2016 ground-truth polygon annotations as the only ROI source
- do not implement or call the automatic segmentation pipeline
- use the paper classification branches: global, patch, posterior sum,
  posterior product
- use the paper classifiers: k-NN with k=3 and RBF SVM with CV-selected
  parameters
- use the paper metrics: Food SA, Food MAA, Tray Accuracy

The paper names some descriptors whose exact external artifact is not included
in the PDF. The code does not fake those. `cnn128` requires the trained VGG-M
128 model, `bocfr` requires the 1024-word codebook, and `cwt` requires a
dual-tree complex wavelet implementation.

## Data

Pass the UNIMIB2016 root with:

```powershell
python scripts\inspect_paper_dataset.py --data-dir "C:\path\to\UNIMIB2016"
```

The root must contain:

- `TrainingSet.mat`
- `TestSet.mat`
- `annotations.mat`
- `final_food_list.mat`
- `original\*.jpg`

## Run one paper row

```powershell
python scripts\train_eval_gt.py `
  --data-dir "C:\path\to\UNIMIB2016" `
  --descriptor cnn4096 `
  --classifier svm `
  --approach sum `
  --out runs\svm_gt_sum_cnn4096
```

## Run the GT Table III matrix

```powershell
python scripts\run_paper_gt_matrix.py `
  --data-dir "C:\path\to\UNIMIB2016" `
  --out runs\paper_gt_matrix
```

