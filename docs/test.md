# Test

Testing compares the results with reference segmentations. Run inference with `--keep-names`, so that every result carries the name of its
scan:

```bash
strega infer --weights network --input-folder /data/scans --output results --keep-names
```

The examples expect the reference of `scans/anna.nii.gz` at `labels/anna.nii.gz`, on the same grid as the scan.

## Segmentation

`evaluate.py` of the [StRegA repository](https://github.com/soumickmj/StRegA) computes Dice, precision, recall, F1 and specificity per
scan. Collect the masks in one folder first:

```bash
mkdir masks
for f in results/*/strega/mask_native.nii.gz; do
    name=$(basename $(dirname $(dirname $f)))
    cp $f masks/${name}_anomaly_mask.nii.gz
done
python evaluate.py --predictions masks --ground_truth labels --binarize_gt --output scores.csv
```

Results of `inference.py` can be given directly with `--predictions`.

## Volumes

```python
import nibabel as nib
import numpy as np
import pandas as pd

found = pd.read_csv("results/summary.csv").set_index("case")["anomaly"].astype(str).str.lower() == "true"
truth = pd.Series({case: bool(np.asarray(nib.load(f"labels/{case}.nii.gz").dataobj).any()) for case in found.index})
print(pd.crosstab(truth, found, rownames=["reference"], colnames=["StRegA"]))
```

## Slices

`slices.csv` counts slices in SRI24 space, so this needs labels in SRI24 space. For scans given with `--preprocessed`, the labels are there
already.

```python
rows = []
for case in found.index:
    label = np.asarray(nib.load(f"labels/{case}.nii.gz").dataobj) > 0
    slices = pd.read_csv(f"results/{case}/strega/slices.csv")
    slices["reference"] = [bool(label[:, :, k].any()) for k in slices["slice"]]
    rows.append(slices)
slices = pd.concat(rows)
print(pd.crosstab(slices["reference"], slices["anomaly"]))
```

For a ROC curve use `highest_value` per slice or per volume, with the reference above.
