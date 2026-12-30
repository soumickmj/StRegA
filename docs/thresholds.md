# Thresholds and calibration

The threshold decides which voxels of the anomaly map become the mask. The network in the container comes with thresholds made on annotated
validation scans. For a new scanner or sequence, look at the masks of a few scans, and set a threshold of your own if they do not fit.

| You have | Do this |
| --- | --- |
| A few scans | Compare the values of `--budget`, or [try a threshold](#try-a-threshold) |
| Annotated scans | [Choose a threshold from annotations](#choose-a-threshold-from-annotations) |
| Scans in which nothing should be found | [Calibrate](#calibrate-on-your-dataset) |

## Try a threshold

`strega infer --threshold` takes any value in the unit of the map. To try values without a new run, cut the map yourself:

```python
import nibabel as nib
import numpy as np

threshold = 2.6
image = nib.load("results/case_001/strega/map_native.nii.gz")
mask = np.asarray(image.dataobj) > threshold
nib.save(nib.Nifti1Image(mask.astype(np.uint8), image.affine), "mask.nii.gz")
```

## Choose a threshold from annotations

Put the scans in `scans/` and the annotations in `labels/`, with the same file names and on the same grid. Run the network:

```bash
strega infer --input-folder scans --output results --keep-names
```

Then find the threshold with the highest mean Dice:

```python
from pathlib import Path

import nibabel as nib
import numpy as np

cuts = np.arange(0.5, 8, 0.05)
dice = []
for file in sorted(Path("results").glob("*/strega/map_native.nii.gz")):
    score = np.asarray(nib.load(file).dataobj)
    label = np.asarray(nib.load(f"labels/{file.parts[-3]}.nii.gz").dataobj) > 0
    if label.any():
        dice.append([2 * (label & (score > c)).sum() / (label.sum() + (score > c).sum()) for c in cuts])

print(f"--threshold {cuts[np.argmax(np.mean(dice, 0))]:.2f}")
```

Use this value for the other scans of the dataset, and test on scans that were not used to choose it.

## Calibrate on your dataset

1. Collect scans in which nothing should be found, from the scanner and sequence of your dataset. All tissue in them is counted as normal.
   The more scans, the steadier the thresholds.
2. Copy the network out of the container, into a folder you can write to:

    ```bash
    apptainer exec --bind $PWD:/work --pwd /work strega.sif cp -r /opt/mirto/weights/strega network
    chmod -R u+w network
    ```

    The output folder of `strega train` or `strega finetune` can be used as it is.

3. Calibrate:

    ```bash
    strega calibrate --weights network --data calibration_scans
    ```

    This writes `strega.npz` and `thresholds.json` into `network`.

4. Use the folder:

    ```bash
    strega infer --weights network --input scan.nii.gz --output results
    ```

`--budget` now refers to your calibration scans. Without `--weights`, the thresholds of the container are used again.
