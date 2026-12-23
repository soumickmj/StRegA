# Results

```text
results/
  summary.csv             one row per scan
  case_key.csv            which case is which input file
  case_001/
    report.html           pictures and values on one page
    preprocessing/        prepared T2, brain mask, tissue map, checks
    strega/
      map_native.nii.gz   anomaly map on your scan
      map_sri24.nii.gz    anomaly map in SRI24 space
      mask_native.nii.gz  segmentation on your scan
      slices.csv          one row per axial slice
      result.json         record of the run
```

## Anomaly map

The higher the value, the more unusual the voxel. With a calibrated network the values are standard deviations from healthy tissue;
otherwise they are the difference between the rebuilt and the given tissue map.

## Segmentation

`mask_native.nii.gz` marks the voxels whose map value is above the threshold.

## True or false per slice

`slices.csv` has one row for each axial slice that holds brain.

| Column | Meaning |
| --- | --- |
| `slice` | Index of the slice in `map_sri24.nii.gz` |
| `anomaly` | `true` or `false` |
| `highest_value` | Highest map value in the slice |
| `area_above_threshold_cm2` | Segmented area |
| `area_limit_cm2` | The slice is `true` if its segmented area is larger than this |
| `analysed_area_cm2` | Brain area of the slice |

## True or false per volume

`summary.csv` has one row for each scan.

| Column | Meaning |
| --- | --- |
| `anomaly` | `true` or `false` |
| `slices_anomalous`, `slices_analysed` | Number of `true` slices, and of all slices with brain |
| `volume_sri24_cm3` | Segmented volume in SRI24 space. The answer is based on it |
| `volume_limit_cm3` | The volume is `true` if the segmented volume is larger than this |
| `volume_above_threshold_cm3` | Segmented volume on your scan |
| `threshold`, `highest_value` | Threshold used, and highest value of the map |

The limit is the budget, or `--min-volume` if you give it. It is shared out over the slices in proportion to their brain area.

## In Python

```python
import nibabel as nib
import numpy as np
import pandas as pd

mask = np.asarray(nib.load("results/case_001/strega/mask_native.nii.gz").dataobj) > 0
volumes = pd.read_csv("results/summary.csv")[["case", "anomaly"]]
slices = pd.read_csv("results/case_001/strega/slices.csv")[["slice", "anomaly", "highest_value"]]
```
