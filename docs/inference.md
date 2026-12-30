# Inference

```bash
strega infer --input /data/scan.nii.gz --output results      # one scan
strega infer --input-folder /data/scans --output results     # a folder of scans
```

This runs the [trained network](container.md#the-network-inside) that comes along. For another network, add `--weights`:

```bash
strega infer --weights network --input /data/scan.nii.gz --output results
```

`--weights` takes the output folder of [`strega train`](train.md) or [`strega finetune`](fine-tune.md), the folder downloaded from Hugging Face,
or a checkpoint file.

Raw scans are prepared first. Add `--preprocessed` for scans that are skull-stripped and in SRI24 space.

## Options

| Option | Meaning |
| --- | --- |
| `--budget` | Threshold by the volume of healthy tissue that may lie above it. A smaller budget gives a smaller mask |
| `--threshold` | Your own threshold |
| `--min-volume` | Volume above which a scan is called anomalous |
| `--keep-names` | Name the results after the input files |
| `--device` | `cuda` or `cpu` |

`--budget` needs a [calibrated](train.md#calibrate) network. Without calibration, the map is the plain difference between the rebuilt and
the given tissue map, and `--threshold` sets the cut. [Thresholds and calibration](thresholds.md) shows how to find a threshold for your data.

## What you get

| You need | File |
| --- | --- |
| The segmentation | `results/case_001/strega/mask_native.nii.gz` |
| The anomaly map | `results/case_001/strega/map_native.nii.gz` |
| True or false per slice | `results/case_001/strega/slices.csv` |
| True or false per volume | `results/summary.csv`, column `anomaly` |
| Pictures and values on one page | `results/case_001/report.html` |

[Results](results.md) explains each file.
