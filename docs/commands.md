# Commands

`strega <command> --help` prints the options with their default values. Without a command, `strega` opens the menu.

| Command | Does |
| --- | --- |
| [`preprocess`](#preprocess) | Skull stripping, registration to SRI24, tissue map |
| [`train`](#train) | Train on scans of healthy people, then calibrate |
| [`calibrate`](#calibrate) | Set the thresholds of a trained network |
| [`infer`](#infer) | Run a trained network on scans |
| `licences` | Licences and how to cite |

## preprocess

| Option | Meaning |
| --- | --- |
| `--input` | One scan: a NIfTI file, or the folder of one DICOM series |
| `--input-folder` | A folder of scans, in place of `--input` |
| `--output` | New folder for the prepared scans |
| `--preprocessed` | The scans are skull-stripped and in SRI24 space |
| `--keep-names` | Name the results after the input files |
| `--force` | Go on although a scan failed a check |
| `--device` | `auto`, `cuda` or `cpu` |

## train

| Option | Meaning |
| --- | --- |
| `--data` | Folder of scans, or the output folder of `strega preprocess` |
| `--output` | Folder for the network |
| `--preprocessed` | The scans are skull-stripped and in SRI24 space |
| `--epochs` | Number of epochs |
| `--batch` | Slices per step |
| `--rate` | Learning rate |
| `--context` | Weight of the context encoding |
| `--beta` | Weight of the KL divergence |
| `--seed` | Seed of the random numbers |
| `--device` | `auto`, `cuda` or `cpu` |

## calibrate

| Option | Meaning |
| --- | --- |
| `--weights` | Folder of the network. The calibration is written into it |
| `--data` | Folder of scans, or the output folder of `strega preprocess` |
| `--preprocessed` | The scans are skull-stripped and in SRI24 space |
| `--device` | `auto`, `cuda` or `cpu` |

## infer

| Option | Meaning |
| --- | --- |
| `--weights` | Folder of the network, or a checkpoint file |
| `--input` | One scan: a NIfTI file, or the folder of one DICOM series |
| `--input-folder` | A folder of scans, in place of `--input` |
| `--output` | New folder for the results |
| `--preprocessed` | The scans are skull-stripped and in SRI24 space |
| `--budget` | Threshold by the volume of healthy tissue that may lie above it |
| `--threshold` | Your own threshold, in place of `--budget` |
| `--min-volume` | Volume above which a scan is called anomalous |
| `--keep-names` | Name the results after the input files |
| `--force` | Go on although a scan failed a check |
| `--device` | `auto`, `cuda` or `cpu` |
