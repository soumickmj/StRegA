# Requirements

## Computer

- Linux
- An NVIDIA GPU for training. Inference also runs on the CPU, more slowly
- Disk space for the prepared scans and the network

## Software

| | Container | Python |
| --- | --- | --- |
| Install yourself | [Apptainer](https://apptainer.org/) or Singularity | Python 3.11 or later, git, [FSL](https://fsl.fmrib.ox.ac.uk/), and a package manager: [uv](https://docs.astral.sh/uv/) (recommended), pip, conda or Poetry |
| Comes along | FSL, HD-BET, PyTorch, the StRegA code, a trained network | HD-BET, PyTorch, the StRegA code |
| Guide | [Container](container.md) | [Python](python.md) |

Training and fine-tuning need nothing beyond this.

## Data

| Step | Scans |
| --- | --- |
| Train, fine-tune | Healthy people |
| Calibrate | Other healthy people, not used for training |
| Inference | Any scans |
| Test | Scans with a reference segmentation |

The `strega` commands take T2-weighted scans of the whole head, as NIfTI files or as one folder per DICOM series. For other contrasts
use the [Python scripts](python.md#scripts-for-other-contrasts).

FSL is for non-commercial use.
