# Python

## The `strega` command

Preparation, calibration and reports come from [MIRTO](https://github.com/soumickmj/MIRTO), which installs the same `strega` command as
the container:

```bash
git clone https://github.com/soumickmj/MIRTO.git && cd MIRTO
uv venv --python 3.12 && . .venv/bin/activate
uv pip install ".[models]"
```

[uv](https://docs.astral.sh/uv/getting-started/installation/) is the recommended package manager. With another one, replace the two `uv`
lines:

```bash
# pip
python3 -m venv .venv && . .venv/bin/activate
pip install ".[models]"

# conda
conda create -n strega python=3.12
conda activate strega
pip install ".[models]"

# Poetry
poetry install --extras models
eval "$(poetry env activate)"
```

Then get the network code and name the folder of FSL:

```bash
mirto upstream fetch --method strega
export FSLDIR=/path/to/fsl
strega --help
```

The [trained network](container.md#the-network-inside) is a download of its own:

```bash
mirto weights fetch --method strega
```

After this, `strega infer` and `strega finetune` use it by default, as in the container.

## Scripts for other contrasts

The scripts of the [StRegA repository](https://github.com/soumickmj/StRegA) work on FSL FAST segmentations of any contrast.

```bash
git clone https://github.com/soumickmj/StRegA.git && cd StRegA
uv venv --python 3.12 && . .venv/bin/activate
uv pip install -r requirements.txt
```

With another package manager, replace the two `uv` lines:

```bash
# pip
python3 -m venv .venv && . .venv/bin/activate
pip install -r requirements.txt

# conda
conda create -n strega-scripts python=3.12
conda activate strega-scripts
pip install -r requirements.txt

# Poetry
poetry init --no-interaction --python ">=3.12,<3.13"
eval "$(poetry env activate)"
pip install -r requirements.txt
```

**Prepare.** Skull-strip and segment each scan:

```bash
bet scan.nii.gz brain.nii.gz
fast -t 1 -n 3 -o brain brain.nii.gz        # -t: 1 for T1, 2 for T2, 3 for PD; writes brain_seg.nii.gz
```

**Inference.**

```bash
python inference.py --input brain_seg.nii.gz --output results                                    # network from Hugging Face
python inference.py --input brain_seg.nii.gz --output results --checkpoint checkpoint.pth.tar    # your own network
```

`--input` also takes a folder of NIfTI files or an HDF5 file. For each scan the script writes `*_anomaly_mask.nii.gz`,
`*_diff_map.nii.gz` and `*_reconstruction.nii.gz`.

**Test.** `evaluate.py` compares masks with reference segmentations, see [Test](test.md).

**Train.** [DEMO.md](https://github.com/soumickmj/StRegA/blob/HEAD/DEMO.md#training) holds a training script and the HDF5 format it
reads.

| File | Content |
| --- | --- |
| `ccevae.py`, `ae_bases.py` | The network |
| `ce_noise.py`, `helpers.py` | Masking for the context encoding, and the losses |
| `dataloaders/` | Data loaders for MOOD and IXI in HDF5 |
| `inference.py`, `evaluate.py` | Inference and evaluation |
| `Pipeline.ipynb` | The pipeline as a notebook |
