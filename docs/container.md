# Container

One file with the complete pipeline: FSL, HD-BET, PyTorch, the StRegA code and a trained network. After the download it works without internet.

It is on Hugging Face:
[huggingface.co/soumickmj/StRegA-containers](https://huggingface.co/soumickmj/StRegA-containers).

## Get it

```bash
apptainer pull strega.sif https://huggingface.co/soumickmj/StRegA-containers/resolve/main/strega-0.3.0.sif
```

`singularity` works in place of `apptainer` everywhere.

## Start it

```bash
apptainer run --nv --bind /path/to/data:/data:ro --bind $PWD:/work --pwd /work strega.sif
```

- `/path/to/data` is your folder of scans. Inside the container it is called `/data`.
- Results go to the folder you start from, which is called `/work` inside.
- `--nv` gives the container access to the NVIDIA GPU. Leave it out on a computer without one.

This opens a menu:

```text
  1  Run StRegA on scans
  2  Fine-tune on scans of healthy people
  3  Train from the start on scans of healthy people
  4  Calibrate a trained network on other healthy people
  5  Only prepare scans
  6  Licences and how to cite
```

## Give a command

Write a command at the end of the start line, in place of the menu:

```bash
apptainer run --nv --bind /path/to/data:/data:ro --bind $PWD:/work --pwd /work strega.sif \
    infer --input /data/scan.nii.gz --output results
```

The other pages show commands as `strega infer ...`. In the container, leave the word `strega` out. A short name for the start line
saves typing:

```bash
strega() { apptainer run --nv --bind /path/to/data:/data:ro --bind $PWD:/work --pwd /work strega.sif "$@"; }
strega infer --input /data/scan.nii.gz --output results
```

## The network inside

The container holds the StRegA network of the [MIRTO paper](https://arxiv.org/abs/2610.02136). It was trained on healthy brains from MOOD (T1) and
IXI (T1 and T2), and is calibrated for T2-weighted scans. Orientation of the T2 training volumes: `LAS` (the array axes point to left,
anterior and superior). On Hugging Face it is
[soumickmj/MIRTO-StRegA](https://huggingface.co/soumickmj/MIRTO-StRegA).

Another network, trained on MOOD (T1) and IXI (T1, T2 and PD), is at
[StRegA_cceVAE2D_Brain](https://huggingface.co/soumickmj/StRegA_cceVAE2D_Brain_MOOD_IXIT1_IXIT2_IXIPD). Download it and name its folder with `--weights`, see
[fine-tune](fine-tune.md#the-network-to-start-from).

## Train and fine-tune

Everything for training is in the container, and so is the trained network:

```bash
strega finetune --data /data/healthy --output network                 # continue the training of all weights
strega finetune --data /data/healthy --output network_lora --lora     # LoRA
strega train --data /data/healthy --output network_new                # start from the beginning
```

See [fine-tune](fine-tune.md) and [train](train.md).

## Build it yourself

You need Apptainer or Singularity, [uv](https://docs.astral.sh/uv/), and a copy of the MIRTO repository with the HD-BET weights in
`weights/hdbet/` and the network in `weights/mirto/strega/` (`mirto weights fetch --method strega --folder weights/mirto`).

```bash
git clone https://github.com/soumickmj/MIRTO
container/build.sh MIRTO        # writes the image into MIRTO/dist
```

`SIF_BUILD_FLAGS=--fakeroot` in front of the command builds without root rights.

## Licences

`strega licences` lists the licences of all parts. The FSL source code is in the image at `/opt/fsl/src`, its licence in
`/opt/fsl/LICENCE.FSL`.
