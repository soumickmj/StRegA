# Train

This page trains a network from the start. To continue from a trained one, see [fine-tune](fine-tune.md).

Put scans of healthy people into one folder, then:

```bash
strega train --data /data/healthy --output network
```

`--data` takes raw scans, or the output folder of [`strega preprocess`](data.md). The command

1. prepares the scans, if they are raw,
2. sets some scans aside for validation,
3. trains the network and keeps the weights with the lowest validation loss,
4. calibrates the network on the validation scans.

If training is interrupted, start the same command again: it continues after the last finished epoch.

## Settings

| Option | Meaning |
| --- | --- |
| `--epochs` | How often the network sees all slices |
| `--batch` | Slices per step. Lower it if the GPU memory is full |
| `--rate` | Learning rate. Lower it if the loss becomes unstable |
| `--context` | Weight of the context encoding against the plain autoencoder |
| `--beta` | Weight of the KL divergence |
| `--seed` | Seed of the split and of the random masks |

`strega train --help` shows the default values.

## Output

```text
network/
  model.safetensors     the weights
  strega.npz            calibration table
  thresholds.json       thresholds
  split.json            which case was used for training and which for validation
  last.pt               state of the training, to continue it
  prepared_scans/       the prepared scans, if --data held raw scans
```

[Inference](inference.md) needs `model.safetensors`, `strega.npz` and `thresholds.json`.

## Calibrate

Calibration turns the map into standard deviations from healthy tissue and sets the thresholds. `train` does it with the validation
scans. To repeat it with other healthy scans, or to calibrate a downloaded network:

```bash
strega calibrate --weights network --data /data/more_healthy
```

All steps for your own dataset: [Thresholds and calibration](thresholds.md#calibrate-on-your-dataset).
