# Fine-tune

Fine-tuning continues the training of a network on healthy scans of your own, for example from another scanner.

```bash
strega finetune --data /data/healthy --output finetuned
```

`--data` takes raw scans, or the output folder of [`strega preprocess`](data.md). The command prepares the scans, sets some aside for
validation, trains, and calibrates the new network.

## All weights or LoRA

| | Command | What is trained |
| --- | --- | --- |
| All weights | `strega finetune ...` | Every weight of the network |
| LoRA | `strega finetune ... --lora` | A small addition of low rank to each layer. The weights themselves stay fixed |

`--lora` can be followed by the rank: a higher rank gives the addition more freedom. At the end the addition is added to the weights, so the
network is stored and used like any other. LoRA is described in [Hu et al.](https://arxiv.org/abs/2106.09685)

## The network to start from

Fine-tuning starts from the [network that comes along](container.md#the-network-inside). To start from another one, name its folder:

```bash
strega finetune --weights network --data /data/healthy --output finetuned
```

`--weights` takes a network you [trained](train.md), or a downloaded one:

```bash
hf download soumickmj/StRegA_cceVAE2D_Brain_MOOD_IXIT1_IXIT2_IXIPD --local-dir network
```

## Use it

```bash
strega infer --weights finetuned --input /data/scan.nii.gz --output results
```

The [settings](train.md#settings) and the [output](train.md#output) are those of `strega train`. If fine-tuning is interrupted, start the same command
again: it continues after the last finished epoch.
