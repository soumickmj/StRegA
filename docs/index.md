# StRegA

**S**egmen**t**ation **Reg**ularised **A**nomaly: unsupervised anomaly segmentation in brain MRI with a compact context-encoding
variational autoencoder. The network is trained on healthy brains only. For each scan it gives an anomaly map, a segmentation, and
true or false per slice and per volume.

Paper: [Computers in Biology and Medicine](https://doi.org/10.1016/j.compbiomed.2022.106093),
[arXiv](https://arxiv.org/abs/2201.13271). Code: [GitHub](https://github.com/soumickmj/StRegA). Container:
[Hugging Face](https://huggingface.co/soumickmj/StRegA-containers). [Trained networks](container.md#the-network-inside).

Research use only.

## How it works

1. **Preparation.** The scan is skull-stripped and registered to the SRI24 atlas.
2. **Tissue map.** FSL FAST splits the brain into fluid, grey matter and white matter. The network sees this map, not the image.
3. **Reconstruction.** The network rebuilds every axial slice. It has learnt healthy anatomy only, so it rebuilds a lesion as healthy
   tissue.
4. **Anomaly map.** The map holds the places where the rebuilt slice exceeds the input.
5. **Result.** The map is calibrated, cut at a threshold and moved back to the original scan.

During training, parts of every slice are masked and have to be filled in (*context encoding*), next to the usual reconstruction and
the KL divergence.

## Good to know

- **Contrast.** The network in the container was studied on T2-weighted scans. You are welcome to try other contrasts, and we would like to
  hear about the results in an [issue](https://github.com/soumickmj/StRegA/issues). [Calibrate](thresholds.md#calibrate-on-your-dataset) the
  network for the new contrast first.
- **Slices.** From our experiments so far, we recommend thin slices.
- **Preparation.** Look at the pictures in `report.html` to see that the brain is cut out well and lies the right way round.
- **Method.** The rebuilt tissue maps can be over-smooth, small lesions can be missed, and the result depends on the tissue map of FSL FAST.
- **CPU and GPU.** They draw different random numbers from the same seed, so the maps can differ. Use the same kind of device for all scans
  that you compare.

## Manual

| You want to | Go to |
| --- | --- |
| See what you need | [Requirements](requirements.md) |
| Get the container, or install in Python | [Container](container.md), [Python](python.md) |
| Prepare scans | [Prepare data](data.md) |
| Train on your own healthy scans | [Train](train.md) |
| Continue from a trained network, with all weights or LoRA | [Fine-tune](fine-tune.md) |
| Run a network on scans | [Inference](inference.md) |
| Read the output | [Results](results.md) |
| Choose a threshold, or calibrate on your dataset | [Thresholds and calibration](thresholds.md) |
| Compare with labels | [Test](test.md) |
| Look up an option | [Commands](commands.md) |

## The whole route

```bash
strega infer --input scan.nii.gz --output results                          # run the network that comes along

strega preprocess --input-folder healthy --output prepared                 # skull stripping, registration, tissue maps
strega finetune --data prepared --output network                           # fine-tune (or: strega train), then calibrate
strega infer --weights network --input scan.nii.gz --output results_mine   # run your own network
```

In the container, write the part after `strega` at the end of the [start line](container.md#start-it).
