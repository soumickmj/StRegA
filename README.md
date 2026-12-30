# **S**egmen**t**ation **Reg**ularised **A**nomaly (StRegA)

Official code of the paper "StRegA: Unsupervised Anomaly Detection in Brain MRIs using a Compact Context-encoding Variational Autoencoder" (https://doi.org/10.1016/j.compbiomed.2022.106093 and https://arxiv.org/abs/2201.13271).

This was first presented at ISMRM-ESMRMB 2022, London.
Abstract available on RG: https://www.researchgate.net/publication/358357400_StRegA_Unsupervised_Anomaly_Detection_in_Brain_MRIs_using_Compact_Context-encoding_Variational_Autoencoder

The name "StRegA" is inspired by the name of the Italian herb liquore with saffron - Strega (following the tradition of namming MR-related products with name of alchoholic drinks or liquores.

## Demo & Documentation

📖 **See [DEMO.md](DEMO.md) for comprehensive training and inference instructions**, including:
- Complete training workflow with all parameters
- Testing with locally trained models
- Testing with HuggingFace pre-trained model
- Paper experiment configurations
- Evaluation metrics

### Quick Start - Installation

There are two ways: the [container](#container), which needs no installation, or Python:

```bash
git clone https://github.com/soumickmj/StRegA.git && cd StRegA
uv venv --python 3.12 && . .venv/bin/activate      # uv: https://docs.astral.sh/uv/
uv pip install -r requirements.txt
```

The same with pip, conda or Poetry: [docs/python.md](docs/python.md#scripts-for-other-contrasts).

### Quick Start - Inference

The input is the segmentation that FSL FAST makes from a skull-stripped scan ([how to make it](docs/python.md#scripts-for-other-contrasts)).

```bash
# Using HuggingFace pre-trained model
python inference.py --input /path/to/brain_seg.nii.gz --output /path/to/results/

# Using local checkpoint
python inference.py --input /path/to/brain_seg.nii.gz --output /path/to/results/ \
                    --checkpoint /path/to/model.pth.tar
```

### Quick Start - Evaluation

```bash
python evaluate.py --predictions /path/to/predictions/ --ground_truth /path/to/gt/ \
                   --output results.csv --verbose
```

## Container

An Apptainer/Singularity image with the complete pipeline (FSL, HD-BET, the StRegA code) and the StRegA network of the [MIRTO paper](https://arxiv.org/abs/2610.02136), trained on MOOD (T1) and IXI (T1 and T2). It runs StRegA on T2-weighted scans, fine-tunes the network (all weights, or LoRA) and trains new ones, without installing anything else. For each scan it gives an anomaly map, a segmentation, and true or false per slice and per volume. It has a menu. Research use only, non-commercial (contains FSL).

```bash
apptainer pull https://huggingface.co/soumickmj/StRegA-containers/resolve/main/strega-0.3.0.sif

# a short name for the start line; /path/to/my/scans is called /data inside
strega() { apptainer run --nv --bind /path/to/my/scans:/data:ro --bind $PWD:/work --pwd /work strega-0.3.0.sif "$@"; }

strega                                                                    # menu
strega infer --input /data/scan.nii.gz --output results                   # run the network
strega finetune --data /data/healthy --output my_network                  # fine-tune it on scans of healthy people
strega finetune --data /data/healthy --output my_network_lora --lora      # the same with LoRA
strega train --data /data/healthy --output my_network_new                 # train a new one
strega infer --weights my_network --input /data/scan.nii.gz --output results_mine
```

Manual: [requirements](docs/requirements.md), [container](docs/container.md), [Python](docs/python.md), [prepare data](docs/data.md), [train](docs/train.md), [fine-tune](docs/fine-tune.md), [inference](docs/inference.md), [results](docs/results.md), [test](docs/test.md), [commands](docs/commands.md).

## Information regarding this repo

### Code structure

- `DEMO.md` - Comprehensive documentation for training and inference
- `docs/` - Documentation of the method, the container and its results; the recipe of the container is in `container/`
- `inference.py` - Standalone inference script for anomaly detection
- `evaluate.py` - Evaluation script for computing metrics (Dice, F1, etc.)
- `engine.py` and `train.py` are used to train new models with a custom data loader expected to iterate over slices of FSL segmented data on the 2D model
- `ccevae.py` contains the model code and uses parts from `ae_bases.py`, `ce_noise.py` and `helpers.py`
- `Pipeline.ipynb` shows the entire StRegA pipeline including post-processing.
- The `dataloaders` folder has some examples of the dataloader that was used during training and validation

### Checkpoint

A "master" checkpoint was created (not part of the manuscript) by training on MOOD (T1) + IXI T1 + IXI T2 + IXI PD MRIs segmented with FSL. This can be found on Huggingface: [https://huggingface.co/soumickmj/StRegA_cceVAE2D_Brain_MOOD_IXIT1_IXIT2_IXIPD](https://huggingface.co/soumickmj/StRegA_cceVAE2D_Brain_MOOD_IXIT1_IXIT2_IXIPD). This checkpoint can directly be used (example provided in Pipeline.ipynb notebook) or can be saved as a checkpoint file to make it like a locally-trained model.
Here is an example:
```python
from transformers import AutoModel
modelHF = AutoModel.from_pretrained("soumickmj/StRegA_cceVAE2D_Brain_MOOD_IXIT1_IXIT2_IXIPD", trust_remote_code=True)
torch.save(modelHF.model, "/path/to/checkpoint/brain.ptrh")
```

## Contacts

Please feel free to contact me for any questions or feedback:

[soumick.chatterjee@ovgu.de](mailto:soumick.chatterjee@ovgu.de)

[contact@soumick.com](mailto:contact@soumick.com)

## Credits

If you like this repository, please click on Star!

If you use this approach in your research or use codes from this repository, please cite either or both of the following in your publications:

> [Soumick Chatterjee, Alessandro Sciarra, Max Dünnwald, Pavan Tummala, Shubham Kumar Agrawal, Aishwarya Jauhari, Aman Kalra, Steffen Oeltze-Jafra, Oliver Speck, Andreas Nürnberger: StRegA: Unsupervised Anomaly Detection in Brain MRIs using a Compact Context-encoding Variational Autoencoder (Computers in Biology and Medicine, Oct 2022)](https://doi.org/10.1016/j.compbiomed.2022.106093)

BibTeX entry:

```bibtex
@article{chatterjee2022strega,
  title={StRegA: Unsupervised Anomaly Detection in Brain MRIs using a Compact Context-encoding Variational Autoencoder},
  author={Chatterjee, Soumick and Sciarra, Alessandro and D{\"u}nnwald, Max and Tummala, Pavan and Agrawal, Shubham Kumar and Jauhari, Aishwarya and Kalra, Aman and Oeltze-Jafra, Steffen and Speck, Oliver and N{\"u}rnberger, Andreas},
  journal={Computers in Biology and Medicine},
  pages={106093},
  year={2022},
  publisher={Elsevier},
  doi={10.1016/j.compbiomed.2022.106093}
}
}
```

The complete manuscript is also on ArXiv:-
> [Soumick Chatterjee, Alessandro Sciarra, Max Dünnwald, Pavan Tummala, Shubham Kumar Agrawal, Aishwarya Jauhari, Aman Kalra, Steffen Oeltze-Jafra, Oliver Speck, Andreas Nürnberger: StRegA: Unsupervised Anomaly Detection in Brain MRIs using a Compact Context-encoding Variational Autoencoder (arXiv:2201.13271
, Jan 2022)](https://arxiv.org/abs/2201.13271)

The ISMRM-ESMRMB 2022 abstract:-

> [Soumick Chatterjee, Alessandro Sciarra, Max Dünnwald, Pavan Tummala, Shubham Kumar Agrawal, Aishwarya Jauhari, Aman Kalra, Steffen Oeltze-Jafra, Oliver Speck, Andreas Nürnberger: StRegA: Unsupervised Anomaly Detection in Brain MRIs using Compact Context-encoding Variational Autoencoder (ISMRM-ESMRMB 2022, May 2022)](https://www.researchgate.net/publication/358357668_Multi-scale_UNet_with_Self-Constructing_Graph_Latent_for_Deformable_Image_Registration)

BibTeX entry:


```bibtex
@inproceedings{mickISMRM22strega,
      author = {Chatterjee, Soumick and Sciarra, Alessandro and D{\"u}nnwald, Max and Tummala, Pavan and Agrawal, Shubham Kumar and Jauhari, Aishwarya and Kalra, Aman and Oeltze-Jafra, Steffen and Speck, Oliver and N{\"u}rnberger, Andreas},
      year = {2022},
      month = {05},
      pages = {0172},
      title = {StRegA: Unsupervised Anomaly Detection in Brain MRIs using Compact Context-encoding Variational Autoencoder},
      booktitle={ISMRM-ESMRMB 2022}
}
```
Thank you so much for your support.
