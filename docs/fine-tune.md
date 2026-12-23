# Fine-tune

Fine-tuning continues the training of an existing network on healthy scans of your own, for example from another scanner.

## 1. Get the network

Use a network you [trained](train.md), or the one trained on MOOD and IXI:

```bash
hf download soumickmj/StRegA_cceVAE2D_Brain_MOOD_IXIT1_IXIT2_IXIPD --local-dir network
```

In the container, `hf` is [included](container.md#trained-network).

## 2. Make the start file

Save this as `start.py`. It writes the weights in the format from which `strega train` continues.

```python
import sys
from pathlib import Path

import torch
from safetensors.torch import load_file

old, new, rate = Path(sys.argv[1]), Path(sys.argv[2]), float(sys.argv[3])
new.mkdir(parents=True)
state = {k.removeprefix("model."): v for k, v in load_file(old / "model.safetensors").items()}
optimiser = torch.optim.Adam(state.values(), lr=rate).state_dict()
scaler = torch.amp.GradScaler("cuda", enabled=torch.cuda.is_available()).state_dict()
torch.save(dict(model=state, optimiser=optimiser, scaler=scaler, best=float("inf"), epoch=-1), new / "last.pt")
```

Run it with the old network, a new folder and the learning rate. Choose a lower rate than for training from the start.

```bash
apptainer exec --nv --bind $PWD:/work --pwd /work strega.sif python start.py network finetuned 1e-5    # container
python start.py network finetuned 1e-5                                                                 # Python
```

## 3. Continue the training

```bash
strega train --data /data/healthy --output finetuned
```

The learning rate comes from the start file. All other [settings](train.md#settings) are given as usual.

The fine-tuned network is calibrated at the end. Use it like any other: `strega infer --weights finetuned ...`.
