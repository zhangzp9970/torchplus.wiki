# Installation and quick start

## Requirements

The package metadata requires Python 3.8 or newer. Install PyTorch and torchvision separately using the command recommended for your operating system, accelerator, and Python version on the [official PyTorch installation page](https://pytorch.org/get-started/locally/).

## Install TorchPlus

```bash
python -m pip install tplus
```

The distribution name is `tplus`, while its Python import name is `torchplus`.

## Create a DataZ sample

```python
import torch
from torchplus.data import DataZ

sample = DataZ(data=torch.rand(3, 224, 224), label=1)
sample.set_properties("source", "camera-1")
sample.save("samples/example.dataz")

loaded = DataZ()
loaded.load("samples/example.dataz")
print(loaded.get_data().shape)
print(loaded.get_label())
print(loaded.get_properties("source"))
```

`DataZ.save` writes a PyTorch-serialized object with the `.dataz` extension. Use files you trust when loading serialized data.

## Start a training run

```python
from torchplus.init import Init

run = Init(seed=42, log_root_dir="runs", tensorboard=True)
device = run.get_device()
writer = run.get_writer()

# Train your model and optionally call writer.add_scalar(...).
run.cleanup()
```

`Init` seeds Python, NumPy, and PyTorch, chooses CUDA, Apple MPS, or CPU, and can create a run directory and TensorBoard writer. `get_writer()` returns `None` when TensorBoard is disabled. With distributed execution, `Init` initializes a process group using NCCL and expects a CUDA environment.

## Next

- [Data and datasets](Data-and-Datasets)
- [Training utilities](Training-Utilities)
- [API reference](API-Reference)
