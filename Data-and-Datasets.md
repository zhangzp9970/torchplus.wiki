# Data and datasets

## DataZ

`torchplus.data.DataZ` stores a tensor or other data object, an optional label, and a dictionary of named properties.

```python
from torchplus.data import DataZ

item = DataZ(data=image_tensor, label=3)
item.set_properties("camera", "left")
item.save("dataset/class-3/image.dataz")

restored = DataZ()
restored.load("dataset/class-3/image.dataz")
```

Use `get_data()`, `get_label()`, and `get_properties(name)` to retrieve values. `FILE_EXTENSIONS` is `.dataz`. When distributed processing is active, `save()` writes only on the main process.

## DataZFolder

`torchplus.datasets.DataZFolder(root)` reads `.dataz` samples organized in class subdirectories. Its default loader reads `(data, label, properties)` from each file. Like torchvision `DatasetFolder`, indexing returns `((data, label, properties), class_index)`. Pass the usual `transform` and `target_transform` callables when needed.

```python
from torchplus.datasets import DataZFolder

dataset = DataZFolder("dataset")
(data, label, properties), class_index = dataset[0]
```

## Image folders

- `FlatFolder(root, transform=None, target_transform=None)` reads images directly inside one directory. It returns the transformed image without a class label.
- `PreProcessFolder(root, loader=ImageFolder, batch_size=128, num_workers=2, transform=None, target_transform=None)` loads an `ImageFolder` or `FlatFolder` into memory and returns a `TensorDataset`. With `ImageFolder`, items contain image and target tensors. With `FlatFolder`, items contain image tensors.

The folder preprocessor accepts the torchvision `ImageFolder` or TorchPlus `FlatFolder` loader.

## Kolektor Surface Defect datasets

`KSDD` and `KSDD2` are torchvision-style datasets. Set `root` to the dataset storage directory, `train=True` for training data, and `download=True` to download the archive if needed. Pass image transformations with `transform`.

```python
from torchplus.datasets import KSDD, KSDD2

ksdd = KSDD(root="data", train=True, download=True)
ksdd2_test = KSDD2(root="data", train=False, download=True)
```

`KSDD` also supports `fold` (default `3`) and `box` (default `False`) for the boxed dataset archive. The implementations apply their own basic image resizing, with grayscale conversion for KSDD.

## Batching

`torchplus.data.make_data_loader(dataset, batch_size, train, num_workers=4)` creates a PyTorch `DataLoader`. It shuffles training data in non-distributed mode, drops the last incomplete training batch, and uses a `DistributedSampler` when a distributed process group is initialized.
