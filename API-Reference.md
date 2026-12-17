# API reference

The following symbols are exported by the package modules. For exact parameter types and defaults, see the linked source files.

## `torchplus.data`

- `DataZ(data=None, label=None)` — container with named properties, plus `save()` and `load()` methods.
- `FILE_EXTENSIONS` — `.dataz` file suffix.
- `make_data_loader(dataset, batch_size, train, num_workers=4)` — create a PyTorch data loader, using distributed sampling when active.

## `torchplus.datasets`

- `FlatFolder(root, transform=None, target_transform=None)` — unlabeled images stored directly in one folder.
- `PreProcessFolder(root, ...)` — preload an `ImageFolder` or `FlatFolder` into tensors.
- `DataZFolder(root, ...)` — class-folder dataset for `.dataz` files.
- `KSDD(root, train=True, fold=3, transform=None, target_transform=None, download=False, box=False)`.
- `KSDD2(root, train=True, transform=None, target_transform=None, download=False)`.

## `torchplus.init`

- `Init(seed, log_root_dir=None, sep=False, backup_filename=None, tensorboard=False, comment="", deterministic=False)` — initialize seeds, device selection, optional run directories, TensorBoard, backup, and distributed execution.

## `torchplus.distributed`

- `FederatedAverage(model_list)` — average corresponding model parameters.
- `is_distributed()`, `is_main_process()`, `get_rank()`, `get_world_size()`, `get_local_rank()` — query distributed process state.

## `torchplus.nn`

- `MSEWithWeightLoss(weight=None, reduction="mean")`.
- `PixelLoss(threshold=0.0, reduction="mean")`.
- `PowerAmplification(...)`.
- `torchplus.nn.functional.mse_with_weight_loss(input, target, weight, reduction="mean")`.
- `torchplus.nn.functional.pixel_loss(input, target, threshold=0.0, reduction="mean")`.

## `torchplus.models`

- Feature extractors: `ResNetFE`, `VGGFE`.
- Factories: `resnet18fe`, `resnet34fe`, `resnet50fe`, `resnet101fe`, `resnet152fe`, `vgg11fe`, `vgg13fe`, `vgg16fe`, `vgg19fe`.
- Model helpers: `build_model`, `save_model`, `load_model`, `model_size`.
- Feature dimension constants: `ResNet18FE_Dim`, `ResNet34FE_Dim`, `ResNet50FE_Dim`, `ResNet101FE_Dim`, `ResNet152FE_Dim`, `VGGFE_Dim`.

## `torchplus.transforms`

- `Crop(top, left, height, width)` — torchvision-compatible crop transform.

## `torchplus.utils`

- Accuracy: `BaseAccuracy`, `ClassificationAccuracy`.
- Data and I/O: `class_split`, `save_excel`, `save_csv`, `save_image2`, `hash_code`.
- Metrics and progress: `MMD`, `dist_print`, `tqdm`, `progress_bar`, `tboard_add_scalar`.
