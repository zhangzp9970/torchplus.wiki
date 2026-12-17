# Training utilities

## Run initialization

`torchplus.init.Init` accepts `seed`, `log_root_dir=None`, `sep=False`, `backup_filename=None`, `tensorboard=False`, `comment=""`, and `deterministic=False`.

```python
from torchplus.init import Init

run = Init(
    seed=123,
    log_root_dir="runs",
    tensorboard=True,
    comment="baseline",
)
print(run.get_device())
print(run.get_log_dir())
run.cleanup()
```

When `sep=True`, `get_log_dir()` returns `[log_dir, model_dir]`; otherwise it returns the log directory. TensorBoard is enabled with `tensorboard=True`. `backup_filename` copies that file into the run directory on the main process. `cleanup()` closes the writer and destroys an initialized distributed process group.

In distributed mode, `Init` detects the `RANK` environment variable and initializes PyTorch distributed with the NCCL backend. The process must have CUDA available. For deterministic CUDA algorithms, set `deterministic=True`.

## Distributed helpers

`torchplus.distributed` exposes `is_distributed()`, `is_main_process()`, `get_rank()`, `get_world_size()`, and `get_local_rank()`. `FederatedAverage(model_list)` averages corresponding parameters across the supplied models and returns the model list.

## Accuracy

`ClassificationAccuracy(class_number)` accumulates class-level counts and correct predictions:

```python
from torchplus.utils import ClassificationAccuracy

metric = ClassificationAccuracy(class_number=10)
metric.accumulate(labels, predictions)
print(metric.get())
print(metric.get(per_class=True))
```

`get(per_class=True, isdict=True)` returns a mapping from class index strings to values. `BaseAccuracy` can accumulate arbitrary per-item values using `accumulate(label, value)`.

## Utilities

`torchplus.utils` also provides `class_split`, `save_excel`, `save_csv`, `save_image2`, `hash_code`, `MMD`, `dist_print`, `tqdm`, `progress_bar`, and `tboard_add_scalar`. See the [API reference](API-Reference) for brief descriptions.
