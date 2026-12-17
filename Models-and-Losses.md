# Models and losses

## Feature extractors

TorchPlus provides ResNet and VGG feature-extractor wrappers in `torchplus.models`. The factory functions accept torchvision weights and a `progress` flag.

```python
from torchplus.models import resnet50fe, vgg16fe

resnet_features = resnet50fe(weights=None)
vgg_features = vgg16fe(weights=None)
```

Available ResNet factories are `resnet18fe`, `resnet34fe`, `resnet50fe`, `resnet101fe`, and `resnet152fe`. Available VGG factories are `vgg11fe`, `vgg13fe`, `vgg16fe`, and `vgg19fe`. Pass the corresponding torchvision weights enum to load pretrained weights. The feature extractors return flattened feature vectors after global pooling for ResNet, and the VGG feature stack output for VGG.

`torchplus.models` also includes `build_model(model, train, device)`, `save_model(model, fp)`, `load_model(...)`, and `model_size(model)` for model setup, persistence, and size inspection.

## Loss functions

### Weighted mean squared error

`MSEWithWeightLoss(weight=None, reduction="mean")` applies an elementwise weight to squared errors. The functional form is `torchplus.nn.functional.mse_with_weight_loss(input, target, weight, reduction="mean")`.

### Pixel loss

`PixelLoss(threshold=0.0, reduction="mean")` compares values after rounding inputs to the 0–255 scale. `reduction="none"` returns an elementwise match mask, `"sum"` returns the number of matching elements, and `"mean"` returns the fraction of non-matching elements.

### Power amplification

`PowerAmplification(in_features, alpha=None, device=None, dtype=None)` is available from `torchplus.nn`. It learns an exponent parameter and applies elementwise exponentiation. The class implements the method associated with [Analysis and Utilization of Hidden Information in Model Inversion Attacks](https://doi.org/10.1109/TIFS.2023.3295942). Refer to the constructor in the installed version for its parameters.

## Crop transform

`torchplus.transforms.Crop(top, left, height, width)` wraps torchvision's functional crop operation as a callable transform.
