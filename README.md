# onnx2pytorch - ONNX to PyTorch converter

![PyPI - License](https://img.shields.io/pypi/l/onnx2pytorch?color)
[![Lint and Test](https://github.com/Talmaj/onnx2pytorch/actions/workflows/lint_and_test.yml/badge.svg?branch=master)](https://github.com/Talmaj/onnx2pytorch/actions/workflows/lint_and_test.yml)
[![Downloads](https://pepy.tech/badge/onnx2pytorch)](https://pepy.tech/project/onnx2pytorch)
![PyPI](https://img.shields.io/pypi/v/onnx2pytorch)

A mature, maintained converter from ONNX to PyTorch, on PyPI since 2021. It supports the full ONNX operator set: all 203 default-domain operators in ONNX 1.23.2 have an explicit converter ([checklist](ONNX_OPERATOR_CHECKLIST.md)), each tested against onnxruntime. Not affiliated with [onnx2torch](https://github.com/ENOT-AutoDL/onnx2torch).

## Installation
```pip install onnx2pytorch```

## Usage
```
import onnx
from onnx2pytorch import ConvertModel

onnx_model = onnx.load(path_to_onnx_model)
pytorch_model = ConvertModel(onnx_model)
```

### Custom operators
Operators without a built-in converter raise `NotImplementedError`. Custom-domain operators
and operators from newer ONNX releases can be added with `custom_ops`, without changing the library.
Keys are an `op_type` (matching any domain) or a `(domain, op_type)` tuple. Values are factories
that receive the `onnx.NodeProto` and return an `nn.Module` or callable. The converted model calls
it with the node's inputs in ONNX order. It returns one value, or a tuple with one value per output
if the node has several.
```
import torch
from onnx2pytorch import ConvertModel
from onnx2pytorch.convert.attribute import extract_attributes

pytorch_model = ConvertModel(
    onnx_model,
    custom_ops={
        ("com.example", "FancyOp"): lambda node: FancyOp(),
        "LeakyRelu": lambda node: torch.nn.LeakyReLU(**extract_attributes(node)),
    },
)
```
A key that matches an operator with a built-in converter (`LeakyRelu` above) replaces it and warns.
Pass `debug=True` as well to check a custom operator against onnxruntime (see [Debugging](#debugging)).
This only works for operators onnxruntime can run.

Only pass converters you trust. The model file selects which of them run.

## Operator coverage
[ONNX_OPERATOR_CHECKLIST.md](ONNX_OPERATOR_CHECKLIST.md) lists every `ai.onnx` operator the
converter implements, along with the ones that are only partially supported. Operators and
attributes that cannot be expressed in PyTorch raise rather than returning a wrong tensor.

Each operator is tested differentially against onnxruntime, falling back to onnx's
`ReferenceEvaluator`, at every schema revision it exists in; see
`tests/onnx2pytorch/opset_matrix.py`. Combinations that neither runtime can run are reported at
the end of a test run, since the converter's behaviour for those is unverified.

Currently supported and tested models from [onnx_zoo](https://github.com/onnx/models):
- [MobileNet](https://github.com/onnx/models/tree/master/vision/classification/mobilenet)
- [ResNet](https://github.com/onnx/models/tree/master/vision/classification/resnet)
- [ShuffleNet_V2](https://github.com/onnx/models/tree/master/vision/classification/shufflenet)
- [BERT-Squad](https://github.com/onnx/models/tree/master/text/machine_comprehension/bert-squad)
- [EfficientNet-Lite4](https://github.com/onnx/models/tree/master/vision/classification/efficientnet-lite4)
- [Fast Neural Style Transfer](https://github.com/onnx/models/tree/master/vision/style_transfer/fast_neural_style)
- [Super Resolution](https://github.com/onnx/models/tree/master/vision/super_resolution/sub_pixel_cnn_2016)
- [YOLOv4](https://github.com/onnx/models/tree/master/vision/object_detection_segmentation/yolov4)
  (Not exactly the same, nearest neighbour interpolation in PyTorch differs)
- [U-net](https://pytorch.org/hub/mateuszbuda_brain-segmentation-pytorch_unet/)
  (Converted from PyTorch to ONNX and then back)

## Limitations
Known current version limitations are:
- `batch_size > 1` is now supported by default.   
BatchNorm layers use inference mode (running statistics), which is correct for ONNX models  
exported for inference.
- Fine tuning and training of converted models was not tested yet, only inference.

## Development
### Dependency installation
```pip install -r requirements.txt```

From onnxruntime>=1.5.0 you need to add the 
following to your .bashrc or .zshrc if you are running OSx:
```export KMP_DUPLICATE_LIB_OK=True```

### Code formatting
The Uncompromising Code Formatter: [Black](https://github.com/psf/black)  
```black {source_file_or_directory}```  

Install it into pre-commit hook to always commit nicely formatted code:  
```pre-commit install```

### Testing
[Pytest](https://docs.pytest.org/en/latest/) and [tox](https://tox.readthedocs.io/en/latest/).  
```tox```
#### Test fixtures
To test the complete conversion of an onnx model download pre-trained models: 
```./download_fixtures.sh```  
Use flag `--all` to download more models.
Add any custom models to `./fixtures` folder to test their conversion.

### Debugging
Set `ConvertModel(..., debug=True)` to compare each converted
activation from PyTorch with the activation from onnxruntime.  
This helps identify where in the graph the activations start to differ,
and checks that operators passed through `custom_ops` produce the right output.
