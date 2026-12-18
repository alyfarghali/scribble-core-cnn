# Scribble Core CNN

Train a compact PyTorch classifier for all 345 Google Quick, Draw! categories.
This standalone training repo leaves the eight-source FPGA project unchanged.

## Start here

Use Python 3.12. Run these commands from this folder.

```powershell
python -m pip install -r requirements.txt
python train.py check
python train.py train --epochs 10
```

Check runs a forward pass with random parameters. Training only starts with
the train command. It uses CUDA when available and otherwise uses the CPU.
To try a shorter run use `python train.py train --epochs 1 --count 64`.
Each run initializes fresh weights and replaces the previous best files.
Copy runs/ elsewhere before experimenting if you want to keep them.

## Data

The default run uses the first 1,024 drawings per label for training and
the next 64 for validation. That gives 353,280 training and 22,080 validation
images. Data is downloaded on demand into samples/ and reused offline.
Use `python train.py download` to prepare the cache separately.
Increasing --count requires more RAM and changes the validation split.
Keep the count fixed when comparing runs. Validation measures model selection
performance, not an independent test set.

[Quick, Draw! dataset](https://github.com/googlecreativelab/quickdraw-dataset)
by Google, [CC BY 4.0](https://creativecommons.org/licenses/by/4.0/).
labels.txt preserves the original category order. Each cached array contains
a subset of the original grayscale bitmaps reshaped to 28 × 28.

## Model and export

Three 3 × 3 convolutions with 8, 16 and 24 channels each use batch
normalization, ReLU6 and 2 × 2 max pooling. Flatten 24 × 3 × 3 values,
then use 64 hidden units and 345 scores. Highest score wins.
Each epoch prints float top-1 and top-3 validation accuracy.
The best top-1 epoch produces two local files.

- runs/best.pt contains the PyTorch state dictionary for network().
- runs/model.npz holds names and five sets of w, b and s arrays numbered
  0 through 4. Weights are signed INT8 in PyTorch order. Biases are INT32.
  Batch normalization is folded into weights and biases.

For integer inference round input pixels times 120/255. Accumulate products
plus bias, divide by 2**s with nearest rounding, and clamp hidden outputs
to 0 through 120. Keep final scores signed and unclamped. All final outputs
use the same scale, so compare raw accumulators directly.

This export needs a CNN inference implementation and a wider class ID in
Scribble Core. The existing four-class firmware cannot load it yet.
Check quantized accuracy separately before deployment.
