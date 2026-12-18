# Scribble Core CNN

[Open the six-cell notebook in Colab](https://colab.research.google.com/github/alyfarghali/scribble-core-cnn/blob/main/train.ipynb)

Train a PyTorch classifier for all 345 Google Quick, Draw! categories.

1. Select a GPU runtime and run the setup cell. Check that it prints cuda.
2. Load the grayscale drawings. The first run downloads about 295 MB.
   Rerun this cell after a network interruption to reuse completed files.
3. Inspect the three convolution blocks and two linear layers.
4. Train with Adam at 0.001 for ten epochs. For a short trial set epochs to 1.
5. Read the fraction of validation drawings classified correctly.
6. Save the final weights and label order. Download scribble.pt from the
   Colab Files panel before disconnecting. Rerun cell 3 to reset the weights.

For local use, install PyTorch, NumPy and Jupyter with
`python -m pip install torch numpy jupyter` and open `jupyter notebook train.ipynb`
from this directory. The notebook reuses existing samples/.

## Export for hardware

Put scribble.pt beside export.py and run `python export.py` with NumPy
and PyTorch installed. The output model.npz contains names, signed INT8
weights w0 through w4 in PyTorch order, INT32 biases b0 through b4 and
right shifts s0 through s4. This format targets a future CNN implementation.
The original four-class Scribble Core firmware cannot read it.

For integer inference round each pixel times 127/255. Accumulate products
plus bias in signed 32-bit arithmetic. After each hidden layer divide by
2 raised to the layer shift, round to nearest and clamp to [0,127].
Pool after each convolution. Compare final raw scores directly.
Hidden activations above 15.875 saturate. Check quantized accuracy separately
before deploying. The notebook reports floating-point accuracy only.

## Data

[Google Quick, Draw!](https://github.com/googlecreativelab/quickdraw-dataset)
is licensed under [CC BY 4.0](https://creativecommons.org/licenses/by/4.0/).
labels.txt preserves the original order. Each class uses the first 1,024
bitmap rows for training and the next 64 for validation. The resulting
353,280 training and 22,080 validation images are reshaped to 28 × 28.
