# Scribble Core CNN

[Open in Colab](https://colab.research.google.com/github/alyfarghali/scribble-core-cnn/blob/main/train.ipynb)
or upload train.ipynb directly. Select a GPU runtime. Set your experiment
in cell 1 before running the remaining cells in order.

| Setting | New default | Compact example |
|---|---:|---:|
| Drawings per class | 8,192 | 1,024 |
| Convolution channels | 16 / 32 / 64 | 8 / 16 / 24 |
| Hidden neurons | 128 | 64 |
| Batch normalization | On | Off |
| Training augmentation | On | Off |
| Epochs | 40 | 10 |

## T4 training

Cell 1 defaults to fast_training enabled and batches of 1,024. On CUDA,
training uses FP16 mixed precision with gradient scaling, channels-last
convolutions and cuDNN benchmarking. Cell 4 caches byte images on the GPU
when at least 4 GiB would remain free. Otherwise it streams batches from CPU.
Validation still runs in full precision. To compare with standard training,
turn fast_training off and rerun from cell 1. If memory runs low, try 512
images per batch. Benchmarking and mixed precision can change results.

Start with one epoch and 1,024 examples per class for a quick check.
Cell 1 also controls learning rate, batch size, parallel downloads and seed.
Rerun from cell 1 when changing settings. Cell 3 creates fresh weights.
Cell 4 starts a new optimizer and replaces scribble.pt when the first
epoch finishes. Save any previous checkpoint before running it.

## What to expect

- Cell 2 caches Google bitmaps. Budget about 2.23 GB of disk for the
  default samples and a similar amount of CPU memory for image tensors.
  Rerun after a network interruption to reuse complete downloads.
- Cell 3 builds three convolution blocks and two linear layers.
  Each optional normalization layer goes between convolution and ReLU.
- Cell 4 randomly rotates and shifts training images when enabled. It
  evaluates untouched validation drawings after each epoch. Top 1 counts
  the first guess. Top 3 counts a hit anywhere in the three guesses.
- Cell 5 restores the epoch with highest top-3 accuracy, breaking ties
  by top-1 accuracy. Download scribble.pt before closing Colab.
- Cell 6 shows five validation drawings with ranked guesses, softmax
  percentages and true labels. Rerun it for more examples.

For local use install torch, numpy, jupyter, Pillow and tqdm.
Open the notebook from this directory. To view a saved checkpoint without
training, put it here, match its architecture settings and run cells 1–3
then 5–6. Older checkpoints without metrics can still be exported.

## Export to Scribble Core

Put scribble.pt beside export.py and run `python export.py` with NumPy
and PyTorch installed. The exporter folds normalization into convolution
filters using the saved running statistics. It infers widths from the
checkpoint. Output model.npz includes names, signed INT8 weights w0–w4,
INT32 biases b0–b4 and shifts s0–s4.

Use the updated eight-file simulator with `python host.py sim --model model.npz`.
For a drawing window use `python host.py draw --model model.npz`.
The larger default requires the revised 192 KiB simulation memory map.
Very wide models may exceed that budget. The notebook reports floating-point
accuracy. Check quantized predictions separately since rounding can change ranks.

## Data

[Google Quick, Draw!](https://github.com/googlecreativelab/quickdraw-dataset)
is licensed under [CC BY 4.0](https://creativecommons.org/licenses/by/4.0/).
The order of the 345 categories matches labels.txt. For each category,
zero-based rows 1024 through 1087 are reserved for validation in every run.
Training uses the first 1024 samples and continues at row 1088 for larger
runs. Defaults yield 2,826,240 training and 22,080 validation images.
All drawings are 28 × 28. No recognized-only filter is applied.
