"""Convert the six-cell notebook checkpoint into integer CNN parameters."""
import argparse
from pathlib import Path

import numpy as np
import torch


def export(checkpoint, output):
    data = torch.load(checkpoint, map_location="cpu", weights_only=True)
    names = data["names"]
    if len(names) != 345 or len(set(names)) != 345:
        raise ValueError("Expected 345 unique labels")
    arrays = {"names": np.array(names)}
    state = data["weights"]
    # One matrix per convolution or linear layer. BN weights are 1-D.
    layers = [int(key.split(".")[0]) for key, value in state.items()
              if key.endswith(".weight") and value.ndim in (2, 4)]
    if len(layers) != 5:
        raise ValueError("Expected three convolutions and two linear layers")
    input_scale = 127
    inputs = 1
    for i, layer in enumerate(layers):
        w = state[f"{layer}.weight"].numpy()
        b = state[f"{layer}.bias"].numpy()
        expected = (inputs, 3, 3) if i < 3 else (inputs,)
        if w.shape[1:] != expected or b.shape != (len(w),) or (i == 4 and len(w) != 345):
            raise ValueError(f"Unexpected shape at layer {layer}")
        inputs = len(w) * (9 if i == 2 else 1)

        # Fold evaluation-mode BatchNorm2d into the preceding convolution.
        prefix = f"{layer+1}."
        if prefix + "running_mean" in state:
            bn = {k[len(prefix):]: v.numpy() for k,v in state.items() if k.startswith(prefix)}
            gain = bn["weight"] / np.sqrt(bn["running_var"] + 1e-5)
            w = w * gain[:, None, None, None]
            b = (b - bn["running_mean"]) * gain + bn["bias"]
        if not (np.isfinite(w).all() and np.isfinite(b).all()):
            raise ValueError("Checkpoint contains non-finite parameters")

        # Aim for eight integer counts per hidden activation unit.
        # Scale the accumulator so requantization needs only a right shift.
        limit = 127 / max(float(np.abs(w).max()), 1e-8)
        shift = min(16, int(np.floor(np.log2(limit * input_scale / 8))))
        if shift < 0:
            raise ValueError("Weights exceed the export range")
        scale = 8 * (1 << shift) / input_scale
        arrays[f"w{i}"] = np.rint(w * scale).clip(-127, 127).astype(np.int8)
        arrays[f"b{i}"] = np.rint(b * scale * input_scale).astype(np.int32)
        arrays[f"s{i}"] = shift
        input_scale = 8
    np.savez_compressed(output, **arrays)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("checkpoint", type=Path, nargs="?", default=Path("scribble.pt"))
    parser.add_argument("--output", type=Path, default=Path("model.npz"))
    args = parser.parse_args()
    export(args.checkpoint, args.output)
    print("Saved", args.output)
