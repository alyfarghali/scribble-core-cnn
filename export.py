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
    # Layer indices in the notebook's nn.Sequential, in execution order.
    shapes = [(8, 1, 3, 3), (16, 8, 3, 3), (24, 16, 3, 3), (64, 216), (345, 64)]
    input_scale = 127
    for i, layer in enumerate([0, 3, 6, 10, 12]):
        w = data["weights"][f"{layer}.weight"].numpy()
        b = data["weights"][f"{layer}.bias"].numpy()
        if w.shape != shapes[i] or b.shape != (w.shape[0],):
            raise ValueError(f"Unexpected shape at layer {layer}")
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
