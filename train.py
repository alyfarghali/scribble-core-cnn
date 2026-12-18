"""Scribble Core | Google Quick, Draw! CNN and firmware tools."""
import argparse
from concurrent.futures import ThreadPoolExecutor
import io
from pathlib import Path
import time
from urllib.parse import quote
from urllib.request import Request, urlopen

import numpy as np

ROOT = Path(__file__).resolve().parent
BUILD = ROOT / "runs"
DATA = ROOT / "samples"
CATEGORIES = "https://raw.githubusercontent.com/googlecreativelab/quickdraw-dataset/master/categories.txt"
BASE = "https://storage.googleapis.com/quickdraw_dataset/full/numpy_bitmap/"


def download(count):
    DATA.mkdir(exist_ok=True, parents=True)
    names = (ROOT / "labels.txt").read_text().splitlines()
    assert len(set(names)) == len(names) == 345

    def fetch(name):
        path = DATA / (name + ".npy")
        if path.exists() and len(np.load(path, mmap_mode="r")) >= count:
            return
        url = BASE + quote(name) + ".npy"
        size = count * 784 + 512
        print(f"Downloading {name}", flush=True)
        for attempt in range(5):
            try:
                req = Request(url, headers={"Range": f"bytes=0-{size-1}"})
                with urlopen(req, timeout=45) as response:
                    stream = io.BytesIO(response.read(size))
                version = np.lib.format.read_magic(stream)
                assert version == (1, 0)
                shape, order, dtype = np.lib.format.read_array_header_1_0(stream)
                assert not order and dtype == np.uint8 and shape[1:] == (784,)
                samples = np.frombuffer(stream.read(count*784), dtype).reshape(count, 28, 28)
                np.save(path, samples)
                return
            except Exception:
                if attempt == 4:
                    print("Failed:", name, flush=True)
                    raise
                time.sleep(2**attempt)

    with ThreadPoolExecutor(8) as pool:
        list(pool.map(fetch, names))
    (DATA / "labels.txt").write_text("\n".join(names))

def network():
    from torch import nn
    layers = []
    for a, b in [(1, 8), (8, 16), (16, 24)]:
        layers.extend([nn.Conv2d(a, b, 3, padding=1, bias=False),
                       nn.BatchNorm2d(b), nn.ReLU6(), nn.MaxPool2d(2)])
    model = nn.Sequential(*layers, nn.Flatten(), nn.Linear(216, 64, bias=False),
                          nn.BatchNorm1d(64), nn.ReLU6(), nn.Linear(64, 345))
    return model


def train(count, epochs):
    import torch
    from torch import nn
    torch.manual_seed(345)
    torch.set_num_threads(4)
    download(count + 64)
    names = (DATA / "labels.txt").read_text().splitlines()
    samples = torch.from_numpy(np.stack([np.load(DATA / (n+".npy"))[:count+64] for n in names]))
    x = samples[:, :count].reshape(-1, 1, 28, 28).contiguous()
    y = torch.arange(345).repeat_interleave(count)
    test = samples[:, count:].reshape(-1, 1, 28, 28)
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    model = network().to(device, memory_format=torch.channels_last)
    BUILD.mkdir(exist_ok=True)
    print(f"{len(x):,} training images on {device}, {len(test):,} held out", flush=True)
    best = -1.0
    opt = torch.optim.AdamW(model.parameters(), lr=.004)
    schedule = torch.optim.lr_scheduler.CosineAnnealingLR(opt, epochs, eta_min=.0002)

    def inputs(t):
        return t.to(device).contiguous(memory_format=torch.channels_last).float() * (6/255)

    for epoch in range(epochs):
        model.train()
        for idx in torch.randperm(len(y)).split(512):
            if len(idx) < 2:
                continue
            opt.zero_grad()
            loss = nn.functional.cross_entropy(model(inputs(x[idx])), y[idx].to(device))
            loss.backward()
            opt.step()
        schedule.step()
        model.eval()
        with torch.no_grad():
            scores = torch.cat([model(inputs(batch)) for batch in test.split(512)])
            truth = torch.arange(345).repeat_interleave(64).to(device)
            print(epoch+1, "float accuracy", (scores.argmax(1)==truth).float().mean().item(),
                  flush=True)
            accuracy = (scores.argmax(1)==truth).float().mean().item()
            top3 = (scores.topk(3).indices == truth[:, None]).any(1).float().mean().item()
            print(f"Top 3: {top3:.2%}", flush=True)
            if accuracy > best:
                best = accuracy
                cpu_model = network()
                cpu_model.load_state_dict(model.state_dict())
                cpu_model.eval()
                torch.save(cpu_model.state_dict(), BUILD / "best.pt")
                export(cpu_model, names)


def export(model, names):
    """Fold batch normalization into each filter. Hidden units use 20 counts per unit."""
    params = {"names": np.array(names)}
    for i, pos in enumerate([0, 4, 8, 13, 16]):
        w = model[pos].weight.detach().cpu().numpy()
        if i < 4:
            bn = model[pos+1]
            factor = (bn.weight / (bn.running_var + bn.eps).sqrt()).detach().numpy()
            w = w * factor.reshape((-1,) + (1,)*(w.ndim-1))
            bias = bn.bias.detach().numpy() - bn.running_mean.numpy()*factor
        else:
            bias = model[pos].bias.detach().numpy()
        shift = int(np.clip(np.floor(np.log2(127 / np.abs(w).max())), 0, 16))
        params[f"w{i}"] = np.rint(w*(1<<shift)).clip(-127,127).astype(np.int8)
        params[f"b{i}"] = np.rint(bias*20*(1<<shift)).astype(np.int32)
        params[f"s{i}"] = shift
    np.savez_compressed(BUILD / "next.npz", **params)
    (BUILD / "next.npz").replace(BUILD / "model.npz")


def check():
    """Validate the cache and random network without running an optimizer."""
    import torch
    names = (ROOT / "labels.txt").read_text().splitlines()
    assert len(set(names)) == len(names) == 345
    net = network().eval()
    with torch.no_grad():
        scores = net(torch.zeros(2, 1, 28, 28))
    assert scores.shape == (2, 345) and torch.isfinite(scores).all()
    sizes = []
    for name in names:
        path = DATA / (name + ".npy")
        if path.exists():
            arr = np.load(path, mmap_mode="r")
            assert arr.shape[1:] == (28, 28) and arr.dtype == np.uint8
            sizes.append(len(arr))
    print(f"345 outputs, {len(sizes)} cached categories, minimum {min(sizes, default=0)} images each")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("action", choices=["check", "download", "train"])
    parser.add_argument("--count", type=int, default=1024, help="training samples per category")
    parser.add_argument("--epochs", type=int, default=10)
    args = parser.parse_args()
    if args.count < 2 or args.epochs < 1:
        parser.error("Use at least 2 samples per class and 1 epoch")
    if args.action == "check":
        check()
    elif args.action == "download":
        download(args.count + 64)
    else:
        train(args.count, args.epochs)
