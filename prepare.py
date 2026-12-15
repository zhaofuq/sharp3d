"""Prepare Sharp3D weights from separate sources or a single inference checkpoint."""
import argparse
import hashlib
from pathlib import Path

import torch
from huggingface_hub import hf_hub_download
from safetensors.torch import load_file

ROOT = Path("checkpoints")


def fetch(repo, name, digest):
    path = ROOT / name
    if not path.exists():
        if repo:
            hf_hub_download(repo, name, local_dir=ROOT)
        else:
            url = f"https://ml-site.cdn-apple.com/models/sharp/{name}"
            torch.hub.download_url_to_file(url, str(path), hash_prefix=digest)
    with path.open("rb") as stream:
        if hashlib.file_digest(stream, "sha256").hexdigest() != digest:
            raise ValueError(f"SHA256 mismatch for {path}. Check the file before retrying.")
    return path


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--single", action="store_true",
                        help="Download the ready-to-use research checkpoint instead of assembling it.")
    args = parser.parse_args()
    ROOT.mkdir(exist_ok=True)
    if args.single:
        path = fetch("zhaofq/Sharp3D", "sharp3d.pt",
                     "30e9cb9399ea38ea78b5c4cb25091062340d9eae3bb24caeb886c2e9ec5017ca")
        print(f"Verified {path}")
        return
    head = fetch("zhaofq/Sharp3D", "sharp3d.safetensors",
                 "809fc8ecfcafcb4a2a8f8b82d428dc7aacb835a15204d5135a372d8a28b03ce2")
    da3 = fetch("depth-anything/DA3NESTED-GIANT-LARGE", "model.safetensors",
                "8899faf998dedbc230261ab736fa57015280727399429122d44d4f9e7aac2ddd")
    sharp = fetch(None, "sharp_2572gikvuh.pt",
                  "94211a75198c47f61fca7d739ba08a215418d8d398d48fddf023baccc24f073d")
    state = {"sharp." + k: v for k, v in
             torch.load(sharp, weights_only=True, map_location="cpu", mmap=True).items()}
    state.update({"da3." + k.removeprefix("model."): v for k, v in load_file(da3).items()
                  if not k.startswith("model.da3.gs_head.")})
    # The upstream safetensors file stores shared normalization tensors once.
    for i in range(1, 4):
        for key in ("weight", "bias"):
            prefix = "da3.da3.head.scratch.output_conv2_aux"
            state[f"{prefix}.{i}.2.{key}"] = state[f"{prefix}.0.2.{key}"]
    state.update(load_file(head))
    tmp = ROOT / "sharp3d.pt.tmp"
    torch.save(state, tmp)
    tmp.replace(ROOT / "sharp3d.pt")
    print(f"Prepared {len(state)} tensors in checkpoints/sharp3d.pt")


if __name__ == "__main__":
    main()
