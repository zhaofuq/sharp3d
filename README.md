# Sharp3D

**High-Fidelity 3D Gaussian Scenes Generation from Multiple Images**  
Fuqiang Zhao · Crysta AI

[Project & interactive viewer](https://zhaofuq.github.io/Sharp3D/) · [Model weights](https://huggingface.co/zhaofq/Sharp3D) · [Example scenes](https://huggingface.co/datasets/zhaofq/Sharp3D)

![Sharp3D reconstruction examples](https://zhaofuq.github.io/Sharp3D/assets/teaser.png)

Sharp3D reconstructs a 3D Gaussian scene from one image or several overlapping views. Depth Anything 3 estimates depth and cameras. SHARP predicts detailed per-view Gaussians. A learned Gaussian head combines these predictions in a common world frame.

This inference release tracks **da3-cross** (643dde6, joint completion). It includes the feed-forward path, optional geometry inputs and PLY export. Training, per-scene refinement and compression are excluded.

## Installation

Use Linux with an NVIDIA GPU. The tested setup uses an RTX A6000, Python 3.13, PyTorch 2.8 and CUDA 12.8. Install a compatible CUDA toolkit with nvcc and a C++ compiler for gsplat. The first multi-view run may compile CUDA kernels.

```bash
git clone https://github.com/zhaofuq/sharp3d.git
cd sharp3d
conda create -n sharp3d python=3.13 -y
conda activate sharp3d
python -m pip install torch==2.8.0 torchvision==0.23.0 --index-url https://download.pytorch.org/whl/cu128
python -m pip install -r requirements.txt
```

## Model weights

Choose one option. Both use `checkpoints/sharp3d.pt` and the same inference commands. Use a separate directory for each if you want to compare them. The combined model is for **non-commercial scientific research only**. See the [component licenses and modifications](https://huggingface.co/zhaofq/Sharp3D/blob/main/NOTICE.md).

### Option 1 · Separate downloads

```bash
python prepare.py
```

The script verifies the three SHA-256 digests and assembles the original inference state locally. Allow about 20 GiB for the source files and the assembled checkpoint. To reuse existing downloads, place these files in `checkpoints/` first.

| File | Source |
| --- | --- |
| [sharp3d.safetensors](https://huggingface.co/zhaofq/Sharp3D/resolve/main/sharp3d.safetensors) | Sharp3D replacement GS head, 222 tensors, 139 MiB |
| [model.safetensors](https://huggingface.co/depth-anything/DA3NESTED-GIANT-LARGE/resolve/main/model.safetensors) | Depth Anything 3 Nested Giant-Large |
| [sharp_2572gikvuh.pt](https://ml-site.cdn-apple.com/models/sharp/sharp_2572gikvuh.pt) | Apple SHARP |

### Option 2 · Single download

[Download sharp3d.pt (8.25 GiB)](https://huggingface.co/zhaofq/Sharp3D/resolve/main/sharp3d.pt?download=true) and save it as `checkpoints/sharp3d.pt`. You can now run inference offline. Alternatively, download and verify the same file with one command:

```bash
python prepare.py --single
```

SHA-256: `30e9cb9399ea38ea78b5c4cb25091062340d9eae3bb24caeb886c2e9ec5017ca`

The file contains 2,245 tensors for RGB and manual-geometry inference. It retains the original precision and omits the unused DA3 camera encoder and auxiliary ray path, SHARP classifier heads, depth alignment weights and inactive decoder residuals. The SHARP depth predictor is needed for a single RGB image. DA3 metric depth is needed for multiple images. No base downloads or assembly are required.

## Reconstruct a scene

```bash
export PYTHONPATH=src
python -m inference.cli --image examples/bird/bird1.jpg --output output/single.ply

python -m inference.cli \
  --image examples/bird/bird1.jpg \
  --image examples/bird/bird2.jpg \
  --image examples/bird/bird3.jpg \
  --output output/multi.ply
```

Open the PLY in a 3D Gaussian Splatting viewer. The example produces about 1.16 million Gaussians for one view and 2.52 million for three at the default opacity threshold of 0.05. Use `--opacity-threshold` to change the export filter. Fully opaque splats may have a positive infinite opacity logit in the original SHARP format. Readers should apply sigmoid to recover alpha.

For your own scene, repeat `--image` for each overlapping view of a static subject. Keep image dimensions consistent. Motion, weak overlap and occlusion can produce ghosting or gaps. Memory use increases with view count.

### Optional geometry

Supply one `--depth` and one `--intrinsics` NumPy file per image in the same order. For multiple views also supply one `--extrinsics` per image. Use H×W depth and 4×4 camera matrices. Manual geometry bypasses DA3 estimation and uses SHARP-only merging for multiple views. Run `python -m inference.cli --help` for all options.

## Attribution and terms

Sharp3D [source terms](LICENSE) and [model terms](LICENSE_MODEL) apply to our contributions. Apple Machine Learning Research Model is licensed under the Apple Machine Learning Research Model License Agreement. The adapted [Depth Anything 3](https://github.com/ByteDance-Seed/Depth-Anything-3) and [SHARP](https://github.com/apple/ml-sharp) components retain their [DA3](licenses/DA3.txt) and [Apple](licenses/SHARP.txt) notices. Review the [DA3 model terms](https://huggingface.co/depth-anything/DA3NESTED-GIANT-LARGE) and [SHARP model terms](https://github.com/apple/ml-sharp/blob/main/LICENSE_MODEL) before downloading.

## Citation

```bibtex
@misc{sharp3d2026,
  title = {Sharp3D: High-Fidelity 3D Gaussian Scenes Generation from Multiple Images},
  author = {Fuqiang Zhao},
  year = {2026},
  howpublished = {https://zhaofuq.github.io/Sharp3D/}
}
```
