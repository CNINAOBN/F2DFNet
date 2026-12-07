# F²DFNet

Frequency Feature Decomposition and Fusion Network With Differential Feature Enhancement for Optical–SAR Oriented Object Detection

[Paper on arXiv](https://arxiv.org/abs/2612.06784)

F²DFNet takes paired optical and SAR images and predicts oriented bounding boxes. It combines differential feature enhancement (DFEM), multi-scale frequency feature decomposition (MF²DM), and hierarchical frequency feature fusion (HF³M) at four feature scales.

## Installation

The M4-SAR experiment used Linux, Python 3.10.19, PyTorch 2.5.1 with CUDA 12.1, and an RTX 4090. Run the commands from the repository root with Python 3.10.

```bash
python -m venv .venv
source .venv/bin/activate
python -m pip install torch==2.5.1 torchvision==0.20.1 --index-url https://download.pytorch.org/whl/cu121
python -m pip install -r requirements.txt
```

The local `ultralytics/` package contains the F²DFNet implementation used by the checkpoint. The FULL model can run without the optional Mamba CUDA extensions used by other models inherited from M4-SAR. For CPU-only evaluation, select the matching CPU wheels and pass `--device cpu`. [PyTorch wheel installation](https://pytorch.org/get-started/previous-versions/#v251)

## M4-SAR data

Get the dataset from the M4-SAR project and set `path` in `configs/m4_sar.yaml` to its absolute root. Keep each optical image and its SAR counterpart in the same split with matching filename stems. The oriented YOLO labels belong under the optical label directories. [M4-SAR dataset and label format](https://github.com/wchao0601/M4-SAR#data-preparation)

```text
M4-SAR/
  optical/
    images/{train,val,test}/
    labels/{train,val,test}/
  sar/
    images/{train,val,test}/
```

## Evaluate the paper checkpoints

Place the checkpoint for your dataset in `weights/` using the filename below. On Linux, verify a downloaded checkpoint with `sha256sum -c --ignore-missing weights/SHA256SUMS`. [Checkpoint release assets](https://github.com/CNINAOBN/F2DFNet/releases)

| Test dataset | Checkpoint under `weights/` | Input size | Evaluation batch | mAP₅₀ (%) | mAP₇₅ (%) | mAP₅₀–₉₅ (%) |
| --- | --- | ---: | ---: | ---: | ---: | ---: |
| M4-SAR | [`best.pt`](https://github.com/CNINAOBN/F2DFNet/releases/latest/download/best.pt) | 512 | 16 | 91.5 | 77.1 | 65.9 |
| OGSOD-1.0 | [`F2DFNet-OGSOD-1.0-FULL.pt`](https://github.com/CNINAOBN/F2DFNet/releases/latest/download/F2DFNet-OGSOD-1.0-FULL.pt) | 256 | 1 | 97.9 | 87.4 | 78.1 |
| OGSOD-2.0 | [`F2DFNet-OGSOD-2.0-FULL.pt`](https://github.com/CNINAOBN/F2DFNet/releases/latest/download/F2DFNet-OGSOD-2.0-FULL.pt) | 256 | 1 | 97.4 | 79.0 | 70.2 |

Set `path` in the corresponding dataset YAML. For OGSOD-1.0 the 3,667-pair held-out split is stored in `rgb/images/val` and `sar/images/val`. For OGSOD-2.0 use the dedicated `rgb/test/images` and `sar/test/images` split. Keep label and class IDs as supplied with the original data. The OGSOD checkpoint class mapping retains a fourth output slot, while the test metrics use the three annotated categories.

```bash
python test.py --data configs/m4_sar.yaml --weights weights/best.pt --split test --imgsz 512 --batch 16 --device 0
python test.py --data configs/ogsod_1_0.yaml --weights weights/F2DFNet-OGSOD-1.0-FULL.pt --split test --imgsz 256 --batch 1 --workers 4 --device 0 --name F2DFNet-FULL-OGSOD-1.0
python test.py --data configs/ogsod_2_0.yaml --weights weights/F2DFNet-OGSOD-2.0-FULL.pt --split test --imgsz 256 --batch 1 --workers 4 --device 0 --name F2DFNet-FULL-OGSOD-2.0
```

## Train F²DFNet FULL

```bash
python train.py --data configs/m4_sar.yaml --device 0
```

The default configuration uses 512×512 images, batch size 16, 300 epochs, SGD with an initial learning rate of 0.004, and seed 0. The fixed loss gains are 7.5 for ProbIoU, 0.5 for BCE, and 1.5 for DFL. The model and training recipe are defined in `configs/f2dfnet_full.yaml` and `configs/m4_sar_full_train.yaml`.

## Citation and license

Guohui Zhang, Wencong Wu, Hengyi Sun, Qingsen Yan, and Xiuwei Zhang. See [CITATION.cff](CITATION.cff) for citation metadata.

This repository includes code derived from the M4-SAR benchmark and Ultralytics. See [LICENSE](LICENSE) and [third-party notices](THIRD_PARTY_NOTICES.md).
