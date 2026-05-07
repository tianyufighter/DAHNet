# DAHNet: Enhanced Hyperspectral Object Detection in Aerial Imagery with Decomposition and Aggregation

This repository contains the official implementation of:

> **Enhanced Hyperspectral Object Detection in Aerial Imagery with Decomposition and Aggregation**  
> IEEE Transactions on Geoscience and Remote Sensing (TGRS)

---

# News

- [2026.05.07] SZU_CAR dataset released.
- [2026.04.02] Code released.
- [2026.02.13] Paper accepted by IEEE TGRS.

---

# Introduction

Hyperspectral object detection (HOD) has attracted increasing attention due to the rich spectral information provided by hyperspectral imagery (HSI), which enables more discriminative target recognition than conventional RGB imagery. However, existing HOD methods still face several critical challenges, including severe spectral redundancy, spectral–spatial feature entanglement, limited spatial resolution, and complex background interference. Most existing approaches directly adapt RGB object detectors to hyperspectral data without explicitly modeling the unique spectral characteristics of HSI, resulting in insufficient spectral discrimination and degraded detection performance in challenging scenarios. To address these issues, we propose a novel decomposition-and-aggregation framework named **DAHNet**, which explicitly decomposes spectral and spatial representations into separate branches and progressively aggregates complementary information through cross-domain interaction. The proposed framework mainly consists of the Spectral–Spatial Compression and Enhancement (SSCE) module, the 3D Spectral Bottleneck Enhancement (3DSBE) module, the Scalable Spatial Bottleneck Refinement (SSBR) module, and the Cross-Domain Synergistic Fusion (CDSF) module. Extensive experiments on SZU_CAR, HOD3K, and M2SODAI demonstrate that DAHNet achieves superior performance compared with existing state-of-the-art methods.

---

## SZU_CAR

SZU_CAR is an aerial hyperspectral vehicle detection dataset collected using a UAV-mounted Specim FX10 hyperspectral camera.

### Dataset Properties

- 605 hyperspectral images
- 112 spectral bands
- Wavelength range: 400–1000 nm
- Image resolution: 640×640
- Spatial resolution: 0.1 m/pixel
- Object category: car

### Dataset Structure

```text
datasets/
├── SZU_CAR/
│   ├── hs_information/
│   │   ├── images/
│   │   │   ├── train/
│   │   │   └── val/
│   │   ├── labels/
│   │   ├── rgb/
│   │   └── visual/
│   └── labels_coco/
│       ├── train.json
│       └── val.json
```

### Download

- Baidu Netdisk: https://pan.baidu.com/s/1a61kN6ps-tebpDNT_LRq7A?pwd=SYWE
- Extraction Code: `SYWE`

Please contact us if the download link becomes invalid.

---

# Framework Overview

<div align="center">
<img src="figures/framework.png" width="950">
</div>

---

# Visualization

## Detection Results on SZU_CAR

<div align="center">
<img src="figures/vis_szu_car.png" width="650">
</div>


## Detection Results on HOD3K

<div align="center">
<img src="figures/vis_hod3k.png" width="650">
</div>


## Detection Results on M2SODAI

<div align="center">
<img src="figures/vis_m2sodai.png" width="450">
</div>


---

# Installation

## Requirements

- Python >= 3.8
- PyTorch >= 2.0
- CUDA >= 11.8

Install dependencies:

```bash
pip install -r requirements.txt
```
---

# Acknowledgment

This repository is partially based on YOLOv5 and MMDetection. We sincerely thank the authors for their valuable contributions to the research community.

---

# Citation

If this work is useful for your research, please consider citing:

```bibtex
@ARTICLE{xu2026dahnet,
  author={Xu, Meng and Zhang, Hongtao and He, Wangquan and Zhang, Shuyu and Jia, Sen},
  journal={IEEE Transactions on Geoscience and Remote Sensing}, 
  title={DAHNet: A Decomposition and Aggregation Hybrid Network for Hyperspectral Object Detection}, 
  year={2026},
  volume={64},
  number={},
  pages={1-17},
  publisher={IEEE}
}
```