# Pix2Pix Live

An implementation of the Pix2Pix conditional GAN for image-to-image translation in TensorFlow, with a live webcam demo that turns edge maps or blurred frames into generated images.

**Internship research** · 2021 · Python · TensorFlow · Apache-2.0

![HED edge map, ground truth and generated image of a snowboarder on a ridge](./Figures/1.png)

*Left to right: HED edge-map input, ground truth, generated image.*

## Overview

Pix2Pix is a conditional Generative Adversarial Network (GAN) for general-purpose image-to-image translation, introduced by Isola et al. [1]. This project re-implements it from scratch, in order to:

- understand the algorithm in depth and explore parameter configurations;
- study how the parameters affect its performance;
- test it on different datasets and observe its behaviour;
- measure how preprocessing of the dataset changes the outcome.

Beyond the implementation, the project explores the intersection of machine learning and art, following work such as *Learning to See* [4] and *Deep Meditations* [5].

## Method

### Model

The generator is a U-Net encoder–decoder with skip connections. The discriminator is a PatchGAN that classifies overlapping image patches as real or generated. The generator is trained on the adversarial loss plus an L1 loss to the ground truth, weighted by λ = 100, as in [1].

### Input

The model learns to reconstruct an image from a reduced version of it. Two kinds of input were tested:

1. **Edge maps** from Holistically-Nested Edge Detection (HED) [2], with a pretrained model.
2. **Blurred images**, from a greyscale Gaussian blur.

Training images are 1024 × 1024 and use random jitter (resize, random crop, flip and brightness change) for augmentation.

### Live demo

The live demos take each webcam frame, turn it into an edge map or a blurred image, and run it through the trained generator in real time.

## Results

![Blurred input, ground truth painting and generated image of a portrait](./Figures/2.png)

*Left to right: blurred greyscale input, ground truth, generated image. The edge-map example is at the top of this page.*

## Getting started

### Requirements

- Python 3.8 (the pinned versions in `requirements.txt` date from 2021, with TensorFlow 2.5)
- TensorFlow, OpenCV, NumPy, Matplotlib, tqdm
- A GPU is strongly recommended for training

Tested on Ubuntu 20.04.

### Install

```bash
git clone https://github.com/ghadj/pix2pix-live.git
cd pix2pix-live
pip install -r requirements.txt
```

### Prepare the dataset

Put training and test images in `Dataset/train/` and `Dataset/test/`. Each image file holds the input and the ground truth side by side.

To make edge-map inputs from your own images with HED:

```bash
cd hed
python batch_hed.py
```

### Train

```bash
cd pix2pix
python train.py
```

Model and training parameters (image size, epochs, λ, paths) are set in `pix2pix/params.py`. A checkpoint is saved every epoch in `pix2pix/training_checkpoints/`, with sample outputs in `training_checkpoints/sample-output/`. TensorBoard logs go to `pix2pix/logs/fit/`.

### Run

From inside `pix2pix/`:

```bash
python inference.py       # images from disk
python livedemo_hed.py    # webcam, edge-map input
python livedemo_blur.py   # webcam, blurred input
```

## Repository structure

```
pix2pix/
  gan.py             generator, discriminator and losses
  image.py           loading, augmentation and frame helpers
  params.py          all model and training parameters
  train.py           training loop
  inference.py       generate images from disk
  livedemo_hed.py    live webcam demo, edge-map input
  livedemo_blur.py   live webcam demo, blurred input
hed/
  edge_detector.py   HED edge detector (OpenCV DNN)
  batch_hed.py       make edge maps for a folder of images
  deploy.prototxt, hed_pretrained_bsds.caffemodel   pretrained HED model
Dataset/             training and test images (not included)
Figures/             figures used in this README
```

## Context

Developed in 2021 during a research internship with the ITICA group at the CYENS Centre of Excellence, Nicosia, researching conditional GANs for AI-assisted creative work. Supervised by Dr. Kleanthis Neokleous.

## Citation

If you use this code, please cite it as below. GitHub's **Cite this repository** button gives the same entry in APA and BibTeX.

```bibtex
@software{hadjiantonis_pix2pix_live_2021,
  author = {Hadjiantonis, Georgios},
  title  = {Pix2Pix Live},
  year   = {2021},
  url    = {https://github.com/ghadj/pix2pix-live}
}
```

## References

1. P. Isola, J.-Y. Zhu, T. Zhou and A. A. Efros. Image-to-Image Translation with Conditional Adversarial Networks. *CVPR*, 2017. [arXiv:1611.07004](https://arxiv.org/abs/1611.07004)
2. S. Xie and Z. Tu. Holistically-Nested Edge Detection. *ICCV*, 2015. [arXiv:1504.06375](https://arxiv.org/abs/1504.06375)
3. T. Karras, T. Aila, S. Laine and J. Lehtinen. Progressive Growing of GANs for Improved Quality, Stability, and Variation. 2017. [arXiv:1710.10196](https://arxiv.org/abs/1710.10196)
4. M. Akten, R. Fiebrink and M. Grierson. Learning to See. *ACM SIGGRAPH 2019 Art Gallery*, 2019. [doi:10.1145/3306211.3320143](https://doi.org/10.1145/3306211.3320143)
5. M. Akten, R. Fiebrink and M. Grierson. Deep Meditations: Controlled Navigation of Latent Space. 2020. [arXiv:2003.00910](https://arxiv.org/abs/2003.00910)

## Acknowledgements

- The TensorFlow [Pix2Pix tutorial](https://www.tensorflow.org/tutorials/generative/pix2pix).
- The HED detector and pretrained model come from [ashukid/hed-edge-detector](https://github.com/ashukid/hed-edge-detector).

## License

[Apache-2.0](LICENSE) © 2021 Georgios Hadjiantonis
