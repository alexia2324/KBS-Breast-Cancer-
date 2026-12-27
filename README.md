
# Breast Cancer Classification Using Swin Transformer

**Author:** Covaci Biro Alexia Cristiana  
**University:** Babeș-Bolyai University  
**Faculty:** Mathematics and Computer Science  
**Course:** Knowledge-Based Systems (KBS)

## Project Overview

This project investigates the use of deep learning and Vision 
Transformers for the classification of breast masses in mammographic 
images as benign or malignant.

The main objective is to partially replicate a published Swin-B 
experiment and investigate the impact of data leakage and dataset 
splitting strategies on classification performance.

## Reference Paper

Tanimola et al. (2024). 
*Breast Cancer Classification Using Fine-Tuned SWIN Transformer 
Model on Mammographic Images.*

[Original paper](https://doi.org/10.3390/analytics3040026)

## Dataset

The experiments use the publicly available Dataset of Breast 
Mammography Images with Masses (Version 5), which combines three 
mammography datasets:

- DDSM
- INbreast
- MIAS

The combined dataset contains:

- 24,576 mammographic images
- 10,866 benign images
- 13,710 malignant images
- Image resolution: 227 × 227 pixels

[Download dataset](https://doi.org/10.17632/ywsbh3ndr8.5)

## Model Architecture and Training

Both experiments use a Swin-B Transformer pretrained on ImageNet, 
with full fine-tuning for binary classification.

| Parameter | Value |
|---|---|
| Architecture | Swin-B Transformer |
| Trainable parameters | 86,745,274 |
| Pretraining | ImageNet |
| Optimizer | Adam |
| Learning rate | 0.0001 |
| Epochs | 10 |
| Effective batch size | 64 |
| Physical batch size | 4 |
| Loss function | Cross-Entropy Loss |
| Random seed | 42 |

## Experiments

### Experiment 1 — Partial Replication

A stratified random 80/20 image-level train-test split is used 
to approximate the evaluation protocol described in the original paper.

- Training images: 19,660
- Testing images: 4,916
- Test accuracy: 99.96%

The dataset audit identifies overlapping augmented image families 
and identical images between the training and testing partitions.

### Experiment 2 — Grouped Evaluation

Images are grouped according to their inferred original-image 
families before splitting the dataset.

This approach prevents identical images and augmented variants 
from the same inferred family from appearing in both partitions.

- Training images: 19,644
- Testing images: 4,932
- Test accuracy: 83.29%
- Identical image overlap: 0
- Inferred image-family overlap: 0

## Experimental Results

| Metric | Experiment 1 | Experiment 2 |
|---|---:|---:|
| Accuracy | 99.96% | 83.29% |
| Precision | 99.96% | 83.11% |
| Sensitivity | 99.96% | 87.62% |
| Specificity | 99.95% | 77.93% |
| F1-score | 99.96% | 85.31% |
| ROC-AUC | 1.0000 | 0.9406 |
| Training and evaluation time | 113.91 min | 99.46 min |

The ROC-AUC of Experiment 1 is rounded to four decimal places.

### Grouped Evaluation by Dataset

| Dataset | Test images | Accuracy |
|---|---:|---:|
| DDSM | 2,628 | 100.00% |
| INbreast | 1,512 | 70.04% |
| MIAS | 792 | 53.16% |

## Repository Structure

- [Notebooks](./Notebooks) — Implementation of both experiments, 
  including dataset exploration, preprocessing, model training, 
  evaluation and visualization.
- README.md — Project documentation.

## Execution Environment

The experiments were conducted locally using GPU acceleration.

- NVIDIA GeForce RTX 4060 Laptop GPU (8 GB VRAM)
- Python 3.12.10
- PyTorch 2.11.0+cu128
- Torchvision 0.26.0+cu128
- Visual Studio Code
- Jupyter Notebook
- CUDA

## How to Run

1. Download and extract the dataset.
2. Open the repository in Visual Studio Code.
3. Configure a Python environment with CUDA-enabled PyTorch, 
   torchvision, pandas, NumPy, scikit-learn, Pillow, matplotlib, 
   tqdm and Jupyter.
4. Open the desired notebook.
5. Update the dataset path and select the Python kernel.
6. Disable smoke-test mode for full training.
7. Execute the notebook cells sequentially.

The original dataset and trained model weights are not included 
in this repository.

## Conclusion

The image-level replication achieved an accuracy comparable to 
the original paper. However, the grouped evaluation resulted in 
a decrease of 16.67 percentage points.

These findings highlight the importance of dataset splitting 
strategies, data leakage prevention and rigorous evaluation 
in medical image classification.

The grouped experiment eliminates overlap between inferred 
original-image families, but patient-level independence has 
not yet been verified.

## Future Work

- Patient-level dataset splitting
- External dataset validation
- Comparison with other CNN and Vision Transformer architectures
- Explainable AI techniques
- Investigation of source-specific generalization

This project is intended for academic research and educational 
purposes, not clinical diagnosis.
