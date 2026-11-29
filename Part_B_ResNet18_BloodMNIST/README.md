# Part B: Eight-Class Blood Cell Classification Using ResNet-18

## 1. Project Overview

This project investigates the classification of eight blood cell types from microscopic images using transfer learning with an ImageNet-pretrained ResNet-18 convolutional neural network.

Two configurations are compared:

1. **Frozen ResNet-18:** The pretrained feature extraction layers remain frozen, and only the final classification layer is trained.
2. **Fine-tuned ResNet-18:** All network layers are trainable, allowing the pretrained features to adapt to blood cell microscopy images.

The objective is to investigate whether fine-tuning an ImageNet-pretrained model improves multiclass blood cell classification compared with using a frozen pretrained backbone.

## 2. Research Question and Hypothesis

**Research Question**

To what extent does fine-tuning an ImageNet-pretrained ResNet-18 improve multiclass blood cell classification compared with using a frozen pretrained backbone?

**Research Hypothesis**

We hypothesise that fine-tuning an ImageNet-pretrained ResNet-18 will improve blood cell classification performance compared with keeping its pretrained backbone frozen. Specifically, we expect fine-tuning to produce higher test accuracy and macro F1-score by adapting the pretrained features to the visual characteristics of BloodMNIST images.

We evaluate this hypothesis by measuring the paired differences in test accuracy and macro F1-score between the two configurations across three random seeds, using bootstrap confidence intervals to assess the uncertainty of the improvements.

## 3. Dataset Description

The experiments use the BloodMNIST dataset from the MedMNIST collection.

| Property | Description |
|---|---|
| Dataset | BloodMNIST |
| Original image resolution | 128 × 128 pixels |
| Image channels | RGB |
| Original number of images | 17,092 |
| Retained images after duplicate removal | 17,075 |
| Number of classes | 8 |
| Training images after cleaning | 11,951 |
| Validation images after cleaning | 1,709 |
| Test images after cleaning | 3,415 |

### Blood Cell Classes

The dataset contains eight blood cell categories:

1. Basophil
2. Eosinophil
3. Erythroblast
4. Immature Granulocytes
5. Lymphocyte
6. Monocyte
7. Neutrophil
8. Platelet

### Dataset Source

- Dataset: BloodMNIST (128 × 128)
- Download source: [Zenodo – BloodMNIST 128×128](https://zenodo.org/records/10519652)
- Original dataset publication
