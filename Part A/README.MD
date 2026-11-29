# BloodMNIST Part A — Custom CNN and Data Augmentation

We trained the same custom CNN from scratch with and without random horizontal and vertical flips to classify eight blood cell types. **With 20 epochs and three paired seeds, flips made no clear difference to test macro F1.** Mean test macro F1 was **97.44% without flips** and **97.09% with flips**, with a mean paired change of **−0.35 percentage points**, calculated from the unrounded scores.

For immature granulocytes, flips traded precision for recall on average, and mean class F1 fell from **94.1% to 93.3%**.

## Dataset and split audit

We used the official BloodMNIST splits at **128 × 128 RGB**. We verified the image shapes, labels, and coverage of all eight classes, then audited raw pixels for exact duplicates within and across splits.

| Split | Official images | Retained images | Excluded |
| --- | ---: | ---: | ---: |
| Train | 11,959 | 11,951 | 8 |
| Validation | 1,712 | 1,709 | 3 |
| Test | 3,421 | 3,415 | 6 |
| **Total** | **17,092** | **17,075** | **17** |

We kept the first occurrence of each identical image in train → validation → test order, using the original row order within each split. One excluded test duplicate had a conflicting label. The retained image kept its original label, and the split manifest records both labels. Validation and test labels had no influence on which training rows we kept. The retained splits contained zero exact pixel duplicates. [Split manifest](results%204/split_manifest.json)

The archive provides images and labels, so patient and source overlap could not be verified. The shared template audit flagged five official test images as potential near-twins of training images. The Part B notebook confirmed that all five pairs were exact pixel duplicates, and the Part A split manifest confirms that all five flagged test images were excluded from the retained test split. The similarity screen found no non-identical pairs at the tested threshold. [Shared template audit](../lab_results/C5_summary.md) · [Part A split manifest](results%204/split_manifest.json) [Shared template audit](../lab_results/C5_summary.md)

### Example images

![One retained training image from each BloodMNIST class](results%204/bloodmnist_class_grid.png)

### Class distribution

![Class distribution across the retained training, validation, and test splits](results%204/class_distribution.png)

## Experiment design

| Component | Setup |
| --- | --- |
| Model | Custom CNN with three convolutional blocks using 16, 32, and 64 filters. Each block uses a 3 × 3 convolution, batch normalization, ReLU, and 2 × 2 max pooling. Adaptive average pooling to 4 × 4 and a linear layer produce eight logits. The model has 31,896 trainable parameters. |
| Paired runs | Seeds 42, 43, and 44. Within each pair, both conditions used the same initial weights, training image order per epoch, architecture, optimizer, loss, batch size, and epoch budget. |
| Training | 20 epochs per run on CUDA, batch size 64, AdamW with a learning rate of 0.001 and weight decay of 0.0001, and cross-entropy loss. |
| Preprocessing | RGB normalization statistics were computed from retained training images only. Both conditions used the same deterministic preprocessing for validation and test. |
| Augmentation | The augmented condition applied horizontal and vertical flips independently, each with probability 0.5, to training images only. |
| Checkpoint selection | We selected each run’s best checkpoint by validation macro F1, using the earlier epoch to break ties. We froze the experiment settings and checkpoint choices before held-out test evaluation. |

### Augmentation preview

The first column shows the original image. The remaining columns show independent draws from the training augmentation pipeline.

![Original training images and examples of random flips](results%204/augmentation_preview.png)

## Training and validation results

### Learning curves

The curves show training loss, validation loss, and validation macro F1 over 20 epochs for all six runs. The selected checkpoints ranged from epoch 13 to epoch 20.

![Training and validation learning curves for all six runs](results%204/runs/404efcfe5a8be877/learning_curves.png)

Validation macro F1 fluctuated across epochs. For example, seed 42 with flips dropped to **88.66% at epoch 15**, so epoch-to-epoch variation can influence which checkpoint is selected. Seed 43 without flips reached its best validation macro F1 at **epoch 20**, leaving open whether a longer training schedule would change the comparison.

### Validation confusion matrices

![Validation confusion matrices for all six runs](results%204/runs/404efcfe5a8be877/validation_confusion_matrices.png)

## Held-out test results

We evaluated all six selected checkpoints on the same **3,415 retained test images**. Scores are mean ± sample standard deviation across three seeds, expressed as percentages. Macro F1 gives each of the eight classes equal weight.

| Condition | Accuracy (%) | Macro F1 (%) | Balanced accuracy (%) |
| --- | ---: | ---: | ---: |
| Without augmentation | 97.44 ± 0.17 | 97.44 ± 0.23 | 97.48 ± 0.20 |
| With augmentation | 97.08 ± 0.47 | 97.09 ± 0.40 | 97.07 ± 0.42 |

### Paired changes by seed

Each change is the score with augmentation minus the score without augmentation, in percentage points (pp).

| Seed | Accuracy change (pp) | Macro F1 change (pp) | Balanced accuracy change (pp) |
| --- | ---: | ---: | ---: |
| 42 | −1.02 | −0.96 | −1.10 |
| 43 | +0.18 | +0.25 | −0.05 |
| 44 | −0.23 | −0.36 | −0.08 |

Test macro F1 increased for seed 43 and decreased for seeds 42 and 44. The mean paired change of **−0.35 pp** was on the same scale as the spread across seeds. With three seed pairs, the experiment does not establish a consistent macro F1 effect. [Paired test results](results%204/runs/404efcfe5a8be877/test_paired_gains.csv)

### Test confusion matrices

The top row shows runs without augmentation, and the bottom row shows runs with augmentation. Each column represents one paired seed.

![Held-out test confusion matrices for all six runs](results%204/runs/404efcfe5a8be877/test_confusion_matrices.png)

### Focus class · Immature granulocyte precision and recall

We examined immature granulocytes because the models frequently confused them with neutrophils. The retained test split contained **579 true immature granulocyte images**.

| Seed | Recall without flips | Recall with flips | Recall change (pp) | Precision without flips | Precision with flips |
| --- | ---: | ---: | ---: | ---: | ---: |
| 42 | 93.8% | 97.2% | +3.5 | 94.4% | 87.4% |
| 43 | 94.0% | 95.3% | +1.4 | 94.3% | 93.4% |
| 44 | 94.1% | 91.9% | −2.2 | 94.0% | 95.2% |

Recall changes were calculated before rounding. **Flips traded precision for recall in this class on average.** Seed 42 drove most of the net recall gain, while its precision fell from **94.4% to 87.4%** and the number of neutrophils misclassified as immature granulocytes rose from **17 to 56**. Across the three seeds, mean class F1 fell from **94.1% to 93.3%**. [Per-class test results](results%204/runs/404efcfe5a8be877/test_per_class.csv)

| Condition or comparison | Recall or change | 95% bootstrap interval |
| --- | ---: | ---: |
| Without augmentation | 93.96% | 92.29% to 95.51% |
| With augmentation | 94.82% | 93.32% to 96.26% |
| With flips minus without flips | +0.86 pp | −0.06 to +1.78 pp |

The interval for the recall change includes zero. It reflects uncertainty from resampling test images for the three fitted seed pairs and does not capture variability across new training seeds. [Recall bootstrap results](results%204/runs/404efcfe5a8be877/test_ig_recall_ci.csv)

### Errors shared across all runs

Across all eight classes, **27 test images** were misclassified by all six runs.

![Examples of test images misclassified by all six Part A runs](results%204/runs/404efcfe5a8be877/test_always_misclassified.png)

## How Part A relates to Part B

The fine-tuned Part B setup achieved **98.81% test accuracy**, compared with **97.44%** for the Part A scratch CNN without flips. The **1.37-point gap** compares complete setups that differ in architecture, ImageNet pretraining, input resolution, and training augmentation. The effect of augmentation on a pretrained model remains an open question. [Full project comparison](../README.md#test-accuracy-across-the-project)

## Reproduce the experiment

1. From the `Part A/` folder, install the dependencies in the Python environment used by your JupyterLab kernel.

   ```bash
   python -m pip install -r requirements.txt
   ```

2. Open [`PartA_cnn_4.ipynb`](PartA_cnn_4.ipynb) in JupyterLab on Compute Data Lab with a CUDA-enabled PyTorch kernel. The original runs used an NVIDIA RTX A6000 with PyTorch 2.9.1 and CUDA 12.8. [Run configuration](results%204/run_config.json)
3. Run the notebook from a fresh kernel. It verifies CUDA, downloads BloodMNIST at 128 × 128, audits the splits, and trains the six paired runs. The training cell resumes interrupted runs from the last saved epoch and reuses completed runs when the saved configuration matches.
4. Review the validation results, freeze the settings and selected checkpoints, run final test evaluation, and verify the saved outputs.

## Repository structure

```text
Part A/
├── README.MD
├── PartA_cnn_4.ipynb
├── requirements.txt
└── results 4/
    ├── split_manifest.json
    ├── bloodmnist_class_grid.png
    ├── class_distribution.csv
    ├── class_distribution.png
    ├── augmentation_preview.png
    ├── normalization.json
    ├── run_config.json
    └── runs/
        └── 404efcfe5a8be877/
            ├── frozen_experiment.json
            ├── learning_curves.png
            ├── validation_summary.csv
            ├── validation_confusion_matrices.png
            ├── test_summary.csv
            ├── test_per_class.csv
            ├── test_paired_gains.csv
            ├── test_ig_recall_ci.csv
            ├── test_confusion_pairs.csv
            ├── test_confusion_matrices.png
            ├── test_always_misclassified.png
            ├── test_top_confusion_examples.png
            ├── seed_42/
            ├── seed_43/
            └── seed_44/
```

Each seed folder contains `without_augmentation/` and `with_augmentation/` subfolders with best and resume checkpoints, epoch histories, confusion matrix counts, and per-image test predictions with original row IDs.

The notebook writes to `~/BloodMNIST_Part_A_outputs/results/` on Compute Data Lab. The exported results are stored in [`results 4/`](results%204/) in this repository. The notebook verified that all **58 expected output files** were present and nonempty.
