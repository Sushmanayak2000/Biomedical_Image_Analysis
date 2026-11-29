# Eight-Class Blood Cell Classification from Microscopy Images Using a Scratch CNN and Pretrained ResNet-18

**Biomedical Image Analysis · M.Sc. Applied Data Science and AI · SRH University Munich · Winter semester 2026/27**

**Authors:** Ishika Thakur (Part A) and Sushma (Part B)  
**Repository:** [Biomedical Image Analysis](https://github.com/Sushmanayak2000/Biomedical_Image_Analysis)  
**Date:** 29 November 2026

## Abstract

We investigated approaches to classifying eight blood cell types from RGB microscopy images using the BloodMNIST dataset. In Part A, we trained a custom convolutional neural network (CNN) from scratch for 20 epochs, comparing training with and without random horizontal and vertical flips across three paired seeds. The model achieved a mean test macro F1 of 97.44% ± 0.23 without augmentation and 97.09% ± 0.40 with augmentation, a mean paired change of −0.35 percentage points. With 20 epochs and three seeds, flips made no clear difference to macro F1. In Part B, we compared an ImageNet-pretrained ResNet-18 with a frozen backbone against a fully fine-tuned model. The fine-tuned model achieved a mean test accuracy of 98.81% ± 0.02, compared with 88.97% ± 0.22 for the frozen model. The fine-tuned Part B setup had the highest reported test accuracy. Its comparison with Part A reflects several changes to the training setup. These findings apply to the BloodMNIST dataset and do not establish generalisation to independent clinical datasets.

## Repository structure

| File or folder | Purpose |
| --- | --- |
| [`Part A/`](./Part%20A/) | Scratch CNN, paired augmentation experiment and saved evaluation outputs. |
| [`Part A/requirements.txt`](./Part%20A/requirements.txt) | Python dependencies for the Part A notebook. |
| [`Part A/results 4/`](./Part%20A/results%204/) | Final 20-epoch Part A results, plots and configuration files. |
| [`Part_B_ResNet18_BloodMNIST/`](./Part_B_ResNet18_BloodMNIST/) | ResNet-18 transfer learning experiments and evaluation results. |
| [`lab_results/`](./lab_results/) | Instructor-provided lab notebook and outputs from the in-class exercises. |
| [`BloodMNIST_SharedPreps.ipynb`](./BloodMNIST_SharedPreps.ipynb) | Initial dataset exploration and preparation completed jointly by both team members. |

## 1 · The biomedical problem (15%, with Section 2)

 - **Clinical question** — How effectively can a CNN trained from scratch and an ImageNet-pretrained ResNet-18 classify eight blood cell types from microscopy images?
- **Task** — Multiclass image classification. Each input is an RGB microscopy image of an individual blood cell, and the model predicts one of eight class labels.
- **Why it is hard** — Some cell types differ in subtle features such as nucleus shape, staining patterns and cellular texture. Class frequencies also vary, so overall accuracy can hide errors concentrated in individual classes.
- **Focus class (immature granulocytes)** — We pay particular attention to immature granulocytes because they can be confused with other granulocyte types, especially neutrophils. We examine recall alongside precision to see how often the model finds immature granulocytes and how often that label is correct.

## 2 · The data (15%, with Section 1)

| Item | Description |
| --- | --- |
| Source and version | BloodMNIST 128 × 128 from MedMNIST v2. Archive `bloodmnist_128.npz`, Zenodo record 10519652. |
| Licence | Creative Commons Attribution 4.0 International (CC BY 4.0). |
| Modality | Two-dimensional RGB microscopy images of individual blood cells. |
| Size | 17,092 images across eight classes. |
| Labelling | Clinical pathologists at the Hospital Clínic of Barcelona labelled the original images. Inter-annotator agreement was unavailable. |
| Classes | Basophil, eosinophil, erythroblast, immature granulocytes, lymphocyte, monocyte, neutrophil and platelet. |
| Part A preprocessing | Original 128 × 128 resolution and RGB normalisation statistics computed from retained training images. Validation and test preprocessing was identical in both conditions. |
| Part B preprocessing | Images resized to 224 × 224 with ImageNet normalisation. Training augmentation included horizontal and vertical flips and rotation up to ±15°. |
| Deep Learning project | The separate Deep Learning project used EuroSAT satellite images. |

The dataset was examined for potential duplicate images across the training and testing sets. The initial investigation identified five potential near-duplicate pairs. Direct pixel-level comparison subsequently confirmed that all five pairs were exact duplicates. These duplicates were addressed during the data-cleaning process before model development. However, patient-level or source-level overlap could not be assessed because the dataset does not provide patient or source identifiers.

| Split | Official images | Retained after duplicate removal | Excluded |
| --- | ---: | ---: | ---: |
| Training | 11,959 | 11,951 | 8 |
| Validation | 1,712 | 1,709 | 3 |
| Test | 3,421 | 3,415 | 6 |
| **Total** | **17,092** | **17,075** | **17** |

Part A checked image shapes, label range and class coverage. For pixel-identical images, we kept the first occurrence in train → validation → test order and used the original row order within each split. One excluded test duplicate had a conflicting label. The split manifest records both labels, and the retained row kept its original label. Training row selection was independent of validation and test labels.

The retained Part A splits contained zero exact pixel duplicates within or across splits. The archive provides image and label arrays, so patient and source overlap could not be verified. The shared template audit flagged five of the 3,421 official test images (about 0.15%) as potential near-twins of training images. The Part B notebook confirmed that all five pairs were exact pixel duplicates and found no non-identical pairs at the tested threshold. All five flagged test images were excluded from the cleaned test splits used in Parts A and B, so these known duplicate pairs did not contribute to the reported test accuracy. [Template audit](./lab_results/C5_summary.md) · [Part B duplicate investigation](./Part_B_ResNet18_BloodMNIST/Part_B_ResNet18_BloodMNIST.ipynb) · [Part A split manifest](./Part%20A/results%204/split_manifest.json)

![One retained training example from each BloodMNIST class](./Part%20A/results%204/bloodmnist_class_grid.png)

*Figure 1. Representative 128 × 128 RGB images from the retained Part A training split.*

Part B used the same retained, duplicate-free training, validation and test splits as Part A. For ResNet-18, images were resized from 128 × 128 to 224 × 224 pixels and normalised using ImageNet mean and standard deviation. Training images were augmented using random horizontal and vertical flips and rotations of up to ±15°. Validation and test images were resized and normalised without random augmentation.
![Representative BloodMNIST images across eight classes](./Part_B_ResNet18_BloodMNIST/figures/bloodmnist_sample_images.png)

*Figure 2. Representative RGB images from the cleaned BloodMNIST training set, showing three samples from each of the eight blood-cell classes used in the Part B experiment.*


## 3 · Experimental design (15%)

### Part A · Scratch CNN and data augmentation

We tested whether random horizontal and vertical flips improve classification for a custom CNN trained from scratch. The CNN trained without augmentation served as the reference condition.

The model has three convolutional blocks with 16, 32 and 64 filters. Each block uses a 3 × 3 convolution, batch normalisation, ReLU and 2 × 2 max pooling. Adaptive average pooling produces 4 × 4 feature maps, which are flattened and passed to a linear layer with eight outputs. The model has **31,896 trainable parameters**.

We ran both conditions for seeds 42, 43 and 44. Within each pair, we matched initial weights, training image order per epoch, architecture, loss, optimiser, batch size and epoch budget. We used AdamW with a learning rate of 0.001 and weight decay of 0.0001, cross-entropy loss, a batch size of 64 and **20 epochs per run**. In the augmented condition, we applied horizontal and vertical flips independently, each with probability 0.5.

![Original training images and random flip examples](./Part%20A/results%204/augmentation_preview.png)

*Figure 3. The first column shows the original image. The other columns show independent draws from the augmentation pipeline.*

### Part B · Transfer learning with ResNet-18

We investigated whether fine-tuning an ImageNet-pretrained ResNet-18 improves blood cell classification compared with keeping its pretrained feature-extraction layers frozen. Our hypothesis was that fine-tuning would improve classification performance because the network could adapt its learned features to the visual characteristics of blood-cell microscopy images.

We compared two configurations:

- **Frozen ResNet-18:** The pretrained backbone remained frozen, and only the final classification layer was trained to predict the eight BloodMNIST classes.
- **Fine-tuned ResNet-18:** All network layers, including the pretrained backbone and final classification layer, were trainable, allowing the model to adapt its features to the target dataset.

Both configurations used the AdamW optimiser and cross-entropy loss, with a weight decay of 0.0001. The frozen model used a learning rate of 0.001, while the fine-tuned model used a lower learning rate of 0.0001. Each configuration was trained for 10 epochs per run, with a batch size of 64 and three random seeds (42, 43 and 44).

Both configurations used the same duplicate-cleaned BloodMNIST training, validation and test splits. Images were resized to 224 × 224 pixels and normalised using ImageNet mean and standard deviation. Training images were augmented using random horizontal and vertical flips and rotations of up to ±15°. Validation and test images received deterministic preprocessing without random augmentation.

We selected model checkpoints based on validation accuracy and evaluated the selected checkpoints on the held-out test set. We reported accuracy, macro precision, macro recall and macro F1 to assess overall and class-balanced performance.

## 4 · Implementation and reproducibility (25%)

### Part A

- **Notebook and environment** — We ran the Part A notebook in JupyterLab on Compute Data Lab. The runs used an NVIDIA RTX A6000 with PyTorch 2.9.1 and CUDA 12.8. We verified CUDA execution and checked that the CNN produced eight logits per image. Package versions, normalisation statistics and training settings are recorded in the [run configuration](./Part%20A/results%204/run_config.json).
- **Checkpoint selection** — We selected the checkpoint with the highest validation macro F1 for each run, keeping the earlier epoch in a tie. We froze the settings and checkpoint choices before test evaluation.
- **Resume and outputs** — The notebook can resume interrupted runs from the last saved epoch and reuse completed runs with matching settings. It saves epoch histories, checkpoints, the split manifest, evaluation metrics, confusion matrices and test predictions with original row IDs. The final check verified **58 nonempty output files**.

To install the Part A dependencies, run this command from the `Part A/` folder in a Python 3.11 environment configured for NVIDIA CUDA:

~~~bash
python -m pip install -r requirements.txt
~~~

### Part B

- **Notebook and environment** — We implemented the experiments in `Part_B_ResNet18_BloodMNIST.ipynb` using Python 3.11.13 and PyTorch 2.9.1 with CUDA 12.8. The experiments ran on an NVIDIA RTX A6000 GPU with 47.4 GB of memory.
- **Dependencies** — The Part B `requirements.txt` specifies the package versions used in the experiment, including PyTorch, Torchvision, MedMNIST, NumPy, pandas and scikit-learn. To install the Part B dependencies, run this command from the `Part_B_ResNet18_BloodMNIST/` folder in a Python 3.11 environment configured for NVIDIA CUDA:

~~~bash
python -m pip install -r requirements.txt
~~~

- **Reproducibility and training configuration** — We controlled random seeds across Python, NumPy and PyTorch, using seeds 42, 43 and 44. Deterministic cuDNN settings were enabled where supported. Both model configurations used the same cleaned dataset splits, with 11,951 training, 1,709 validation and 3,415 test images.
- **Checkpoint selection** — For each run, the model checkpoint with the highest validation accuracy was selected. The test split was reserved for final evaluation and was not used for checkpoint selection.
- **Saved outputs** — - **Saved outputs** — The notebook generates training histories, validation and test metrics, classification reports, confusion matrices, bootstrap confidence intervals, Grad-CAM visualisations and prediction examples. Training histories are saved as CSV files in `results/histories/`, test performance summaries and bootstrap results are saved in `results/`, and model checkpoints are saved in `results/checkpoints/`. Grad-CAM and confusion matrix figures are saved in `figures/`.
## 5 · Evaluation, validation and critical analysis (15%)

### Test accuracy across the project

| Method | Test accuracy | Evaluation |
| --- | ---: | --- |
| Majority-class floor | 19.5% | Shared template, official test split |
| Random forest on colour features | 93.4% | Shared template, official test split |
| Frozen ResNet-18 | 88.97% | Part B, 224 × 224, 3,415 retained test images |
| Scratch CNN without flips | 97.44% | Part A, 128 × 128, 3,415 retained test images |
| Fine-tuned ResNet-18 | 98.81% | Part B, 224 × 224, 3,415 retained test images |

The frozen ResNet-18 may trail the colour-feature random forest because features learned from natural images can miss staining and morphology cues that distinguish blood cells. The fine-tuned Part B setup scored 1.37 percentage points higher than the scratch CNN without flips, but the gap reflects the combined change in architecture, ImageNet pretraining, input resolution (224 vs 128 pixels), and training augmentation (flips plus rotation), so it cannot isolate the contribution of any one change.

### Part A

We evaluated the six validation-selected checkpoints on the same **3,415 retained test images**. Macro F1 gives each of the eight classes equal weight. Values below are mean ± sample standard deviation across three seeds.

| Training condition | Test accuracy (%) | Test macro F1 (%) | Test balanced accuracy (%) |
| --- | ---: | ---: | ---: |
| Without augmentation | 97.44 ± 0.17 | 97.44 ± 0.23 | 97.48 ± 0.20 |
| With augmentation | 97.08 ± 0.47 | 97.09 ± 0.40 | 97.07 ± 0.42 |

The paired changes below are the scores with augmentation minus the scores without augmentation, in percentage points (pp).

| Seed | Accuracy change (pp) | Macro F1 change (pp) | Balanced accuracy change (pp) |
| --- | ---: | ---: | ---: |
| 42 | −1.02 | −0.96 | −1.10 |
| 43 | +0.18 | +0.25 | −0.05 |
| 44 | −0.23 | −0.36 | −0.08 |

**With 20 epochs and three seeds, flips made no clear difference to macro F1.** One seed improved and two declined, with a mean paired change of **−0.35 pp**, on the same scale as the seed-to-seed spread. Balanced accuracy declined in all three pairs, with a mean paired change of −0.41 pp.

#### Limitations

Validation macro F1 fluctuated across epochs, dropping to 88.66% at epoch 15 for seed 42 with flips, so epoch-to-epoch variability can influence which checkpoint is selected. Seed 43 without flips reached its best validation macro F1 at epoch 20, so the experiment cannot establish whether a longer schedule would change the comparison.

![Learning curves for the six Part A runs](./Part%20A/results%204/runs/404efcfe5a8be877/learning_curves.png)

*Figure 4. Training loss, validation loss and validation macro F1 across the 20 epochs.*

#### Focus class · Immature granulocytes

Mean test F1 declined with flips for six classes, with the largest decreases for monocytes (−1.02 pp) and immature granulocytes (−0.78 pp). We assessed recall and precision together across the **579** true immature granulocyte test images and the models’ predictions for that class.

| Training condition | Mean recall (%) | 95% bootstrap CI |
| --- | ---: | ---: |
| Without augmentation | 93.96 | 92.29–95.51 |
| With augmentation | 94.82 | 93.32–96.26 |
| With minus without (pp) | +0.86 | −0.06 to +1.78 |

| Seed | Recall without flips | Recall with flips | Recall change (pp) | Precision without flips | Precision with flips |
| --- | ---: | ---: | ---: | ---: | ---: |
| 42 | 93.8% | 97.2% | +3.5 | 94.4% | 87.4% |
| 43 | 94.0% | 95.3% | +1.4 | 94.3% | 93.4% |
| 44 | 94.1% | 91.9% | −2.2 | 94.0% | 95.2% |

Recall changes are calculated before rounding. Flips traded precision for recall in this class on average. Seed 42 drove most of the net recall gain, while its precision dropped from 94.4% to 87.4% and the number of neutrophils mislabelled as immature granulocytes rose from 17 to 56. Across seeds, mean class F1 fell from 94.1% to 93.3%. The recall-change interval includes zero. It reflects test-image sampling for the three fitted seed pairs, leaving uncertainty across new training seeds unmeasured. [Per-class results](./Part%20A/results%204/runs/404efcfe5a8be877/test_per_class.csv)

![Test confusion matrices for the six Part A runs](./Part%20A/results%204/runs/404efcfe5a8be877/test_confusion_matrices.png)

*Figure 5. Columns show seeds 42, 43 and 44. The top row shows runs without augmentation, and the bottom row shows runs with augmentation.*

### Part B · Evaluation, Validation and Critical Analysis

#### Overall performance

We evaluated both ResNet-18 configurations on the same duplicate-cleaned test set of 3,415 images. Results are reported as mean ± standard deviation across three random seeds.

| Model configuration | Accuracy (%) | Macro precision (%) | Macro recall (%) | Macro F1 (%) |
| --- | ---: | ---: | ---: | ---: |
| Frozen ResNet-18 | 88.97 ± 0.22 | 89.93 ± 0.30 | 87.06 ± 0.88 | 88.11 ± 0.60 |
| Fine-tuned ResNet-18 | 98.81 ± 0.02 | 98.98 ± 0.04 | 98.84 ± 0.01 | 98.91 ± 0.02 |

Fine-tuning improved test accuracy by 9.84 percentage points and macro F1 by 10.80 percentage points. The low standard deviations across the three runs indicate consistent performance. Overall, adapting the pretrained backbone to BloodMNIST substantially improved classification compared with training only the final classification layer.

A paired bootstrap analysis using 2,000 resamples further supported this improvement. The mean accuracy difference between the fine-tuned and frozen models was 9.82 percentage points (95% CI: 8.87–10.80), while the macro F1 difference was 10.79 percentage points (95% CI: 9.75–11.84). Both confidence intervals were above zero, supporting the observed improvement with fine-tuning.

![Training and validation loss curves for frozen and fine-tuned ResNet-18](./Part_B_ResNet18_BloodMNIST/figures/loss_curves_comparison.png)

*Figure 6. Training and validation loss curves for frozen and fine-tuned ResNet-18 across three random seeds over 10 epochs.*

#### Validation and class-wise analysis

For each run, we selected the checkpoint with the highest validation accuracy and reserved the test set for final evaluation. We used accuracy, macro precision, macro recall and macro F1 to assess overall and class-balanced performance.

The fine-tuned model achieved improved performance across all eight classes. However, the confusion matrices revealed that some visually similar cell types remained challenging. The most frequent error was neutrophils classified as immature granulocytes (51 errors across three seeds), followed by immature granulocytes classified as neutrophils (21 errors). Other recurring errors included monocytes classified as immature granulocytes (11) and erythroblasts classified as immature granulocytes (9).

These errors indicate that the distinction between neutrophils and immature granulocytes remained particularly challenging. The 51 neutrophil-to-immature-granulocyte errors represented approximately 2.56% of pooled true neutrophil test instances across the three runs, while the reverse errors represented approximately 1.21% of pooled true immature-granulocyte test instances.

![Aggregated confusion matrix for fine-tuned ResNet-18 across three random seeds](./Part_B_ResNet18_BloodMNIST/figures/aggregated_finetuned_confusion_matrix.png)

*Figure 7. Aggregated confusion matrix for the fine-tuned ResNet-18 across seeds 42, 43 and 44. Rows represent true classes and columns represent predicted classes.*

#### Focus-class analysis: Immature granulocytes

We examined immature granulocyte recall separately because of its visual similarity to other granulocyte types.

| Model configuration | Mean recall (%) | 95% bootstrap CI |
| --- | ---: | ---: |
| Frozen ResNet-18 | 84.80 | 81.98–87.56 |
| Fine-tuned ResNet-18 | 98.39 | 97.58–99.08 |

Fine-tuning improved immature granulocyte recall by 13.59 percentage points. This demonstrates a substantial improvement in identifying the focus class, although some confusion with neutrophils remained.

#### Critical analysis and limitations

Despite its strong test performance, the model has several limitations:

- **Dataset generalisation:** BloodMNIST is a benchmark dataset, and performance on it does not guarantee similar results on images from other hospitals, laboratories or microscopy systems. External validation is required.

- **Patient-level independence:** Patient identifiers were unavailable, so we could not verify whether images from the same patient appeared across different dataset splits.

- **Near-duplicate images:** The initial audit identified five potential near-twin pairs between the training and testing sets. Pixel-level comparison confirmed that all five were exact duplicates, which were removed during the duplicate-removal procedure. Patient-level or source-level overlap could not be verified because the dataset does not provide patient or source identifiers.

- **Class similarity:** Remaining confusion between neutrophils and immature granulocytes suggests that visually similar cell categories are still challenging to distinguish.

- **Pretraining limitations:** ImageNet features were originally learned from natural images rather than blood-cell microscopy. The improvement after fine-tuning suggests that adapting these features to the target dataset was important.

- **Training configuration:** The frozen and fine-tuned models used different learning rates (0.001 and 0.0001, respectively). Therefore, the observed performance difference reflects the combined training configurations and cannot be attributed exclusively to unfreezing the backbone.

- **Explainability:** Grad-CAM highlights image regions influencing predictions, but it cannot prove that the model relies on biologically meaningful features.

- **Clinical applicability:** The model has only been evaluated on a benchmark dataset and should not be considered a diagnostic tool. Expert review and independent clinical validation would be necessary before practical use.

Overall, fine-tuning ResNet-18 substantially improved classification performance and immature granulocyte recall. However, remaining class confusion, dataset limitations and the absence of external clinical validation mean that these results demonstrate strong benchmark performance rather than established clinical reliability.

#### Comparison across project experiments and reference baselines

The following table brings together the shared Baseline Model Experiments reference baselines and the two main project experiments. The Baseline Model Experiments baselines were evaluated using the original test split, whereas the project models were evaluated using the duplicate-cleaned test split.

| Experiment | Model / condition | Main approach | Test split | Accuracy (%) |
|---|---|---|---:|---:|
| Baseline Model Experiments reference | Majority-class baseline | Predicts the most frequent class | 3,421 | 19.5 |
| Baseline Model Experiments reference | Random Forest | Colour histograms and 8 × 8 image thumbnails | 3,421 | 93.4 |
| Part A | Scratch CNN without augmentation | CNN trained from scratch | 3,415 | 97.44 ± 0.17 |
| Part A | Scratch CNN with augmentation | CNN trained from scratch with horizontal and vertical flips | 3,415 | 97.08 ± 0.47 |
| Part B | Frozen ResNet-18 | ImageNet-pretrained backbone frozen; classifier trained | 3,415 | 88.97 ± 0.22 |
| Part B | Fine-tuned ResNet-18 | ImageNet-pretrained backbone and classifier fine-tuned | 3,415 | 98.81 ± 0.02 |

Part A investigated the effect of horizontal and vertical flip augmentation on a custom CNN trained from scratch, while Part B examined the effect of adapting an ImageNet-pretrained ResNet-18 to BloodMNIST by comparing frozen and fine-tuned configurations. Both project experiments used the same duplicate-cleaned dataset splits, but differed in model architecture, input resolution, preprocessing and training strategy.

The Baseline Model Experiments majority-class and Random Forest results provide additional reference points. However, they were obtained using the original test split rather than the duplicate-cleaned test split used in the final project experiments. Therefore, the results provide contextual comparisons rather than a strictly controlled head-to-head evaluation. Overall, fine-tuned ResNet-18 achieved the highest accuracy among the reported approaches, while the two project experiments investigated different aspects of CNN-based blood-cell classification.

## 6 · Explainability, ethics and clinical responsibility (5%)

### Part A

The most frequent directional error was predicting immature granulocytes for true neutrophils. Across three seeds, it occurred in **54 of 1,995** predictions on true neutrophils (2.71%) without augmentation and **94 of 1,995** (4.71%) with augmentation. Across all classes, **27 test images** were misclassified by all six runs.

![Examples of test images misclassified by all six Part A runs](./Part%20A/results%204/runs/404efcfe5a8be877/test_always_misclassified.png)

*Figure 8. Examples of test images that all six Part A runs classified incorrectly.*

Incorrect cell labels could affect clinical interpretation. BloodMNIST lacks patient demographic metadata, so we cannot determine which patient groups are underrepresented. The scratch CNN is a research and teaching tool. Qualified laboratory staff and clinicians remain responsible for interpreting blood smears.

### Part B

We used Gradient-weighted Class Activation Mapping (Grad-CAM) to examine image regions associated with predictions made by the fine-tuned ResNet-18 model. Grad-CAM was implemented using the final residual block (`layer4[-1]`) of ResNet-18. Visualisations were generated for correctly and incorrectly classified test images using the model trained with seed 42. This allowed us to qualitatively inspect the regions associated with predictions and errors.

![Grad-CAM visualisations of correctly classified blood-cell images](./Part_B_ResNet18_BloodMNIST/figures/gradcam_correct_predictions.png)

*Figure 9. Grad-CAM visualisations of correctly classified BloodMNIST test images using the fine-tuned ResNet-18 model trained with seed 42. Original images are shown alongside their corresponding heatmap overlays.*

![Grad-CAM visualisations of incorrectly classified blood-cell images](./Part_B_ResNet18_BloodMNIST/figures/gradcam_incorrect_predictions.png)

*Figure 10. Grad-CAM visualisations of incorrectly classified BloodMNIST test images using the fine-tuned ResNet-18 model trained with seed 42. Original images are shown alongside heatmap overlays highlighting regions influencing the incorrect predictions.*

We also performed a random-weight sanity check by comparing the trained model's heat map with that of a randomly initialised ResNet-18 using the same test image and target class. This provided a qualitative comparison of explanations generated with and without learned model parameters.

![Random-weight sanity check comparing trained and randomly initialised ResNet-18](./Part_B_ResNet18_BloodMNIST/figures/gradcam_random_weight_sanity_check.png)

*Figure 11. Random-weight sanity check comparing Grad-CAM visualisations from the trained and randomly initialised ResNet-18 using the same test image and target class.*

Whether the highlighted regions correspond to biologically meaningful features or clinically relevant information remains unverified.

Incorrect blood-cell classifications could affect subsequent clinical interpretation. The model is intended for research and education. It requires further evaluation using independent datasets, different patient populations, imaging systems and staining protocols. Qualified laboratory professionals and clinicians remain responsible for interpreting blood-cell images.

## 7 · Use of AI tools (5%)

For Part A, ChatGPT helped troubleshoot implementation and interpret evaluation outputs. We checked CUDA execution, the CNN output shape, the duplicate audit and the saved results against actual notebook outputs.

For Part B, ChatGPT helped explain ResNet-18 and PyTorch concepts, troubleshoot errors and structure the report. We inspected tensor shapes, training and validation outputs, checkpoints and evaluation results. We also examined Grad-CAM outputs, including a random-weight sanity check. The reported metrics come from the notebook outputs.

## 8 · Conclusion (documentation and communication, 5%)

With 20 epochs and three seeds, flips made no clear difference to macro F1 in Part A. For immature granulocytes, higher average recall came with lower precision and lower class F1.

In Part B, fine-tuning the ImageNet-pretrained ResNet-18 improved mean test accuracy from 88.97% with a frozen backbone to 98.81%. Both configurations used the same data augmentation and evaluation splits, allowing us to examine the impact of fine-tuning within the ResNet-18 setup. The fine-tuned model also achieved a higher macro F1 of 98.91%, compared with 88.11% for the frozen model.

Overall, this project demonstrated the application of CNN-based approaches to classifying eight blood-cell types using the BloodMNIST dataset. The two experiments explored different modelling strategies: training a custom CNN from scratch and applying transfer learning with an ImageNet-pretrained ResNet-18. The fine-tuned ResNet-18 achieved the highest reported test accuracy among the evaluated approaches. However, differences in architecture, input resolution, preprocessing and training strategy mean that the results do not establish a controlled comparison between scratch training and transfer learning. Despite the strong benchmark performance, remaining confusion between visually similar cell types and the lack of independent clinical validation highlight the need for further evaluation before these models could be considered for clinical applications.

### Future work

### Part B · Future work

To investigate whether data augmentation benefits a pretrained model, future experiments could compare fine-tuned ResNet-18 models trained with and without augmentation. Both configurations should use the same random seeds, dataset splits, input resolution, optimiser and training schedule so that the effect of augmentation can be evaluated more directly.
## References

1. Acevedo, A., et al. (2020). A dataset of microscopic peripheral blood cell images for development of automatic recognition systems. *Data in Brief*. https://doi.org/10.1016/j.dib.2020.105474
2. Yang, J., et al. (2023). MedMNIST v2: A large-scale lightweight benchmark for 2D and 3D biomedical image classification. *Scientific Data*. https://doi.org/10.1038/s41597-022-01721-8
3. He, K., et al. (2016). Deep residual learning for image recognition. *Proceedings of the IEEE Conference on Computer Vision and Pattern Recognition*.
4. Selvaraju, R. R., et al. (2017). Grad-CAM: Visual explanations from deep networks via gradient-based localization. *Proceedings of the IEEE International Conference on Computer Vision*.
5. PyTorch documentation. https://pytorch.org/docs/
6. Torchvision documentation. https://pytorch.org/vision/stable/
7. MedMNIST dataset. BloodMNIST 128 × 128, Zenodo record 10519652. https://doi.org/10.5281/zenodo.10519652
