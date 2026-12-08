# Pneumonia Classification and Explainable AI on Chest X-Rays

Course 7009 Explainable AI, Assignment 3.

This project trains three models to classify paediatric chest X-rays as NORMAL (0) or PNEUMONIA (1), compares them by the binary F1 score of the PNEUMONIA class, and explains the best model with two different XAI methods, Grad-CAM and LIME. The aim is to judge whether the model's decision logic is reasonable enough for a hospital to rely on.

The written analysis, including the answers to Tasks 4 and 6, is in the accompanying report. This repository holds the code and the outputs that the report refers to.

## Results

All scores come from the 624-image test set at a threshold of 0.5.

| Model | Validation F1 | Test precision | Test recall | Test specificity | Test F1 | Test macro F1 |
|---|---|---|---|---|---|---|
| M1 Logistic regression | 0.9794 | 0.7175 | 0.9897 | 0.3504 | 0.8319 | 0.6722 |
| M2 Small CNN | 0.9818 | 0.7269 | 0.9897 | 0.3803 | 0.8382 | 0.6913 |
| M3 VGG16 (pretrained) | 0.9929 | 0.7395 | 0.9974 | 0.4145 | 0.8493 | 0.7168 |

M3 was selected for explanation. Its main findings are listed below.

1. Recall is almost perfect, but specificity is low, with 137 of 234 normal images flagged as pneumonia.
2. Grad-CAM places much of the evidence for pneumonia on the image borders and on the laterality marker rather than on the lungs.
3. Masking the top and bottom 32 pixel rows of every test image corrects 90 of the 137 false positives, which suggests reliance on acquisition-related features.
4. LIME shows the evidence for NORMAL that Grad-CAM cannot display, but its surrogate fit is poor and its explanations of the positive cases are unstable across seeds.

## Repository contents

| File | Contents |
|---|---|
| `assignment3.ipynb` | Complete notebook with the outputs of the final run, executed in order from In [1] to In [31] |
| `requirements.txt` | Python packages used |
| `split_manifest.csv` | Patient-level train, validation and test split, one row per image |
| `task2_results.csv` | Model comparison metrics (report Tables 5 and 5A) |
| `task2_confusion.csv` | Test-set confusion matrices (report Table 6 and Table A1) |
| `task3_case_register.csv` | The four cases explained by both XAI methods (report Table 7) |
| `border_mask_test.csv` | Border-masking test (report Table 7A) |
| `data_checks.csv` | Duplicate and patient-overlap check |
| `lime_fit.csv` | LIME surrogate R² and local prediction per case |
| `lime_stability.csv` | LIME weight correlation and top-5 overlap across seeds |
| `gradcam_sanity.csv` | Grad-CAM model-randomisation check |
| `fig1_samples.png` to `fig5_border_mask.png` | Figures used in the report |

## Notebook structure

| Section | Cells |
|---|---|
| Task 1 Data preparation and preprocessing | In [1] to In [8] |
| Task 2 Model training and comparison | In [9] to In [17] |
| Task 3 Grad-CAM explanation of M3 | In [18] to In [20] |
| Task 5 LIME explanation of M3 | In [21] to In [24] |
| Supplementary checks S1 to S5 | In [25] to In [31] |

## How to reproduce

1. Install Python 3.14 and the packages, using the CUDA build of PyTorch if a GPU is available.

   ```bash
   pip install torch torchvision --index-url https://download.pytorch.org/whl/cu128
   pip install -r requirements.txt
   ```

2. Download the [Chest X-Ray Images (Pneumonia)](https://www.kaggle.com/datasets/paultimothymooney/chest-xray-pneumonia) dataset from Kaggle and unzip it next to the notebook, so that the following folders exist.

   ```
   archive/chest_xray/chest_xray/train
   archive/chest_xray/chest_xray/val
   archive/chest_xray/chest_xray/test
   ```

   If the data is stored elsewhere, change `DATA_ROOT` in In [1].

3. Run all cells of `assignment3.ipynb` from top to bottom. A full run takes about 15 minutes on an NVIDIA RTX 4050 Laptop GPU and recreates every CSV and figure listed above.

## Reproducibility notes

1. A fixed seed of 42 is used for Python, NumPy, PyTorch, the data split and LIME.
2. GPU convolutions are not fully deterministic, so the scores of M2 may differ slightly between runs. M3 reproduced exactly in earlier runs.
3. The model checkpoints `m2_smallcnn_best.pt` and `m3_vgg16_best.pt` are not included, because the VGG16 checkpoint (about 537 MB) exceeds the GitHub file size limit. Both are recreated by running the notebook.
4. The dataset is not included. It must be downloaded from Kaggle under its own licence.

## Environment of the reported run

Windows, Jupyter in PyCharm, Python 3.14.0, torch 2.11.0+cu128, torchvision 0.26.0+cu128, numpy 2.5.4, pandas 2.3.3, scikit-learn 1.9.1, Pillow 11.3.0, matplotlib 3.11.2, scikit-image 0.26.0 and lime 0.2.0.1, on an NVIDIA GeForce RTX 4050 Laptop GPU (6 GB).

## References

1. Kermany, D. S., Goldbaum, M., Cai, W., et al. (2018). Identifying medical diagnoses and treatable diseases by image-based deep learning. *Cell*, 172(5), 1122–1131.
2. Simonyan, K., & Zisserman, A. (2015). Very deep convolutional networks for large-scale image recognition. *ICLR*.
3. Selvaraju, R. R., Cogswell, M., Das, A., et al. (2017). Grad-CAM: Visual explanations from deep networks via gradient-based localization. *ICCV*.
4. Ribeiro, M. T., Singh, S., & Guestrin, C. (2016). "Why should I trust you?": Explaining the predictions of any classifier. *KDD*.
