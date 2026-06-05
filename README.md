# ML for Medical Image Analysis

This repository contains coursework and project code from an undergraduate class on machine learning for medical image analysis. It is organized as a readable course portfolio rather than a production software package.

The work covers segmentation, classification, MRI reconstruction/acceleration, a group project, and a Kaggle-style final challenge. Most files were originally completed as class notebooks or assignment scripts, so some code may require dataset paths or environment adjustments before rerunning.

## Repository Structure

| Folder | Contents |
| --- | --- |
| `01_segmentation/` | 3D medical image segmentation experiments using VGG16-backed 3D U-Net variants, SimpleITK augmentation, MONAI augmentation, dropout, and Dice-based losses. |
| `02_classification/` | Chest X-ray classification experiments using AlexNet and ResNet18, comparing pretrained weights, augmentation, and optimizer choices. |
| `03_acceleration_reconstruction/` | MRI undersampling and reconstruction notebook using image-domain and k-space 3D U-Net style reconstruction. |
| `04_group_project/` | Breast ultrasound group project notebooks combining segmentation, classification, attention U-Net, ResNet50, Grad-CAM, and a joint PyTorch model. |
| `05_kaggle_challenge/` | Kaggle-style MRI reconstruction final challenge notebook using a 2D U-Net and submission generation. |
| `requirements/` | Lightweight dependency notes grouped by assignment type. |
| `docs/` | GitHub presentation notes, code cleanup notes, and a visual repository map. |

```text
ml-medical-image-analysis/
├── README.md
├── 01_segmentation/
│   ├── README.md
│   ├── unet3d_vgg16_no_aug.ipynb
│   ├── unet3d_vgg16_simpleitk_aug.ipynb
│   ├── unet3d_vgg16_simpleitk_aug_dropout.ipynb
│   └── unet3d_vgg16_monai_aug.ipynb
├── 02_classification/
│   ├── README.md
│   ├── alexnet/
│   │   ├── alexnet_no_pretrain_no_aug_adam.py
│   │   ├── alexnet_no_pretrain_with_aug_adam.py
│   │   ├── alexnet_pretrained_no_aug_adam.py
│   │   └── alexnet_pretrained_with_aug_adam.py
│   └── resnet/
│       ├── resnet18_no_pretrain_no_aug_adam.py
│       ├── resnet18_no_pretrain_with_aug_adam.py
│       ├── resnet18_pretrained_no_aug_adam.py
│       ├── resnet18_pretrained_with_aug_adam.py
│       └── resnet18_pretrained_with_aug_sgd.py
├── 03_acceleration_reconstruction/
│   ├── README.md
│   └── mri_undersampled_reconstruction_unet3d.ipynb
├── 04_group_project/
│   ├── README.md
│   ├── keras_attention_unet_resnet50_gradcam.ipynb
│   ├── keras_resnet50_breast_classification.ipynb
│   └── pytorch_attention_unet_joint_segmentation_classification.ipynb
├── 05_kaggle_challenge/
│   ├── README.md
│   └── kaggle_mri_reconstruction_unet_submission.ipynb
├── requirements/
│   ├── README.md
│   ├── pytorch_classification.txt
│   └── tensorflow_segmentation_reconstruction.txt
└── docs/
    ├── code_cleanup_review.md
    ├── github_recommendations.md
    └── repo_structure_visual.html
```

## Topics Covered

- Medical image segmentation
- Chest X-ray classification
- Data augmentation
- Transfer learning and pretrained models
- MRI undersampling, acceleration, and reconstruction
- Model evaluation using accuracy, sensitivity, specificity, ROC AUC, Dice coefficient, IoU, and reconstruction losses
- Course project and Kaggle-style competition workflows

## Notes About Running the Code

This repository does not include the medical image datasets used in the class. Some notebooks and scripts contain placeholder paths such as `path/to/...`; these should be updated before rerunning.

The code uses a mix of Python notebooks and scripts because different assignments were completed in different formats. Notebooks are kept for work that depended on interactive exploration, visualization, or Colab execution. Python scripts are kept for classification experiments that are easier to compare across model settings.

For rerunning code, see the lightweight dependency notes in `requirements/`. They are not exact environment lock files, but they list the main packages used by each part of the coursework.

## File Format Notes

Both `.ipynb` and `.py` files are intentional:

- `.ipynb` is useful for assignments with visual outputs, step-by-step experimentation, and Google Colab workflows.
- `.py` is useful for classification experiments that are script-like and easy to compare across model settings.

For this repository, clear folder organization and descriptive filenames are more useful than forcing every file into the same format.

## Tools and Libraries Used

The coursework uses libraries such as:

- PyTorch and TorchVision
- TensorFlow/Keras
- MONAI
- segmentation-models-3D
- NumPy, pandas, matplotlib, seaborn
- scikit-learn
- OpenCV
- nibabel, SimpleITK, patchify
- Grad-CAM tooling through `tf-explain`

Exact versions are not pinned because this repository is intended as a coursework archive. If rerunning the experiments, it is best to recreate the environment for one assignment group at a time.

## What I Practiced

- Preparing medical image datasets for model training
- Comparing augmentation vs no augmentation
- Comparing pretrained vs non-pretrained models
- Training segmentation and reconstruction models
- Evaluating classification, segmentation, and reconstruction outputs
- Iterating on model design for assignments, a group project, and a Kaggle-style challenge

## Limitations

- Datasets, Kaggle files, and trained model weights are not included.
- Paths may need to be updated before running notebooks or scripts.
- The code is organized for readability as a class portfolio, not as a reusable ML package.
- Some notebooks may require dependency or environment adjustments before rerunning.

## Visual Overview

A simple visual map of the repository is available at `docs/repo_structure_visual.html`.

## Cleanup Notes

Code-level cleanup recommendations are documented in `docs/code_cleanup_review.md`.

## Repository Status

This is a cleaned and reorganized archive of class assignments and projects. The goal is to make the work easier to browse on GitHub while keeping the original coursework recognizable.
