# Code Cleanup Review

This review reflects the refined files currently in `01_segmentation/` through `05_kaggle_challenge/`.

## Overall Result

The current filenames are appropriate and match the tasks much better than the earlier names. The repository now reads as a clear coursework portfolio.

## File Naming Check

### `01_segmentation/`

- `unet3d_vgg16_no_aug.ipynb`: matches a 3D U-Net/VGG16-style segmentation experiment without augmentation.
- `unet3d_vgg16_simpleitk_aug.ipynb`: matches a 3D U-Net/VGG16-style segmentation experiment using SimpleITK augmentation.
- `unet3d_vgg16_simpleitk_aug_dropout.ipynb`: matches the SimpleITK augmentation experiment with dropout/model tweak.
- `unet3d_vgg16_monai_aug.ipynb`: matches a 3D U-Net/VGG16-style segmentation experiment using MONAI augmentation.

### `02_classification/`

The AlexNet filenames match the inspected model setup:

- `alexnet_no_pretrain_no_aug_adam.py`
- `alexnet_no_pretrain_with_aug_adam.py`
- `alexnet_pretrained_no_aug_adam.py`
- `alexnet_pretrained_with_aug_adam.py`

The ResNet18 filenames also match the main inspected training setup:

- `resnet18_no_pretrain_no_aug_adam.py`
- `resnet18_no_pretrain_with_aug_adam.py`
- `resnet18_pretrained_no_aug_adam.py`
- `resnet18_pretrained_with_aug_adam.py`
- `resnet18_pretrained_with_aug_sgd.py`

Small note: `resnet18_pretrained_with_aug_adam.py` also creates a non-pretrained model later in the load/evaluation section. This is acceptable if it is only for loading saved weights or adapting the final layer, but the training section should remain the main source for the filename.

### `03_acceleration_reconstruction/`

- `mri_undersampled_reconstruction_unet3d.ipynb`: matches MRI undersampling and reconstruction with 3D U-Net style models.

### `04_group_project/`

- `keras_attention_unet_resnet50_gradcam.ipynb`: matches the Keras pipeline combining attention U-Net segmentation, ResNet50 classification, and Grad-CAM.
- `keras_resnet50_breast_classification.ipynb`: matches the Keras ResNet50 breast ultrasound classification workflow.
- `pytorch_attention_unet_joint_segmentation_classification.ipynb`: matches the PyTorch joint segmentation/classification model.

### `05_kaggle_challenge/`

- `kaggle_mri_reconstruction_unet_submission.ipynb`: matches the Kaggle-style MRI reconstruction workflow and submission generation.

## Remaining Recommendations

1. Keep the current filenames.
2. Keep notebooks as `.ipynb` and classification files as `.py`.
3. Keep placeholder paths like `path/to/...`; they are more GitHub-friendly than personal local paths.
4. Do not upload datasets, Kaggle data, private medical images, or trained model weights unless sharing is allowed.
5. Consider clearing notebook outputs only if GitHub diffs become too noisy. If outputs show useful visual results, keeping them is acceptable.
6. If you later want to make the code more runnable, the next step would be path/config cleanup, not changing file types.

## Commented Code Guidance

Delete commented-out code only when it is inactive old code, duplicated model setup, or old notebook export markers. Keep comments that explain the purpose of the experiment, model choice, metric, or path setup.
