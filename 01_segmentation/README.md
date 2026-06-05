# 01 Segmentation

This folder contains segmentation assignment notebooks. The experiments focus on 3D medical image segmentation with a VGG16-backed 3D U-Net, Dice-based losses, and augmentation variants.

## Files

- `unet3d_vgg16_no_aug.ipynb`: baseline 3D U-Net experiment without augmentation.
- `unet3d_vgg16_simpleitk_aug.ipynb`: 3D U-Net experiment using SimpleITK augmentation.
- `unet3d_vgg16_simpleitk_aug_dropout.ipynb`: SimpleITK augmentation plus dropout model tweak.
- `unet3d_vgg16_monai_aug.ipynb`: 3D U-Net experiment using MONAI augmentation.

## Notes

The notebooks use placeholder dataset and model paths. Set `dataset_root` and `model_output_path` near the top of each notebook before running.
