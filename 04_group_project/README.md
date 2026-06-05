# 04 Group Project

This folder contains the group project notebooks from the course. The experiments focus on breast ultrasound segmentation and benign/malignant/normal classification.

## Files

- `keras_resnet50_breast_classification.ipynb`: Keras ResNet50 classifier using mask-overlay image inputs.
- `keras_attention_unet_resnet50_gradcam.ipynb`: Keras pipeline with attention U-Net segmentation, ResNet50 classification, and Grad-CAM exploration.
- `pytorch_attention_unet_joint_segmentation_classification.ipynb`: PyTorch joint model that combines attention U-Net segmentation with classification loss.

## Notes

Set `dataset_root` and any model output paths near the top of each notebook before rerunning. These notebooks represent project iterations rather than a single finalized software pipeline.
