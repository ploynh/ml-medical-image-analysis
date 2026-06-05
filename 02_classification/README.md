# 02 Classification

This folder contains chest X-ray classification experiments using AlexNet and ResNet18. The scripts compare augmentation, pretrained weights, and optimizer choices.

## Structure

- `alexnet/`: AlexNet experiments with and without pretrained weights and augmentation.
- `resnet/`: ResNet18 experiments with and without pretrained weights, augmentation, and an SGD optimizer comparison.

## Files

### AlexNet

- `alexnet/alexnet_pretrained_with_aug_adam.py`
- `alexnet/alexnet_pretrained_no_aug_adam.py`
- `alexnet/alexnet_no_pretrain_with_aug_adam.py`
- `alexnet/alexnet_no_pretrain_no_aug_adam.py`

### ResNet18

- `resnet/resnet18_pretrained_with_aug_adam.py`
- `resnet/resnet18_pretrained_with_aug_sgd.py`
- `resnet/resnet18_pretrained_no_aug_adam.py`
- `resnet/resnet18_no_pretrain_with_aug_adam.py`
- `resnet/resnet18_no_pretrain_no_aug_adam.py`

## Experiment Themes

- Normal vs disease image classification
- Dataset preparation using image folders
- Data augmentation vs no augmentation
- Pretrained ImageNet weights vs training without pretrained weights
- Optimizer comparisons for pretrained ResNet experiments
- Evaluation using accuracy, sensitivity, specificity, ROC AUC, and confusion matrices

## Notes

These files use placeholder dataset paths. Set `dataset_path = 'path/to/your/dataset'` before rerunning.
