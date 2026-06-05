# 03 Acceleration Reconstruction

This folder contains an MRI undersampling and reconstruction notebook. It evaluates reconstruction in both image space and k-space using 3D U-Net style models.

## File

- `mri_undersampled_reconstruction_unet3d.ipynb`: builds undersampling masks, prepares image/k-space data, trains image-domain and k-space-domain 3D U-Net reconstruction models, and compares reconstruction metrics.

## Notes

Set `dataset_root`, `image_model_path`, and `kspace_model_path` near the top of the notebook before rerunning.
