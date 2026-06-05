# 05 Kaggle Challenge

This folder contains the Kaggle challenge notebook used for the class final competition/exam. The workflow is an MRI-style reconstruction task rather than a semantic segmentation task.

## File

- `kaggle_mri_reconstruction_unet_submission.ipynb`: loads train/label/test NumPy arrays, trains a 2D U-Net reconstruction model with RMSE loss, predicts the test set, and writes the submission CSV.

## Notes

Set `dataset_root`, `model_output_path`, and `submission_path` near the top of the notebook before rerunning. Kaggle-provided data files and competition-specific formats are not included in this repository.
