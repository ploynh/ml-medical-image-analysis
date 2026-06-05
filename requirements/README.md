# Requirements Notes

These files list the main libraries used across the coursework. They are intentionally lightweight because the assignments were completed in different environments, including Google Colab and local notebooks.

Use them as a starting point rather than exact reproducible lock files.

## Files

- `pytorch_classification.txt`: packages mainly used by the classification scripts and the PyTorch group project notebook.
- `tensorflow_segmentation_reconstruction.txt`: packages mainly used by the segmentation, MRI reconstruction, Kaggle challenge, and Keras group project notebooks.

## Suggested Use

Create a fresh environment for one assignment group at a time. Mixing all deep learning packages into one environment can lead to version conflicts, especially between TensorFlow/Keras, MONAI, and older notebook code.

Some notebooks include Google Colab helper code such as `from google.colab import drive` or notebook cells that run `pip install ...`. Those are runtime/setup conveniences and are not listed as normal package requirements here. If running locally, replace Colab drive paths with local dataset paths.
