#!/usr/bin/env python
# coding: utf-8

# In[18]:


get_ipython().system('pip3 install torch torchvision torchaudio')
import torch
import torch.nn as nn
import torch.optim as optim
import torchvision
from torchvision import datasets, transforms, models
# print(torch.__version__)
import os
import shutil
import random
import matplotlib.pyplot as plt
import numpy as np
from PIL import Image
from torchvision.transforms import functional as TF


# In[4]:


# ## Generate 2 folders: "Normal" and "Disease"
# image_dirs = ['/Users/p/Desktop/classification/data/data_ori/Montgomery_img', '/Users/p/Desktop/classification/data/data_ori/Scenzhen_img']
# label_dirs = ['/Users/p/Desktop/classification/data/data_ori/Montgomery_label', '/Users/p/Desktop/classification/data/data_ori/Scenzhen_label']

# # Paths to the new directories
# normal_folder = '/Users/p/Desktop/classification/data/training_set/normal'
# disease_folder = '/Users/p/Desktop/classification/data/training_set/disease'

# # mapping of filename to condition
# def create_label_mapping(label_dirs):
#     label_mapping = {}
#     for directory in label_dirs:
#         for label_file in os.listdir(directory):
#             if label_file.endswith('_0.txt'):
#                 condition = 'normal'
#             elif label_file.endswith('_1.txt'):
#                 condition = 'disease'
#             else:
#                 continue 
            
#             filename = label_file.replace('.txt', '.png')
#             label_mapping[filename] = condition
#     return label_mapping

# label_mapping = create_label_mapping(label_dirs)

# # move image files to the corresponding condition folder
# def separate_images(image_dirs, label_mapping, normal_folder, disease_folder):
#     for image_dir in image_dirs:
#         for image_file in os.listdir(image_dir):
#             if image_file.endswith('.png'):
#                 condition = label_mapping.get(image_file)
#                 if condition:
#                     source = os.path.join(image_dir, image_file)
#                     destination = os.path.join(normal_folder if condition == 'normal' else disease_folder, image_file)
#                     shutil.move(source, destination)

# # separate the images
# separate_images(image_dirs, label_mapping, normal_folder, disease_folder)


# In[5]:


# ## Generate the folder for the test dataset
# test_set_folder = '/Users/p/Desktop/classification/data/test_set'

# # move a subset of files to the test set folder
# def move_to_test_set(condition_folder, test_set_folder, percentage = 0.15):
#     # Get all files in the condition folder
#     files = [f for f in os.listdir(condition_folder) if not f.startswith('.')]
#     # Calculate the number of files to move
#     num_to_move = int(len(files) * percentage)
    
#     # Shuffle the list of files to ensure randomness
#     random.shuffle(files)
    
#     # Move the selected number of files to the test set folder
#     for file in files[:num_to_move]:
#         source = os.path.join(condition_folder, file)
#         destination = os.path.join(test_set_folder, file)
#         shutil.move(source, destination)

# move_to_test_set(normal_folder, test_set_folder)
# move_to_test_set(disease_folder, test_set_folder)


# In[6]:


# ## Generate the folder for the validation dataset
# def move_to_set(src_folder, dest_folder, percentage = 0.20):
#     # Get all files in the source folder
#     files = [f for f in os.listdir(src_folder) if os.path.isfile(os.path.join(src_folder, f))]
    
#     # Calculate the number of files to move
#     num_to_move = int(len(files) * percentage)
    
#     # Shuffle the list of files to ensure randomness
#     random.shuffle(files)
    
#     # Create the destination folder if it doesn't already exist
#     os.makedirs(dest_folder, exist_ok=True)

#     # Move the selected number of files to the destination folder
#     for file in files[:num_to_move]:
#         source = os.path.join(src_folder, file)
#         destination = os.path.join(dest_folder, file)
#         shutil.move(source, destination)

# # Paths to the folders
# normal_folder = '/Users/p/Desktop/classification/data/training_set/normal'
# disease_folder = '/Users/p/Desktop/classification/data/training_set/disease'

# # Paths to the new validation folders
# normal_val_folder = '/Users/p/Desktop/classification/data/validation_set/normal'
# disease_val_folder = '/Users/p/Desktop/classification/data/validation_set/disease'

# # Move files to the validation set for both "normal" and "disease" conditions
# move_to_set(normal_folder, normal_val_folder)
# move_to_set(disease_folder, disease_val_folder)


# In[19]:


# Define data transform for data augmentation and normalization
data_transforms = {
    'training_set': transforms.Compose([
        transforms.RandomResizedCrop(224),
        transforms.RandomHorizontalFlip(),
        transforms.RandomRotation(10),
        transforms.ToTensor(),
        transforms.Normalize([0.485, 0.456, 0.406], [0.229, 0.224, 0.225])
    ]),
    'validation_set': transforms.Compose([
        transforms.Resize(256),
        transforms.CenterCrop(224),
        transforms.ToTensor(),
        transforms.Normalize([0.485, 0.456, 0.406], [0.229, 0.224, 0.225])
    ]),
}


# In[20]:


# print("Current Working Directory:", os.getcwd())
os.listdir('/Users/p/Desktop/classification/data')
dataset_path = '/Users/p/Desktop/classification/data'

# Create data loaders
image_datasets = {x: datasets.ImageFolder(os.path.join(dataset_path, x), data_transforms[x]) for x in ['training_set', 'validation_set']}


# In[21]:


dataloaders = {x: torch.utils.data.DataLoader(image_datasets[x], batch_size = 4, shuffle = True, num_workers = 4) for x in ['training_set', 'validation_set']}
dataset_sizes = {x: len(image_datasets[x]) for x in ['training_set', 'validation_set']}
print(dataset_sizes)

class_names = image_datasets['training_set'].classes
class_names


# In[31]:


# Visualize original vs augmented images
# Get a batch of training data
inputs, classes = next(iter(dataloaders['training_set']))

fig, axes = plt.subplots(4, 2, figsize = (5, 10))
for i in range(4):
    ax_original = axes[i, 0]
    ax_augmented = axes[i, 1]
    
    # Original image
    img_path = image_datasets['training_set'].imgs[i][0]
    original_img = Image.open(img_path).convert('RGB')
    ax_original.imshow(np.array(original_img), cmap = 'gray')
    ax_original.set_title(f"Original: {class_names[classes[i]]}")
    ax_original.axis('off')
    
    # Augmented image
    augmented_img = inputs[i]
    show_dataloaders_image(augmented_img, ax = ax_augmented)
    ax_augmented.set_title(f"Augmented: {class_names[classes[i]]}")
    ax_augmented.axis('off')

plt.tight_layout()
plt.show()


# In[32]:


# Load the pre-trained ResNet-18 model
model = models.resnet18(pretrained = True)

# Freeze all layers except the fully connected layer (final classification layer)
for name, param in model.named_parameters():
    if 'fc' in name: # Unfreeze fully connected layer
        param.requires_grad = True
    else:
        param.requires_grad = False

# Define the loss function and optimizer
criterion = nn.CrossEntropyLoss()
optimizer = optim.SGD(model.parameters(), lr = 0.001, momentum = 0.9)

# Move the model to GPU if available
device = torch.device("cuda:0" if torch.cuda.is_available() else "cpu")
model = model.to(device)


# In[41]:


# Training loop
get_ipython().system('pip install -U scikit-learn')
from sklearn.metrics import roc_auc_score, roc_curve

num_epochs = 15

# Metrics storage
history = {
    'train_loss': [],
    'train_acc': [],
    'val_loss': [],
    'val_acc': [],
    'val_sensitivity': [],
    'val_specificity': [],
    'val_aucroc': [],
    'val_fpr': [],
    'val_tpr': []
}

for epoch in range(num_epochs):
    for phase in ['training_set', 'validation_set']:
        if phase == 'training_set':
            model.train()
        else:
            model.eval()

        running_loss = 0.0
        running_corrects = 0
        TP = TN = FP = FN = 0
        all_labels = []
        all_probs = []
        
        for inputs, labels in dataloaders[phase]:
            inputs = inputs.to(device)
            labels = labels.to(device)

            optimizer.zero_grad()

            with torch.set_grad_enabled(phase == 'training_set'):
                outputs = model(inputs)
                probs = torch.sigmoid(outputs)  # assuming binary classification, get probabilities
                _, preds = torch.max(outputs, 1)
                loss = criterion(outputs, labels)

                if phase == 'training_set':
                    loss.backward()
                    optimizer.step()

            running_loss += loss.item() * inputs.size(0)
            running_corrects += torch.sum(preds == labels.data)

            # For calculating sensitivity and specificity
            if phase == 'validation_set':
                TP += ((preds == 1) & (labels == 1)).sum().item()
                TN += ((preds == 0) & (labels == 0)).sum().item()
                FP += ((preds == 1) & (labels == 0)).sum().item()
                FN += ((preds == 0) & (labels == 1)).sum().item()
                all_labels.append(labels)
                all_probs.append(probs.detach())

        epoch_loss = running_loss / dataset_sizes[phase]
        epoch_acc = running_corrects.double() / dataset_sizes[phase]
        
        if phase == 'training_set':
            history['train_loss'].append(epoch_loss)
            history['train_acc'].append(epoch_acc.item())
            print(f'Epoch {epoch + 1}/{num_epochs}; {phase} Loss: {epoch_loss:.4f} Accuracy: {epoch_acc:.4f}')
        else:
            sensitivity = TP / (TP + FN) if TP + FN > 0 else 0
            specificity = TN / (TN + FP) if TN + FP > 0 else 0
            FPR, TPR, _ = roc_curve(torch.cat(all_labels).cpu().numpy(), torch.cat(all_probs).cpu().numpy()[:, 1])
            aucroc = roc_auc_score(torch.cat(all_labels).cpu().numpy(), torch.cat(all_probs).cpu().numpy()[:, 1])

            history['val_loss'].append(epoch_loss)
            history['val_acc'].append(epoch_acc.item())
            history['val_sensitivity'].append(sensitivity)
            history['val_specificity'].append(specificity)
            history['val_aucroc'].append(aucroc)
            history['val_fpr'].append(FPR)
            history['val_tpr'].append(TPR)
        
            print(f'Epoch {epoch + 1}/{num_epochs}; {phase} Loss: {epoch_loss:.4f} Accuracy: {epoch_acc:.4f} Sensitivity: {sensitivity:.4f} Specificity: {specificity:.4f} AUC ROC: {aucroc:.4f}')

print('Training complete')


# In[43]:


# Plot the metrics
plt.style.use('ggplot')

fig, axs = plt.subplots(3, 2, figsize = (15, 15))
fig.suptitle('Training and Validation Metrics Over Epochs')

# Assign each plot to a position in the grid
axs[0, 0].plot(history['train_loss'], label = 'Training Loss')
axs[0, 0].plot(history['val_loss'], label = 'Validation Loss')
axs[0, 0].set_title('Loss')
axs[0, 0].legend()
axs[0, 0].set_ylim([0, 1])

axs[0, 1].plot(history['train_acc'], label = 'Training Accuracy')
axs[0, 1].plot(history['val_acc'], label = 'Validation Accuracy')
axs[0, 1].set_title('Accuracy')
axs[0, 1].legend()
axs[0, 1].set_ylim([0, 1])

axs[1, 0].plot(history['val_sensitivity'], label = 'Sensitivity')
axs[1, 0].set_title('Sensitivity')
axs[1, 0].legend()
axs[1, 0].set_ylim([0, 1])

axs[1, 1].plot(history['val_specificity'], label = 'Specificity')
axs[1, 1].set_title('Specificity')
axs[1, 1].legend()
axs[1, 1].set_ylim([0, 1])

axs[2, 0].plot(history['val_aucroc'], label = 'AUC ROC')
axs[2, 0].set_title('AUC ROC')
axs[2, 0].legend()
axs[2, 0].set_ylim([0, 1])

# Plotting the ROC Curve
fpr = history['val_fpr'][-1]
tpr = history['val_tpr'][-1]
axs[2, 1].plot(fpr, tpr, label = f'ROC Curve (AUC = {history["val_aucroc"][-1]:.2f})')
axs[2, 1].plot([0, 1], [0, 1], 'k--')  # Dashed diagonal
axs[2, 1].set_title('ROC Curve')
axs[2, 1].set_xlabel('False Positive Rate')
axs[2, 1].set_ylabel('True Positive Rate')
axs[2, 1].legend()
axs[2, 1].set_ylim([0, 1])

plt.tight_layout()
plt.show()

# Print average scores
print("Average Training Accuracy:", sum(history['train_acc']) / num_epochs)
print("Average Validation Accuracy:", sum(history['val_acc']) / num_epochs)
print("Average Sensitivity:", sum(history['val_sensitivity']) / num_epochs)
print("Average Specificity:", sum(history['val_specificity']) / num_epochs)
print("Average AUC ROC:", sum(history['val_aucroc']) / num_epochs)


# In[44]:


# Save the model
torch.save(model.state_dict(), 'classification_model.pth')


# In[47]:


# Classification on test set
# Load the saved model
model = models.resnet18(pretrained = True)
model.fc = nn.Linear(model.fc.in_features, 1000) # Adjust to match the original model's output units
model.load_state_dict(torch.load('classification_model.pth'))
model.eval()

# Create new model with the correct final layer
new_model = models.resnet18(pretrained = True)
new_model.fc = nn.Linear(new_model.fc.in_features, 2) # Adjust to match the desired output units

# Copy weights and biases from the loaded model to the new model
new_model.fc.weight.data = model.fc.weight.data[0:2]
new_model.fc.bias.data = model.fc.bias.data[0:2]


# In[48]:


test_image_path = '/Users/p/Desktop/classification/data/test_set'

preprocess = transforms.Compose([
    transforms.Resize(256),
    transforms.CenterCrop(224),
    transforms.ToTensor(),
    transforms.Normalize([0.485, 0.456, 0.406], [0.229, 0.224, 0.225])
])

predictions = []
true_labels = []
file_paths = []


# In[49]:


# Process each file in the test set directory
for filename in os.listdir(test_image_path):
    if filename.endswith('.png'):
        file_path = os.path.join(test_image_path, filename)
        image = Image.open(file_path).convert('RGB')  # Ensure RGB format
        input_tensor = preprocess(image)
        input_batch = input_tensor.unsqueeze(0)  # Create a batch

        with torch.no_grad():
            output = model(input_batch)
        
        # Get the predicted class
        _, predicted_class = output.max(1)
        predictions.append(predicted_class.item())
        
        # Determine true class based on filename
        true_class = 0 if filename.endswith('_0.png') else 1
        true_labels.append(true_class)
        file_paths.append(file_path)  # Save path for visualization

# Mapping from class index to class name
class_names = ['normal', 'disease']


# In[62]:


# Randomly select some images to visualize
# Define transformations for consistent sizing without altering image content
transform_display = transforms.Compose([
    transforms.Resize(256),
    transforms.CenterCrop(224)
])

num_samples = 4
indices = np.random.choice(len(predictions), num_samples, replace = False)

# Visualize the selected images
fig, axes = plt.subplots(2, 2, figsize = (7, 7))
axes = axes.ravel()  # Flatten the 2x2 array to easily index it

for i, idx in enumerate(indices):
    # Apply resizing and center cropping to the image for consistent display dimensions
    img_path = file_paths[idx]
    image = Image.open(img_path).convert('L')  # Convert to grayscale if not already
    image = transform_display(image)  # Apply the transform

    axes[i].imshow(image, cmap='gray')  # Display the image in grayscale
    axes[i].axis('off')  # Hide the axes
    predicted_class_name = class_names[predictions[idx]]
    true_class_name = class_names[true_labels[idx]]
    axes[i].set_title(f'Pred: {predicted_class_name}\nTrue: {true_class_name}', fontsize = 10)

plt.tight_layout()
plt.show()


# In[ ]:





# In[ ]:




