#!/usr/bin/env python
# coding: utf-8

# In[1]:


get_ipython().system('pip3 install torch torchvision torchaudio')
import torch
import torch.nn as nn
import torch.optim as optim
import torchvision
from torchvision import datasets, transforms, models

import os
import shutil
import random
import matplotlib.pyplot as plt
import numpy as np
from PIL import Image
from torchvision.transforms import functional as TF

get_ipython().system('pip install -U scikit-learn')
from sklearn.metrics import accuracy_score, recall_score, roc_auc_score, roc_curve, confusion_matrix, auc


# In[2]:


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


# In[3]:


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


# In[4]:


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


# In[5]:


def set_seed(seed_value = 42):
    random.seed(seed_value)  # Python random module
    np.random.seed(seed_value)  # Numpy module
    torch.manual_seed(seed_value)  # PyTorch
    torch.cuda.manual_seed(seed_value)  # PyTorch, for GPU
    torch.cuda.manual_seed_all(seed_value)  # PyTorch, if using multi-GPU
    torch.backends.cudnn.deterministic = True  # PyTorch, for consistent results on the cuDNN backend
    torch.backends.cudnn.benchmark = False  # Disable this if you need more reproducibility
    os.environ['PYTHONHASHSEED'] = str(seed_value)  # Environment variable

set_seed(42)


# In[6]:


# Define data transform for data augmentation and normalization
data_transforms = {
    'training_set': transforms.Compose([
#         transforms.RandomResizedCrop(224),
#         transforms.RandomHorizontalFlip(),
#         transforms.RandomRotation(10),
        transforms.Resize(256),
        transforms.CenterCrop(224),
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


# In[7]:


# print("Current Working Directory:", os.getcwd())
# os.listdir('/Users/p/Desktop/classification/data')
dataset_path = '/Users/p/Desktop/classification/data'

# Create data loaders
image_datasets = {x: datasets.ImageFolder(os.path.join(dataset_path, x), data_transforms[x]) for x in ['training_set', 'validation_set']}


# In[8]:


dataloaders = {x: torch.utils.data.DataLoader(image_datasets[x], batch_size = 4, shuffle = True, num_workers = 4) for x in ['training_set', 'validation_set']}
dataset_sizes = {x: len(image_datasets[x]) for x in ['training_set', 'validation_set']}
print(dataset_sizes)

class_names = image_datasets['training_set'].classes
class_names


# In[9]:


# # Visualize original vs augmented images
# # Define the function to show data loader images
# def show_dataloaders_image(tensor, ax = None):
#     # Function to display an image tensor after denormalization
#     tensor = tensor.cpu().numpy().transpose((1, 2, 0))
#     mean = np.array([0.485, 0.456, 0.406])
#     std = np.array([0.229, 0.224, 0.225])
#     tensor = std * tensor + mean
#     tensor = np.clip(tensor, 0, 1)
    
#     if ax is None:
#         fig, ax = plt.subplots()
        
#     ax.imshow(tensor)
#     ax.axis('off')
    
# # Get a batch of training data
# inputs, classes = next(iter(dataloaders['training_set']))

# fig, axes = plt.subplots(4, 2, figsize = (5, 10))
# for i in range(4):
#     ax_original = axes[i, 0]
#     ax_augmented = axes[i, 1]
    
#     # Original image
#     img_path = image_datasets['training_set'].imgs[i][0]
#     original_img = Image.open(img_path).convert('RGB')
#     ax_original.imshow(np.array(original_img), cmap = 'gray')
#     ax_original.set_title(f"Original: {class_names[classes[i]]}", fontsize = 10)
#     ax_original.axis('off')
    
#     # Augmented image
#     augmented_img = inputs[i]
#     show_dataloaders_image(augmented_img, ax = ax_augmented)
#     ax_augmented.set_title(f"Augmented: {class_names[classes[i]]}", fontsize = 10)
#     ax_augmented.axis('off')

# plt.tight_layout()
# plt.show()


# In[10]:


# # Load the pre-trained ResNet-18 model
# model = models.resnet18(pretrained = False)

# # Freeze all layers except the fully connected layer (final classification layer)
# for name, param in model.named_parameters():
#     if 'fc' in name: # Unfreeze fully connected layer
#         param.requires_grad = True
#     else:
#         param.requires_grad = False

# # Define the loss function and optimizer
# criterion = nn.CrossEntropyLoss()
# optimizer = optim.Adam(model.fc.parameters(), lr = 0.0001, weight_decay = 1e-5)
# # optimizer = optim.SGD(model.parameters(), lr = 0.001, momentum = 0.9)

# # Add a scheduler to decrease the learning rate over time
# scheduler = optim.lr_scheduler.StepLR(optimizer, step_size = 7, gamma = 0.1)

# # Replace the final fully connected layer with one that outputs a single value
# num_ftrs = model.fc.in_features
# model.fc = nn.Linear(num_ftrs, 1)  # Outputs one probability for binary classification

# # Combines sigmoid and binary cross-entropy loss
# criterion = nn.BCEWithLogitsLoss()

# # Move the model to GPU if available
# device = torch.device("cuda:0" if torch.cuda.is_available() else "cpu")
# model = model.to(device)


# In[11]:


# Load the pre-trained AlexNet model
model = models.alexnet(pretrained = False)

# Freeze all layers except the classifier layers
for param in model.features.parameters():
    param.requires_grad = False

model.classifier[6] = nn.Linear(4096, 1)  # Adjust for binary classification

# Define the loss function and optimizer
criterion = nn.BCEWithLogitsLoss()  # Combines sigmoid and binary cross-entropy loss
optimizer = torch.optim.Adam(model.classifier.parameters(), lr = 0.0001)

# Add a scheduler to decrease the learning rate over time
scheduler = optim.lr_scheduler.StepLR(optimizer, step_size = 7, gamma = 0.1)

# Replace the final fully connected layer with one that outputs a single value
num_ftrs = model.classifier[6].in_features
model.classifier[6] = nn.Linear(num_ftrs, 1)  # Outputs one probability for binary classification

# Combines sigmoid and binary cross-entropy loss
criterion = nn.BCEWithLogitsLoss()

# Move the model to GPU if available
device = torch.device("cuda:0" if torch.cuda.is_available() else "cpu")
model = model.to(device)


# In[12]:


# Training loop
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
            
            # Forward pass
            with torch.set_grad_enabled(phase == 'training_set'):
                outputs = model(inputs)
                outputs = outputs.squeeze(1)  # Squeeze the outputs to remove extra dimension
                probs = torch.sigmoid(outputs)  # assuming binary classification, get probabilities
                preds = outputs > 0
                loss = criterion(outputs, labels.float())
                
                # Backward + optimize only if in traning phase
                if phase == 'training_set':
                    loss.backward()
                    optimizer.step()

            running_loss += loss.item() * inputs.size(0)
            running_corrects += torch.sum(preds == labels.data)

            # For validation phase, accumulate true labels and probabilities
            if phase == 'validation_set':
                TP += torch.sum((preds == 1) & (labels == 1)).item()
                TN += torch.sum((preds == 0) & (labels == 0)).item()
                FP += torch.sum((preds == 1) & (labels == 0)).item()
                FN += torch.sum((preds == 0) & (labels == 1)).item()
                all_labels.append(labels.cpu().numpy())
                all_probs.append(probs.detach().cpu().numpy())
            
        epoch_loss = running_loss / dataset_sizes[phase]
        epoch_acc = running_corrects.double() / dataset_sizes[phase]
        
        if phase == 'training_set':
            history['train_loss'].append(epoch_loss)
            history['train_acc'].append(epoch_acc.item())
            print(f'Epoch {epoch + 1}/{num_epochs}; {phase} Loss: {epoch_loss:.4f} Accuracy: {epoch_acc:.4f}')
        else:
            # Flatten the true labels and predicted probabilities for the entire epoch
            all_labels = np.concatenate(all_labels)
            all_probs = np.concatenate(all_probs)

            # Ensure there are positive cases in the dataset to calculate sensitivity
            sensitivity = TP / (TP + FN) if TP + FN > 0 else 0
            specificity = TN / (TN + FP) if TN + FP > 0 else 0
    
            # Calculate the ROC curve and AUC
            fpr, tpr, thresholds = roc_curve(all_labels, all_probs)
            roc_auc = auc(fpr, tpr)

            # Store metrics for the epoch
            history['val_loss'].append(epoch_loss)
            history['val_acc'].append(epoch_acc.item())
            history['val_sensitivity'].append(sensitivity)
            history['val_specificity'].append(specificity)
            history['val_aucroc'].append(roc_auc)
            history['val_fpr'].append(fpr.tolist())  # Convert to list for storage
            history['val_tpr'].append(tpr.tolist())  # Convert to list for storage
            
            print(f'Epoch {epoch + 1}/{num_epochs}; {phase} Loss: {epoch_loss:.4f} Accuracy: {epoch_acc:.4f} Sensitivity: {sensitivity:.4f} Specificity: {specificity:.4f} ROC AUC: {roc_auc:.4f}')

    # Update the learning rate via the scheduler
    scheduler.step()

print('Training complete')


# In[13]:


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

axs[2, 1].axis('off')

plt.tight_layout()
plt.show()

# Plot ROC curves
plt.figure()
plt.plot(fpr, tpr, color = 'red', label = 'ROC curve (area = %0.2f)' % roc_auc)
plt.plot([0, 1], [0, 1], color = 'blue', linestyle = '--')
plt.xlim([0.0, 1.0])
plt.ylim([0.0, 1.05])
plt.xlabel('False Positive Rate')
plt.ylabel('True Positive Rate')
plt.title('Receiver Operating Characteristic Curve')
plt.legend(loc = "lower right")
plt.show()

# Print average scores
print("Average Training Accuracy:", sum(history['train_acc']) / num_epochs)
print("Average Validation Accuracy:", sum(history['val_acc']) / num_epochs)
print("Average Sensitivity:", sum(history['val_sensitivity']) / num_epochs)
print("Average Specificity:", sum(history['val_specificity']) / num_epochs)
print("Average AUC ROC:", sum(history['val_aucroc']) / num_epochs)


# In[14]:


# Save the model
# torch.save(model.state_dict(), 'resnet18_classification_model.pth')
torch.save(model.state_dict(), 'alexnet_classification_model.pth')


# In[15]:


# # Classification on test set
# # Load the saved model
# model = models.resnet18(pretrained = False)  # Not load default weights
# model.fc = nn.Linear(model.fc.in_features, 1)  # Adjust based on the saved model's output size
# model.load_state_dict(torch.load('resnet18_classification_model.pth'))
# model.eval()

# # Create a new model with correct final layer
# new_model = models.resnet18(pretrained = False)
# new_model.fc = nn.Linear(new_model.fc.in_features, 2)

# # Copy weights and biases from the loaded model to the new model
# new_model.fc.weight.data = model.fc.weight.data[0:2]
# new_model.fc.bias.data = model.fc.bias.data[0:2]


# In[16]:


# Load a trained AlexNet model
model = models.alexnet(pretrained = False)
model.classifier[6] = nn.Linear(4096, 1)  # Adjust based on the saved model's output size
model.load_state_dict(torch.load('alexnet_classification_model.pth'))
model.eval()

# If adapting to a new task with 2 classes
new_model = models.alexnet(pretrained = False)
new_model.classifier[6] = nn.Linear(4096, 2)

new_model.classifier[6].weight.data = model.classifier[6].weight.data[0:2]
new_model.classifier[6].bias.data = model.classifier[6].bias.data[0:2]


# In[17]:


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
probs = []  # List to store probabilities for the positive class


# In[18]:


# Process each file in the test set directory
for filename in os.listdir(test_image_path):
    if filename.endswith('.png'):
        file_path = os.path.join(test_image_path, filename)
        image = Image.open(file_path).convert('RGB')  # Ensure RGB format
        input_tensor = preprocess(image)
        input_batch = input_tensor.unsqueeze(0)  # Create a batch

        with torch.no_grad():
            output = model(input_batch)
            probabilities = torch.sigmoid(output)  # Assuming sigmoid output for binary classification

        predicted_class = (probabilities > 0.5).long()  # Binarize the output
        predictions.append(predicted_class.cpu().item())
        probs.append(probabilities.cpu().item())  # Store the probability of positive class

        true_class = 0 if '_0.png' in filename else 1
        true_labels.append(true_class)
        file_paths.append(file_path)  # Save path for visualization

# Calculate metrics
accuracy = accuracy_score(true_labels, predictions)
sensitivity = recall_score(true_labels, predictions)  # Sensitivity is the recall of the positive class
specificity = recall_score(true_labels, predictions, pos_label=0)  # Specificity: recall of the negative class
auc_roc = roc_auc_score(true_labels, probs)

# Print average scores
print(f"Accuracy: {accuracy:.2f}")
print(f"Sensitivity: {sensitivity:.2f}")
print(f"Specificity: {specificity:.2f}")
print(f"ROC AOU: {auc_roc:.2f}")


# In[19]:


# Plot ROC Curve
fpr, tpr, _ = roc_curve(true_labels, probs)
plt.figure()
plt.plot(fpr, tpr, color = 'red', label = 'ROC curve (area = %0.2f)' % auc_roc)
plt.plot([0, 1], [0, 1], color = 'blue', linestyle = '--')
plt.xlim([0.0, 1.0])
plt.ylim([0.0, 1.05])
plt.xlabel('False Positive Rate')
plt.ylabel('True Positive Rate')
plt.title('Receiver Operating Characteristic')
plt.legend(loc = "lower right")
plt.show()


# In[20]:


# Randomly select some images to visualize
# Mapping from class index to class name
class_names = ['normal', 'disease']
num_samples = 4
indices = np.random.choice(len(predictions), num_samples, replace = False)

# Visualize the selected images
fig, axes = plt.subplots(2, 2, figsize = (7, 7))
axes = axes.ravel()  # Flatten the 2x2 array to easily index it

for i, idx in enumerate(indices):
    # Apply resizing and center cropping to the image for consistent display dimensions
    img_path = file_paths[idx]
    image = Image.open(img_path).convert('L')  # Convert to grayscale if not already

    axes[i].imshow(image, cmap = 'gray')  # Display the image in grayscale
    axes[i].axis('off')  # Hide the axes
    predicted_class_name = class_names[predictions[idx]]
    true_class_name = class_names[true_labels[idx]]
    axes[i].set_title(f'Pred: {predicted_class_name}\nTrue: {true_class_name}', fontsize = 10)

plt.tight_layout()
plt.show()


# In[ ]:





# In[ ]:




