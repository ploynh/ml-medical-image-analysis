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

dataset_path = 'path/to/your/dataset'

# Create data loaders
image_datasets = {x: datasets.ImageFolder(os.path.join(dataset_path, x), data_transforms[x]) for x in ['training_set', 'validation_set']}

dataloaders = {x: torch.utils.data.DataLoader(image_datasets[x], batch_size = 4, shuffle = True, num_workers = 4) for x in ['training_set', 'validation_set']}
dataset_sizes = {x: len(image_datasets[x]) for x in ['training_set', 'validation_set']}
print(dataset_sizes)

class_names = image_datasets['training_set'].classes
class_names

# Load the pre-trained AlexNet model
model = models.alexnet(pretrained = True)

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

# Save the model
# torch.save(model.state_dict(), 'resnet18_classification_model.pth')
torch.save(model.state_dict(), 'alexnet_classification_model.pth')

# Load a trained AlexNet model
model = models.alexnet(pretrained = True)
model.classifier[6] = nn.Linear(4096, 1)  # Adjust based on the saved model's output size
model.load_state_dict(torch.load('alexnet_classification_model.pth'))
model.eval()

# If adapting to a new task with 2 classes
new_model = models.alexnet(pretrained = True)
new_model.classifier[6] = nn.Linear(4096, 2)

new_model.classifier[6].weight.data = model.classifier[6].weight.data[0:2]
new_model.classifier[6].bias.data = model.classifier[6].bias.data[0:2]

test_image_path = os.path.join(dataset_path, 'test_set')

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
