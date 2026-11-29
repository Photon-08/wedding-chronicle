import re
import os
import torch 
import numpy as np
import torch.nn as nn
from torchvision import transforms
from preprocess import resnet_18_preprocess, train_loader, test_loader
from models.baseline import BaselineModel
from visualize import visualize_predictions

if torch.backends.mps.is_available():
  device = torch.device("mps")
elif torch.cuda.is_available():
  device = torch.device("cuda")
else:
  device = torch.device("cpu")

print(f"Using device: {device}")

class EarlyStopping:

  def __init__(self, patience=5, min_delta=0.0, path="/Users/indranilbhattacharyya/Documents/photo-album-project/app/checkpoints/best_model.pth"):
    self.patience = patience
    self.min_delta = min_delta
    self.path = path
    self.counter = 0
    self.best_loss = np.inf
    self.early_stop = False

  def __call__(self, val_loss, model):
    # Check if validation loss improved by at least min_delta
    if val_loss < self.best_loss - self.min_delta:
      self.best_loss = val_loss
      self.counter = 0
      torch.save(model.state_dict(), self.path)  # Save best weights
    else:
      self.counter += 1
      if self.counter >= self.patience:
        self.early_stop = True

model = BaselineModel(num_classes=4).to(device)
optim = torch.optim.Adam(model.parameters(), lr=0.001)
loss = nn.CrossEntropyLoss()

epochs = 50
loss_history = []
for epoch in range(epochs):
    running_loss = 0.0
    model.train()
    for images, labels in train_loader:
        images, labels = images.to(device), labels.to(device)
        optim.zero_grad()
        outputs = model(images)
        loss_value = loss(outputs, labels)
        running_loss += loss_value.item()
        loss_value.backward()
        optim.step()
    print(f"Epoch [{epoch+1}/{epochs}], Loss: {running_loss/len(train_loader):.4f}")
    loss_history.append(running_loss/len(train_loader))


    model.eval()
    with torch.no_grad():
        correct = 0
        total = 0
        for images, labels in test_loader:
            images, labels = images.to(device), labels.to(device)
            outputs = model(images)
            _, predicted = torch.max(outputs.data, 1)
            total += labels.size(0)
            correct += (predicted == labels).sum().item()
        print(f"Test Accuracy: {100 * correct / total:.2f}%")

    early_stopping = EarlyStopping(patience=5, min_delta=0.01)
    early_stopping(running_loss/len(train_loader), model)
    if early_stopping.early_stop:
        print("Early stopping triggered.")
        break

print("Training complete.")
print("Loss history:", loss_history)

# ================= CONFUSION MATRIX =================

import matplotlib.pyplot as plt
from sklearn.metrics import confusion_matrix, ConfusionMatrixDisplay

model.eval()

all_labels = []
all_predictions = []

with torch.no_grad():
    for images, labels in test_loader:
        images, labels = images.to(device), labels.to(device)

        outputs = model(images)
        _, predicted = torch.max(outputs, 1)

        all_labels.extend(labels.cpu().numpy())
        all_predictions.extend(predicted.cpu().numpy())

# Class names (must match your dataset's label encoding)
class_names = ["Neel", "Shaiba", "Both", "Others"]

# Generate confusion matrix
cm = confusion_matrix(
    all_labels,
    all_predictions,
    labels=range(4)
)

# Plot confusion matrix
fig, ax = plt.subplots(figsize=(8, 6))

disp = ConfusionMatrixDisplay(
    confusion_matrix=cm,
    display_labels=class_names
)

disp.plot(
    ax=ax,
    cmap="Blues",
    values_format="d"
)

plt.title("Confusion Matrix - ResNet18 Baseline")
plt.xlabel("Predicted Label")
plt.ylabel("Actual Label")
plt.tight_layout()

plt.show()

visualize_predictions(
    model=model,
    test_loader=test_loader,
    device=device,
    num_images=10
)