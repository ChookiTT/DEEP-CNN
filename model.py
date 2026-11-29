import matplotlib.pyplot as plt

import torch
import torch.nn as nn
from torch.utils.data import DataLoader, Subset
from torchvision import datasets, transforms
from collections import Counter

device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
print("Používám zařízení:", device)
train_transform = transforms.Compose([
    transforms.Resize((128, 128)),
    transforms.RandomRotation(degrees=15),
    transforms.RandomAffine(degrees=0, translate=(0.08, 0.08), scale=(0.9, 1.1)),
    transforms.ColorJitter(brightness=0.2, contrast=0.2),
    transforms.ToTensor(),
])
val_transform = transforms.Compose([
    transforms.Resize((128, 128)),
    transforms.ToTensor(),
])
data_train = datasets.ImageFolder(root="data/", transform=train_transform)
data_val = datasets.ImageFolder(root="data/", transform=val_transform)

# Rozdělení indexů 80/20 bez překryvu mezi train a val
generator = torch.Generator().manual_seed(42)
indices = torch.randperm(len(data_train), generator=generator).tolist()
train_size = int(0.8 * len(indices))
train_indices = indices[:train_size]
val_indices = indices[train_size:]

train_dataset = Subset(data_train, train_indices)
val_dataset = Subset(data_val, val_indices)

train_loader = DataLoader(train_dataset, batch_size=16, shuffle=True)
test_loader = DataLoader(val_dataset, batch_size=16, shuffle=False)

# Počet vzorků v trénovací sadě podle tříd
train_targets = [data_train.targets[i] for i in train_indices]
counts = Counter(train_targets)
per_class = {cls: counts[idx] for idx, cls in enumerate(data_train.classes)}
num_classes = len(per_class)
print(f"training on: {data_train.classes} with {per_class} samples")

model =nn.Sequential(
  nn.Conv2d(3, 16, 5,padding=2),
  nn.ReLU(),
  nn.MaxPool2d(2),
  nn.Conv2d(16, 32, 5,padding=2),
  nn.ReLU(),
  nn.MaxPool2d(2),
  nn.Dropout2d(0.25),
  nn.Flatten(),
  nn.Linear(32 * 32 * 32, num_classes),
)
model = model.to(device)
criterion = nn.CrossEntropyLoss()
optimizer = torch.optim.AdamW(model.parameters(), lr=0.001)

indices = torch.randperm(len(data_train), generator=torch.Generator().manual_seed(42)).tolist()
train_size = int(0.8 * len(data_train))
test_size = len(data_val) - train_size

train_indices = indices[:train_size]
val_indices = indices[train_size:]

train_data = torch.utils.data.Subset(data_train, train_indices)
test_data = torch.utils.data.Subset(data_val, val_indices)
train_loader = DataLoader(train_data, batch_size=16, shuffle=True)
test_loader = DataLoader(test_data, batch_size=16, shuffle=False)

train_losses = []
val_losses = []
val_accs = []

num_epochs = 20
for epoch in range(num_epochs):
  model.train()
  train_loss = 0.0
  for train_data,labels in train_loader:
    train_data = train_data.to(device)
    labels =labels.to(device)
    logits = model(train_data)
    optimizer.zero_grad()
    loss=criterion(logits, labels)
    loss.backward()
    optimizer.step()
    train_loss += loss.item()

  avg_train_loss = train_loss / max(1, len(train_loader))


  model.eval()
  val_loss = 0
  total = 0
  correct = 0
  with torch.no_grad():
    for test_data,labels in test_loader:
      test_data=test_data.to(device)
      labels=labels.to(device)
      logits = model(test_data)
      loss = criterion(logits, labels)

      val_loss += loss.item()
      preds = logits.argmax(dim=1)  # 3. výběr třídy s nejvyšším skóre
      correct += (preds == labels).sum().item()
      total += labels.size(0)
      val_acc = 100.0 * correct / max(1, total)
    avg_val_loss = val_loss / max(1, len(test_loader))
  print(f"Konec epochy {epoch + 1}/{num_epochs}")
  print(f"Test Loss: {avg_val_loss} | Test Acc: {val_acc:.1f}%")

  train_losses.append(avg_train_loss)
  val_losses.append(avg_val_loss)
  val_accs.append(val_acc)

torch.save({
    "model_state_dict": model.state_dict(),
    "classes": data_train.classes,
    "input_size": 128,
}, "gesture_model.pth")
print("Model uložen do gesture_model.pth")

epochs_range = range(1, len(val_losses) + 1)

plt.figure(figsize=(10, 4))

plt.subplot(1, 2, 1)
plt.plot(epochs_range, train_losses, label="Train Loss")
plt.plot(epochs_range, val_losses, label="Val Loss")
plt.xlabel("Epocha")
plt.ylabel("Loss")
plt.title("Průběh chyby (Loss)")
plt.legend()
plt.grid(True)

# Graf 2: Accuracy (přesnost)
plt.subplot(1, 2, 2)
plt.plot(epochs_range, val_accs, color="green", label="Val Accuracy (%)")
plt.xlabel("Epocha")
plt.ylabel("Přesnost (%)")
plt.title("Přesnost na testu")
plt.legend()
plt.grid(True)

plt.tight_layout()
plt.savefig("training_graph.png")  # uloží graf jako obrázek na disk
plt.show()

