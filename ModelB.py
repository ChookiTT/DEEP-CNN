from torchvision import models
import torch.nn as nn
import torch
from torchvision import datasets, transforms
from torch.utils.data import DataLoader
import time
import matplotlib.pyplot as plt
import random

device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
model_b = models.resnet18(weights=models.ResNet18_Weights.DEFAULT)

for param in model_b.parameters():
    param.requires_grad = False
num_classes = 4
train_transform = transforms.Compose([
    transforms.Resize((128, 128)),
    transforms.RandomAffine(degrees=15, translate=(0.08, 0.08), scale=(0.9, 1.1)),
transforms.RandomHorizontalFlip(p=0.5),
    transforms.ColorJitter(brightness=0.2, contrast=0.2),
    transforms.ToTensor(),
])

val_transform = transforms.Compose([
    transforms.Resize((128, 128)),
    transforms.ToTensor(),
])
data_train = datasets.ImageFolder(root="data/", transform=train_transform)
data_val = datasets.ImageFolder(root="val_data/", transform=val_transform)

seed = 280
random.seed(seed)
torch.manual_seed(seed)

train_loader = DataLoader(data_train, batch_size=16, shuffle=True)
val_loader = DataLoader(data_val, batch_size=16, shuffle=False)

model_b.fc = nn.Linear(model_b.fc.in_features, num_classes)
model_b = model_b.to(device)

criterion = nn.CrossEntropyLoss()
optimizer = torch.optim.AdamW(
    [p for p in model_b.parameters() if p.requires_grad],
    lr=1e-3,
    weight_decay=1e-2,
)

num_epochs = 20
t_start = time.perf_counter()
train_losses = []
val_losses = []
val_accs = []
for epoch in range(1, num_epochs + 1):
    model_b.train()
    train_loss = 0.0

    for x_batch, y_batch in train_loader:
        x_batch = x_batch.to(device)
        y_batch = y_batch.to(device)

        optimizer.zero_grad()
        logits = model_b(x_batch)
        loss = criterion(logits, y_batch)
        loss.backward()
        optimizer.step()

        train_loss += loss.item() * y_batch.size(0)

    avg_train_loss = train_loss / max(1, len(train_loader.dataset))

    model_b.eval()
    val_loss = 0.0
    total = 0
    correct = 0

    with torch.no_grad():
        for x_batch, y_batch in val_loader:
            x_batch = x_batch.to(device)
            y_batch = y_batch.to(device)
            logits = model_b(x_batch)
            loss = criterion(logits, y_batch)
            val_loss += loss.item()
            preds = logits.argmax(dim=1)
            correct += (preds == y_batch).sum().item()
            total += y_batch.size(0)

    val_acc = 100.0 * correct / max(1, total)
    avg_val_loss = val_loss / max(1, len(val_loader))

    print(f"Epocha {epoch:02d}/{num_epochs:02d} | Train Loss: {avg_train_loss:.4f} | Val Acc: {val_acc:.2f}%")
    train_losses.append(avg_train_loss)
    val_losses.append(avg_val_loss)
    val_accs.append(val_acc)
train_time = time.perf_counter() - t_start
print(f"Hotovo za {train_time:.2f} s")

torch.save(model_b.state_dict(), "weights/model_b_resnet18.pth")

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

plt.subplot(1, 2, 2)
plt.plot(epochs_range, val_accs, color="green", label="Val Accuracy (%)")
plt.xlabel("Epocha")
plt.ylabel("Přesnost (%)")
plt.title("Přesnost na validaci")
plt.legend()
plt.grid(True)

plt.tight_layout()
plt.savefig(f"graphs/training_graph_B.{int(time.time() * 1000)}.png")
plt.show()