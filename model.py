import torch
import torch.nn as nn
from torch.utils.data import DataLoader, random_split
from torchvision import datasets, transforms
from collections import Counter

transform = transforms.Compose([transforms.ToTensor(),])
data = datasets.ImageFolder(root="data/", transform=transform)

counts = Counter(data.targets)
per_class = {cls: counts[idx] for idx, cls in enumerate(data.classes)}
num_classes = len(per_class)
print(f"training on: {data.classes} with {per_class} samples")


model =nn.Sequential(
  nn.Conv2d(3, 16, 5,padding=1),
  nn.ReLU(),
  nn.Conv2d(16, 32, 5,padding=1),
  nn.ReLU(),
  nn.Dropout2d(0.25),
  nn.AdaptiveAvgPool2d(1),
  nn.Flatten(),
  nn.Linear(32, num_classes),
)
criterion = nn.CrossEntropyLoss()
optimizer = torch.optim.AdamW(model.parameters(), lr=0.001)

train_size = int(0.8 * len(data))
test_size = len(data) - train_size

train_data, test_data = random_split(data, [train_size, test_size])
train_loader = DataLoader(train_data, batch_size=16, shuffle=True)
test_loader = DataLoader(test_data, batch_size=16, shuffle=False)

num_epochs = 10
for epoch in range(num_epochs):
  model.train()
  for train_data,labels in train_loader:
    logits = model(train_data)
    optimizer.zero_grad()
    loss=criterion(logits, labels)
    loss.backward()
    optimizer.step()
  print(f"Konec epochy {epoch + 1}/{num_epochs}")


  model.eval()
  with torch.no_grad():
    for test_data,labels in test_loader:
      logits = model(test_data)
      loss = criterion(logits, labels)





