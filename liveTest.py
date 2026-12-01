import cv2
import torch
import torch.nn as nn
from torchvision import transforms
import torch.nn.functional as F
from PIL import Image
from torchvision import models

cap = cv2.VideoCapture(0)
device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
y1, y2, x1, x2 = 100, 400, 100, 400

checkpoint_a = torch.load("weights/gesture_model.pth", map_location=device)
classes = checkpoint_a["classes"]
num_classes = len(classes)

model = nn.Sequential(
    nn.Conv2d(3, 16, 5, padding=2),
    nn.ReLU(),
    nn.MaxPool2d(2),
    nn.Conv2d(16, 32, 5, padding=2),
    nn.ReLU(),
    nn.MaxPool2d(2),
    nn.Dropout2d(0.25),
    nn.Flatten(),
    nn.Linear(32 * 32 * 32, num_classes),
).to(device)
model.load_state_dict(checkpoint_a["model_state_dict"])
model.eval()

model_b = models.resnet18(weights=models.ResNet18_Weights.DEFAULT)
model_b.fc = nn.Linear(model_b.fc.in_features, num_classes)
model_b.to(device)
model_b.load_state_dict(torch.load("weights/model_b_resnet18.pth", map_location=device))
model_b.eval()

transform = transforms.Compose([transforms.ToTensor(),transforms.Resize((128, 128))])

while True:
  ret, frame = cap.read()
  if not ret:break
  frame = cv2.flip(frame, 1)

  roi = frame[y1:y2, x1:x2]
  roi_rgb = cv2.cvtColor(roi, cv2.COLOR_BGR2RGB)
  pil_img = Image.fromarray(roi_rgb)
  input_tensor = transform(pil_img).unsqueeze(0).to(device)

  last_pred = None
  streak = 0
  confirmed_label = "None"

  last_pred_b = None
  streak_b = 0
  confirmed_label_b = "None"

  with torch.no_grad():
    logits = model(input_tensor)
    probs = F.softmax(logits, dim=1)[0]
    pred_idx = probs.argmax().item()
    confidence = probs[pred_idx].item() * 100.0
    pred_label = classes[pred_idx]
    if confidence <70:
      pred_label = "None"

  if pred_label != "None" and pred_label == last_pred:
    streak += 1
  elif pred_label != "None":
    last_pred = pred_label
    streak = 1
  else:
    last_pred = None
    streak = 0
    confirmed_label = "None"
  if streak >= 3:
    confirmed_label = last_pred

  with torch.no_grad():
    logits_b = model_b(input_tensor)
    probs_b = F.softmax(logits_b, dim=1)[0]
    pred_idx_b = probs_b.argmax().item()
    confidence_b = probs_b[pred_idx_b].item() * 100.0
    pred_label_b = classes[pred_idx_b]
    if confidence_b < 70:
      pred_label_b = "None"


    if pred_label_b != "None" and pred_label_b == last_pred_b:
      streak_b += 1
    elif pred_label_b != "None":
      last_pred_b = pred_label_b
      streak_b = 1
    else:
      last_pred_b = None
      streak_b = 0
      confirmed_label_b = "None"
    if streak_b >= 3:
      confirmed_label_b = last_pred_b

  print(f"preds: {pred_label} //  preds: {pred_label_b}")
  cv2.rectangle(frame, (x1, y1), (x2, y2), (0, 255, 0), 2)
  cv2.putText(
    frame,
    f"A:{pred_label} ({confidence:.1f})%B:{pred_label_b} ({confidence_b:.1f}%)",
    (x1, y1 - 10),
    cv2.FONT_HERSHEY_SIMPLEX,
    0.9,
    (0, 255, 0),
    2,
  )
  cv2.imshow("Testing", frame)

  if cv2.waitKey(1) & 0xFF == ord('q'):
    break

cap.release()
cv2.destroyAllWindows()