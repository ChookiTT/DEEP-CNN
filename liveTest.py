import cv2
import torch
import torch.nn as nn
from torchvision import transforms
import torch.nn.functional as F
from PIL import Image

cap = cv2.VideoCapture(0)
device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
# Souřadnice ROI [y1:y2, x1:x2] (300x300)
y1, y2, x1, x2 = 100, 400, 100, 400

checkpoint = torch.load("gesture_model.pth", map_location=device)
classes = checkpoint["classes"]
num_classes = len(classes)


model=nn.Sequential(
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
model= model.to(device)
model.load_state_dict(checkpoint["model_state_dict"])
model.eval()
transform = transforms.Compose([transforms.ToTensor(),transforms.Resize((128, 128))])

while True:
  ret, frame = cap.read()
  if not ret:break
  frame = cv2.flip(frame, 1)
  # 2. Vyříznutí ROI a převod BGR (OpenCV) -> RGB -> PIL -> Tensor
  roi = frame[y1:y2, x1:x2]
  roi_rgb = cv2.cvtColor(roi, cv2.COLOR_BGR2RGB)
  pil_img = Image.fromarray(roi_rgb)
  input_tensor = transform(pil_img).unsqueeze(0).to(device)  # tvar (1, 3, 128, 128)

  # 3. Predikce
  with torch.no_grad():
    logits = model(input_tensor)
    probs = F.softmax(logits, dim=1)[0]
    pred_idx = probs.argmax().item()
    confidence = probs[pred_idx].item() * 100.0
    pred_label = classes[pred_idx]
    if confidence <70:
      pred_label = "None"

  # 4. Vykreslení rámečku ROI a textu do obrazu
  cv2.rectangle(frame, (x1, y1), (x2, y2), (0, 255, 0), 2)
  cv2.putText(
    frame,
    f"{pred_label} ({confidence:.1f}%)",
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