import cv2
import os
import time


cap = cv2.VideoCapture(0)
count = 0
label = "none"

while count < 65:
    ret, frame = cap.read()
    if not ret: break
    frame=cv2.flip(frame,1)

    roi = frame[100:400, 100:400]
    #cv2.putText(roi, "choose label first, c for capture after", (5, 20), cv2.FONT_HERSHEY_SIMPLEX, 0.6, (255, 0, 0), 2)
    cv2.imshow("Foceni", roi)

    key = cv2.waitKey(1) & 0xFF
    now=time.time()

    if key == ord('1'):
        label = "peace"
        os.makedirs(f"val_data/{label}", exist_ok=True)
        print(f" running for {label}.")
    elif key == ord('2'):
        label = "openhand"
        os.makedirs(f"val_data/{label}", exist_ok=True)
        print(f" running for {label}.")
    elif key == ord('3'):
        label="love"
        os.makedirs(f"val_data/{label}", exist_ok=True)
        print(f" running for {label}.")
    elif key == ord('4'):
        label="none"
        os.makedirs(f"val_data/{label}", exist_ok=True)
        print(f" running for {label}.")

    if key==ord('c'):

        while count < 20:
            time.sleep(0.2)
            cv2.imwrite(f"val_data/{label}/{int(now * 1000)}{count}.jpg", roi)
            print(f"taken {count} img")
            count += 1


    if key == ord('q'): break

cap.release()
cv2.destroyAllWindows()