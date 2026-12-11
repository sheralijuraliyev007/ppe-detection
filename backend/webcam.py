import cv2
from ultralytics import YOLO

model = YOLO("../models/best.pt")

cap = cv2.VideoCapture(0)   # 0 = default system camera
if not cap.isOpened():
    raise RuntimeError("Could not open webcam")

try:
    while True:
        ok, frame = cap.read()
        if not ok:
            print("Failed to grab frame")
            break

        results = model(frame, verbose=False)[0]
        annotated = results.plot()   # numpy BGR image with boxes + labels drawn

        cv2.imshow("PPE Detection", annotated)

        # waitKey(1) lets the window refresh; & 0xFF keeps just the key code
        if cv2.waitKey(1) & 0xFF == ord("q"):
            break
finally:
    cap.release()
    cv2.destroyAllWindows()