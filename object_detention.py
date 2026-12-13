from ultralytics import YOLO
import cv2

# Load a pretrained YOLO model
model = YOLO("yolo11n.pt")

# Open webcam
cap = cv2.VideoCapture(0)

if not cap.isOpened():
    print("Could not access webcam.")
    raise SystemExit

while True:
    success, frame = cap.read()

    if not success:
        break

    # Detect objects
    results = model(frame)

    # Draw detection boxes and labels
    annotated_frame = results[0].plot()

    cv2.imshow("AI Object Detection", annotated_frame)

    # Press Q to quit
    if cv2.waitKey(1) & 0xFF == ord("q"):
        break

cap.release()
cv2.destroyAllWindows()
