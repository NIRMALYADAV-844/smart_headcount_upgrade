from pathlib import Path
import cv2
from ultralytics import YOLO
from face_recognition_local import recognize_faces

BASE_DIR = Path(__file__).resolve().parent
MODEL_PATH = BASE_DIR / "yolov8n.pt"
if not MODEL_PATH.exists():
    raise FileNotFoundError(f"YOLO weights not found: {MODEL_PATH}. Keep yolov8n.pt beside app.py.")
model = YOLO(str(MODEL_PATH))


def _person_detections(result):
    detections = []
    for box in result.boxes:
        class_id = int(box.cls[0])
        if model.names[class_id] != "person":
            continue
        x1, y1, x2, y2 = map(int, box.xyxy[0].tolist())
        detections.append({"name": f"Person {len(detections) + 1}", "confidence": float(box.conf[0]),
                           "x1": x1, "y1": y1, "x2": x2, "y2": y2})
    return detections


def detect_from_image(image_path, result_folder):
    image = cv2.imread(str(image_path))
    if image is None:
        raise ValueError("The uploaded image could not be opened.")
    result = model.predict(source=image, imgsz=640, conf=0.30, iou=0.45, max_det=100, verbose=False)[0]
    detections = _person_detections(result)
    for item in detections:
        x1, y1, x2, y2 = item["x1"], item["y1"], item["x2"], item["y2"]
        label = f'{item["name"]} {item["confidence"]:.0%}'
        cv2.rectangle(image, (x1, y1), (x2, y2), (62, 220, 151), 2)
        cv2.rectangle(image, (x1, max(0, y1 - 28)), (min(image.shape[1], x1 + max(150, len(label) * 10)), y1), (20, 40, 55), -1)
        cv2.putText(image, label, (x1 + 5, max(18, y1 - 8)), cv2.FONT_HERSHEY_SIMPLEX, 0.55, (255, 255, 255), 2)
    result_name = f"detected_{Path(image_path).stem}.jpg"
    result_path = Path(result_folder) / result_name
    result_path.parent.mkdir(parents=True, exist_ok=True)
    if not cv2.imwrite(str(result_path), image):
        raise ValueError("Could not save the annotated result image.")
    return result_name, detections


def detect_from_video(video_path):
    cap = cv2.VideoCapture(str(video_path))
    if not cap.isOpened():
        raise ValueError("The uploaded video could not be opened.")
    max_detections, max_count, frame_index = [], 0, 0
    fps = cap.get(cv2.CAP_PROP_FPS)
    sample_every = max(1, round(fps if fps and fps > 0 else 25))
    try:
        while True:
            ok, frame = cap.read()
            if not ok:
                break
            if frame_index % sample_every == 0:
                result = model.predict(source=frame, imgsz=512, conf=0.30, iou=0.45, max_det=100, verbose=False)[0]
                detections = _person_detections(result)
                if len(detections) > max_count:
                    max_count, max_detections = len(detections), detections
            frame_index += 1
    finally:
        cap.release()
    return max_count, max_detections


def generate_frames():
    # DirectShow is often more reliable for the default webcam on Windows.
    cap = cv2.VideoCapture(0, cv2.CAP_DSHOW) if hasattr(cv2, "CAP_DSHOW") else cv2.VideoCapture(0)
    if not cap.isOpened():
        cap.release()
        return
    try:
        cap.set(cv2.CAP_PROP_FRAME_WIDTH, 640)
        cap.set(cv2.CAP_PROP_FRAME_HEIGHT, 480)
    except cv2.error as e:
        print(f"Warning: Could not set camera resolution: {e}")
    try:
        frame_number = 0
        cached_people, cached_faces = [], []
        while True:
            success, frame = cap.read()
            if not success:
                break
            # Run expensive YOLO on every other frame; redraw cached boxes between runs.
            if frame_number % 2 == 0:
                result = model.predict(source=frame, imgsz=416, conf=0.32, iou=0.45, max_det=50, verbose=False)[0]
                cached_people = _person_detections(result)
                cached_faces = recognize_faces(frame)
            for item in cached_people:
                x1, y1, x2, y2 = item["x1"], item["y1"], item["x2"], item["y2"]
                cv2.rectangle(frame, (x1, y1), (x2, y2), (62, 220, 151), 2)
            for face in cached_faces:
                x, y, w, h = face["box"]
                name = face["name"]
                # LBPH distance is not a probability; don't display it as a confidence score.
                color = (62, 220, 151) if name != "Unknown" else (70, 170, 255)
                label = name
                top = max(0, y - 30)
                right = min(frame.shape[1] - 1, x + max(130, len(label) * 12))
                cv2.rectangle(frame, (x, y), (x + w, y + h), color, 2)
                cv2.rectangle(frame, (x, top), (right, y), color, -1)
                cv2.putText(frame, label, (x + 5, max(18, y - 9)), cv2.FONT_HERSHEY_SIMPLEX, 0.6, (10, 20, 30), 2)
            cv2.rectangle(frame, (10, 10), (310, 48), (22, 42, 58), -1)
            cv2.putText(frame, f"People: {len(cached_people)} | Faces: {len(cached_faces)}", (20, 36), cv2.FONT_HERSHEY_SIMPLEX, 0.65, (255, 255, 255), 2)
            ok, buffer = cv2.imencode(".jpg", frame, [int(cv2.IMWRITE_JPEG_QUALITY), 82])
            if ok:
                yield b"--frame\r\nContent-Type: image/jpeg\r\n\r\n" + buffer.tobytes() + b"\r\n"
            frame_number += 1
    finally:
        cap.release()
