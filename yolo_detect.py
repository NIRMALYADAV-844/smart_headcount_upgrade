
from pathlib import Path
import cv2
import numpy as np
import onnxruntime as ort

from face_recognition_local import recognize_faces


BASE_DIR = Path(__file__).resolve().parent
MODEL_PATH = BASE_DIR / "yolov8n.onnx"

if not MODEL_PATH.exists():
    raise FileNotFoundError(
        f"YOLO ONNX model not found: {MODEL_PATH}"
    )

# Load YOLO using ONNX Runtime (no PyTorch required).
session = ort.InferenceSession(
    str(MODEL_PATH),
    providers=["CPUExecutionProvider"]
)

INPUT_NAME = session.get_inputs()[0].name
INPUT_SIZE = 640


def _prepare_image(image):
    height, width = image.shape[:2]

    scale = min(INPUT_SIZE / width, INPUT_SIZE / height)

    new_width = int(round(width * scale))
    new_height = int(round(height * scale))

    resized = cv2.resize(
        image,
        (new_width, new_height)
    )

    canvas = np.full(
        (INPUT_SIZE, INPUT_SIZE, 3),
        114,
        dtype=np.uint8
    )

    pad_x = (INPUT_SIZE - new_width) // 2
    pad_y = (INPUT_SIZE - new_height) // 2

    canvas[
        pad_y:pad_y + new_height,
        pad_x:pad_x + new_width
    ] = resized

    # BGR to RGB, HWC to CHW, normalize to 0-1.
    input_image = cv2.cvtColor(
        canvas,
        cv2.COLOR_BGR2RGB
    )

    input_image = input_image.transpose(2, 0, 1)
    input_image = np.expand_dims(input_image, axis=0)

    return input_image.astype(np.float32) / 255.0, scale, pad_x, pad_y


def _person_detections(image, conf=0.30, iou=0.45, max_det=100):
    height, width = image.shape[:2]

    input_image, scale, pad_x, pad_y = _prepare_image(image)

    output = session.run(
        None,
        {INPUT_NAME: input_image}
    )[0]

    # YOLOv8 output: [1, 84, 8400].
    predictions = output[0].T

    boxes = []
    scores = []

    for prediction in predictions:
        # First 4 values are center_x, center_y, width, height.
        # Class index 0 represents person in COCO.
        confidence = float(prediction[4])

        if confidence < conf:
            continue

        center_x, center_y, box_width, box_height = prediction[:4]

        x1 = (center_x - box_width / 2 - pad_x) / scale
        y1 = (center_y - box_height / 2 - pad_y) / scale
        x2 = (center_x + box_width / 2 - pad_x) / scale
        y2 = (center_y + box_height / 2 - pad_y) / scale

        x1 = max(0, min(width - 1, int(x1)))
        y1 = max(0, min(height - 1, int(y1)))
        x2 = max(0, min(width - 1, int(x2)))
        y2 = max(0, min(height - 1, int(y2)))

        if x2 <= x1 or y2 <= y1:
            continue

        boxes.append([
            x1,
            y1,
            x2 - x1,
            y2 - y1
        ])

        scores.append(confidence)

    if not boxes:
        return []

    indices = cv2.dnn.NMSBoxes(
        boxes,
        scores,
        conf,
        iou
    )

    if len(indices) == 0:
        return []

    indices = np.array(indices).flatten()
    indices = sorted(
        indices,
        key=lambda index: scores[index],
        reverse=True
    )[:max_det]

    detections = []

    for index in indices:
        x, y, box_width, box_height = boxes[index]

        detections.append({
            "name": f"Person {len(detections) + 1}",
            "confidence": scores[index],
            "x1": x,
            "y1": y,
            "x2": x + box_width,
            "y2": y + box_height
        })

    return detections


def detect_from_image(image_path, result_folder):
    image = cv2.imread(str(image_path))

    if image is None:
        raise ValueError(
            "The uploaded image could not be opened."
        )

    detections = _person_detections(
        image,
        conf=0.30,
        iou=0.45,
        max_det=100
    )

    for item in detections:
        x1 = item["x1"]
        y1 = item["y1"]
        x2 = item["x2"]
        y2 = item["y2"]

        label = (
            f'{item["name"]} '
            f'{item["confidence"]:.0%}'
        )

        cv2.rectangle(
            image,
            (x1, y1),
            (x2, y2),
            (62, 220, 151),
            2
        )

        cv2.rectangle(
            image,
            (x1, max(0, y1 - 28)),
            (
                min(image.shape[1], x1 + max(150, len(label) * 10)),
                y1
            ),
            (20, 40, 55),
            -1
        )

        cv2.putText(
            image,
            label,
            (x1 + 5, max(18, y1 - 8)),
            cv2.FONT_HERSHEY_SIMPLEX,
            0.55,
            (255, 255, 255),
            2
        )

    result_name = f"detected_{Path(image_path).stem}.jpg"
    result_path = Path(result_folder) / result_name

    result_path.parent.mkdir(
        parents=True,
        exist_ok=True
    )

    if not cv2.imwrite(str(result_path), image):
        raise ValueError(
            "Could not save the annotated result image."
        )

    return result_name, detections


def detect_from_video(video_path):
    cap = cv2.VideoCapture(str(video_path))

    if not cap.isOpened():
        raise ValueError(
            "The uploaded video could not be opened."
        )

    max_detections = []
    max_count = 0
    frame_index = 0

    fps = cap.get(cv2.CAP_PROP_FPS)

    sample_every = max(
        1,
        round(fps if fps and fps > 0 else 25)
    )

    try:
        while True:
            ok, frame = cap.read()

            if not ok:
                break

            if frame_index % sample_every == 0:
                detections = _person_detections(
                    frame,
                    conf=0.30,
                    iou=0.45,
                    max_det=100
                )

                if len(detections) > max_count:
                    max_count = len(detections)
                    max_detections = detections

            frame_index += 1

    finally:
        cap.release()

    return max_count, max_detections


def generate_frames():
    # DirectShow is often more reliable on Windows.
    if hasattr(cv2, "CAP_DSHOW"):
        cap = cv2.VideoCapture(0, cv2.CAP_DSHOW)
    else:
        cap = cv2.VideoCapture(0)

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
        cached_people = []
        cached_faces = []

        while True:
            success, frame = cap.read()

            if not success:
                break

            # Run detection every other frame.
            if frame_number % 2 == 0:

                cached_people = _person_detections(
                    frame,
                    conf=0.32,
                    iou=0.45,
                    max_det=50
                )

                cached_faces = recognize_faces(frame)

            # Draw YOLO person detections.
            for item in cached_people:
                x1 = item["x1"]
                y1 = item["y1"]
                x2 = item["x2"]
                y2 = item["y2"]

                cv2.rectangle(
                    frame,
                    (x1, y1),
                    (x2, y2),
                    (62, 220, 151),
                    2
                )

            # Draw ArcFace recognition results.
            for face in cached_faces:
                x, y, w, h = face["box"]
                name = face["name"]

                color = (
                    (62, 220, 151)
                    if name != "Unknown"
                    else (70, 170, 255)
                )

                top = max(0, y - 30)

                right = min(
                    frame.shape[1] - 1,
                    x + max(130, len(name) * 12)
                )

                cv2.rectangle(
                    frame,
                    (x, y),
                    (x + w, y + h),
                    color,
                    2
                )

                cv2.rectangle(
                    frame,
                    (x, top),
                    (right, y),
                    color,
                    -1
                )

                cv2.putText(
                    frame,
                    name,
                    (x + 5, max(18, y - 9)),
                    cv2.FONT_HERSHEY_SIMPLEX,
                    0.6,
                    (10, 20, 30),
                    2
                )

            # Display counts.
            cv2.rectangle(
                frame,
                (10, 10),
                (310, 48),
                (22, 42, 58),
                -1
            )

            cv2.putText(
                frame,
                f"People: {len(cached_people)} | Faces: {len(cached_faces)}",
                (20, 36),
                cv2.FONT_HERSHEY_SIMPLEX,
                0.65,
                (255, 255, 255),
                2
            )

            ok, buffer = cv2.imencode(
                ".jpg",
                frame,
                [int(cv2.IMWRITE_JPEG_QUALITY), 82]
            )

            if ok:
                yield (
                    b"--frame\r\n"
                    b"Content-Type: image/jpeg\r\n\r\n"
                    + buffer.tobytes()
                    + b"\r\n"
                )

            frame_number += 1

    finally:
        cap.release()
