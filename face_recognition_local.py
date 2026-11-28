
"""Local, consent-based face enrollment and recognition using ArcFace."""

from pathlib import Path
import json
import time
import threading
import cv2
import numpy as np
from insightface.app import FaceAnalysis

BASE_DIR = Path(__file__).resolve().parent
DATA_DIR = BASE_DIR / "data" / "faces"
MODEL_DIR = BASE_DIR / "data" / "face_model"

LABELS_PATH = MODEL_DIR / "labels.json"
EMBEDDINGS_PATH = MODEL_DIR / "arcface_embeddings.json"

DATA_DIR.mkdir(parents=True, exist_ok=True)
MODEL_DIR.mkdir(parents=True, exist_ok=True)

# Cosine similarity threshold. Validate this using your own test images.
SIMILARITY_THRESHOLD = 0.45

_model_lock = threading.RLock()

print("Loading ArcFace model...")

face_app = FaceAnalysis(
    name="buffalo_l",
    providers=["CPUExecutionProvider"]
)

face_app.prepare(ctx_id=0, det_size=(640, 640))

print("ArcFace model ready!")


def _load_labels():
    if not LABELS_PATH.exists():
        return {}

    try:
        data = json.loads(LABELS_PATH.read_text(encoding="utf-8"))
        return {str(k): str(v) for k, v in data.items()}
    except (json.JSONDecodeError, OSError):
        return {}


def _save_labels(labels):
    temp = LABELS_PATH.with_suffix(".tmp")
    temp.write_text(
        json.dumps(labels, indent=2, ensure_ascii=False),
        encoding="utf-8"
    )
    temp.replace(LABELS_PATH)


def _load_embeddings():
    if not EMBEDDINGS_PATH.exists():
        return {}

    try:
        data = json.loads(EMBEDDINGS_PATH.read_text(encoding="utf-8"))
        return data
    except (json.JSONDecodeError, OSError):
        return {}


def _save_embeddings(embeddings):
    temp = EMBEDDINGS_PATH.with_suffix(".tmp")
    temp.write_text(
        json.dumps(embeddings, indent=2),
        encoding="utf-8"
    )
    temp.replace(EMBEDDINGS_PATH)


def list_registered_people():
    labels = _load_labels()
    embeddings = _load_embeddings()

    people = []

    for label, name in sorted(
        labels.items(),
        key=lambda pair: pair[1].casefold()
    ):
        samples = len(embeddings.get(label, []))

        people.append({
            "label": int(label),
            "name": name,
            "samples": samples
        })

    return people


def _find_faces(image):
    if image is None or image.size == 0:
        raise ValueError("The image is empty or could not be read.")

    return face_app.get(image)


def _get_embedding(face):
    embedding = np.asarray(face.embedding, dtype=np.float32)

    norm = np.linalg.norm(embedding)

    if norm == 0:
        raise ValueError("Could not generate face embedding.")

    return embedding / norm


def enroll_face(name, image_path):
    name = " ".join((name or "").split())

    if not name or len(name) > 60:
        raise ValueError("Enter a name between 1 and 60 characters.")

    image = cv2.imread(str(image_path))

    if image is None:
        raise ValueError("The image could not be opened.")

    faces = _find_faces(image)

    if len(faces) == 0:
        raise ValueError("No face detected. Try a clear front-facing photo.")

    if len(faces) > 1:
        raise ValueError("Upload a photo containing only one person.")

    embedding = _get_embedding(faces[0])

    with _model_lock:
        labels = _load_labels()

        existing = next(
            (
                key for key, value in labels.items()
                if value.casefold() == name.casefold()
            ),
            None
        )

        label = existing if existing is not None else str(
            max([int(k) for k in labels] or [0]) + 1
        )

        embeddings = _load_embeddings()

        labels[label] = name

        if label not in embeddings:
            embeddings[label] = []

        embeddings[label].append(embedding.tolist())

        _save_labels(labels)
        _save_embeddings(embeddings)

    return (
        f"{name} registered successfully. "
        f"This profile now has {len(embeddings[label])} sample(s). "
        "Add 3–5 clear photos for better matching."
    )


def delete_person(label):
    label = str(label)

    with _model_lock:
        labels = _load_labels()
        embeddings = _load_embeddings()

        if label not in labels:
            raise ValueError("That person profile no longer exists.")

        person_name = labels[label]

        del labels[label]
        embeddings.pop(label, None)

        _save_labels(labels)
        _save_embeddings(embeddings)

    return f"Deleted {person_name} and their face data."


def recognize_faces(frame):
    faces = _find_faces(frame)

    labels = _load_labels()
    embeddings = _load_embeddings()

    results = []

    for face in faces:
        x1, y1, x2, y2 = map(int, face.bbox)

        name = "Unknown"
        similarity = None

        current_embedding = _get_embedding(face)

        best_similarity = -1
        best_label = None

        for label, samples in embeddings.items():

            if label not in labels:
                continue

            for sample in samples:

                known_embedding = np.asarray(
                    sample,
                    dtype=np.float32
                )

                score = float(
                    np.dot(current_embedding, known_embedding)
                )

                if score > best_similarity:
                    best_similarity = score
                    best_label = label

        similarity = best_similarity if best_label else None

        if (
            best_label is not None
            and best_similarity >= SIMILARITY_THRESHOLD
        ):
            name = labels[best_label]

        results.append({
            "box": (
                x1,
                y1,
                x2 - x1,
                y2 - y1
            ),
            "name": name,
            "distance": None,
            "similarity": similarity
        })

    return results
