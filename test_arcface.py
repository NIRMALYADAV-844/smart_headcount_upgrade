

import cv2
from insightface.app import FaceAnalysis

app = FaceAnalysis(
    name="buffalo_l",
    providers=["CPUExecutionProvider"]
)

app.prepare(ctx_id=0, det_size=(640, 640))

image = cv2.imread("test_face.jpg")

if image is None:
    print("Image not found!")
else:
    faces = app.get(image)

    print("Faces detected:", len(faces))

    for i, face in enumerate(faces):
        print("Face", i + 1)
        print("Bounding box:", face.bbox)
        print("Embedding shape:", face.embedding.shape)

    print("Face detection test completed!")
