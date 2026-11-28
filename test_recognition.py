
import cv2
from face_recognition_local import recognize_faces

image = cv2.imread("test_face_2.jpg")

if image is None:
    print("Image not found!")
else:
    results = recognize_faces(image)

    print("Recognition results:")

    for face in results:
        print("Name:", face["name"])
        print("Similarity:", face["similarity"])
        print("Box:", face["box"])

    if not results:
        print("No face detected.")
