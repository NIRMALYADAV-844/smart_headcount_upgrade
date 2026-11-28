
from face_recognition_local import enroll_face, list_registered_people

name = "Nirmal Yadav"
image_path = "test_enrollment.jpg"

try:
    result = enroll_face(name, image_path)
    print(result)

    print("\nRegistered people:")
    for person in list_registered_people():
        print(person)

except Exception as e:
    print("Error:", e)
