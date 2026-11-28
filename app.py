
from datetime import datetime
from pathlib import Path
import csv
import io
import os
import secrets
import base64
import binascii

from flask import (
    Flask,
    render_template,
    request,
    Response,
    session,
    send_file,
    redirect,
    url_for,
    flash,
    jsonify,
)
from werkzeug.utils import secure_filename
from werkzeug.exceptions import RequestEntityTooLarge

from yolo_detect import detect_from_image, detect_from_video, generate_frames
from face_recognition_local import (
    enroll_face,
    list_registered_people,
    delete_person,
)

BASE_DIR = Path(__file__).resolve().parent
UPLOAD_FOLDER = BASE_DIR / "static" / "uploads"
RESULT_FOLDER = BASE_DIR / "static" / "results"

UPLOAD_FOLDER.mkdir(parents=True, exist_ok=True)
RESULT_FOLDER.mkdir(parents=True, exist_ok=True)

ALLOWED_EXTENSIONS = {"jpg", "jpeg", "png", "mp4", "avi", "mov"}
FACE_IMAGE_EXTENSIONS = {"jpg", "jpeg", "png"}

MAX_UPLOAD_SIZE = 300 * 1024 * 1024
MAX_FACE_REQUEST_SIZE = 15 * 1024 * 1024
MAX_FACE_PHOTO_SIZE = 10 * 1024 * 1024
MAX_CAPTURE_SIZE = 12 * 1024 * 1024

app = Flask(__name__)
app.secret_key = os.environ.get("FLASK_SECRET_KEY") or secrets.token_hex(32)

# Large image/video detection uploads are allowed.
app.config["MAX_CONTENT_LENGTH"] = MAX_UPLOAD_SIZE


def allowed_file(filename):
    return (
        "." in filename
        and filename.rsplit(".", 1)[1].lower() in ALLOWED_EXTENSIONS
    )


@app.errorhandler(413)
@app.errorhandler(RequestEntityTooLarge)
def too_large(error):
    print(
        "413 ERROR:",
        request.method,
        request.path,
        "Content-Length:",
        request.content_length,
    )

    if request.path == "/enroll-face":
        flash(
            "Face registration request is too large. "
            "Choose a photo under 10 MB or capture a new webcam photo.",
            "error",
        )
        return redirect(url_for("people"))

    flash(
        "File is too large. Maximum upload size is 300 MB.",
        "error",
    )
    return redirect(request.referrer or url_for("index"))


@app.route("/")
def index():
    return render_template(
        "index.html",
        registered_count=len(list_registered_people()),
    )


@app.route("/detect", methods=["POST"])
def detect():
    uploaded = request.files.get("image")

    if not uploaded or not uploaded.filename:
        flash("Choose an image or video before starting detection.", "error")
        return redirect(url_for("index"))

    if not allowed_file(uploaded.filename):
        flash(
            "Unsupported file. Upload JPG, PNG, MP4, AVI, or MOV.",
            "error",
        )
        return redirect(url_for("index"))

    safe_name = secure_filename(uploaded.filename)

    stored_name = (
        f"{datetime.now().strftime('%Y%m%d_%H%M%S_%f')}_{safe_name}"
    )
    upload_path = UPLOAD_FOLDER / stored_name

    ext = stored_name.rsplit(".", 1)[1].lower()

    try:
        uploaded.save(upload_path)

        if ext in {"jpg", "jpeg", "png"}:
            result_filename, detections = detect_from_image(
                str(upload_path),
                str(RESULT_FOLDER),
            )
            person_count = len(detections)
            result_type = "image"
        else:
            person_count, detections = detect_from_video(str(upload_path))
            result_filename = None
            result_type = "video"

    except Exception as exc:
        app.logger.exception("Detection failed")
        flash(f"Detection failed: {exc}", "error")
        return redirect(url_for("index"))

    session["last_detection"] = {
        "created_at": datetime.now().strftime("%Y-%m-%d %H:%M:%S"),
        "source_file": safe_name,
        "result_type": result_type,
        "person_count": person_count,
        "detections": detections,
    }

    return render_template(
        "result.html",
        filename=result_filename,
        person_count=person_count,
        detections=detections,
        result_type=result_type,
        source_file=safe_name,
        created_at=session["last_detection"]["created_at"],
    )


@app.route("/export-csv")
def export_csv():
    report = session.get("last_detection")

    if not report:
        flash("Run a detection first, then export its report.", "error")
        return redirect(url_for("index"))

    output = io.StringIO()
    writer = csv.writer(output)

    writer.writerow([
        "Detection time",
        "Source file",
        "Media type",
        "Total persons",
        "Person label",
        "Confidence",
        "X1",
        "Y1",
        "X2",
        "Y2",
    ])

    detections = report.get("detections", [])

    if detections:
        for item in detections:
            writer.writerow([
                report["created_at"],
                report["source_file"],
                report["result_type"],
                report["person_count"],
                item.get("name", ""),
                f'{item.get("confidence", 0):.4f}',
                item.get("x1", ""),
                item.get("y1", ""),
                item.get("x2", ""),
                item.get("y2", ""),
            ])
    else:
        writer.writerow([
            report["created_at"],
            report["source_file"],
            report["result_type"],
            report["person_count"],
            "",
            "",
            "",
            "",
            "",
            "",
        ])

    memory_file = io.BytesIO(output.getvalue().encode("utf-8-sig"))
    memory_file.seek(0)

    return send_file(
        memory_file,
        mimetype="text/csv",
        as_attachment=True,
        download_name=(
            f"headcount_report_{datetime.now().strftime('%Y%m%d_%H%M%S')}.csv"
        ),
    )


@app.route("/people")
def people():
    return render_template(
        "people.html",
        people=list_registered_people(),
    )


@app.route("/enroll-face", methods=["POST"])
def enroll_person():
    # Enforce a smaller limit for face registration, including multipart
    # overhead and any Base64-encoded webcam capture.
    content_length = request.content_length

    if content_length is not None and content_length > MAX_FACE_REQUEST_SIZE:
        flash(
            "Face registration request is too large. "
            "Choose a photo under 10 MB or capture a new webcam photo.",
            "error",
        )
        return redirect(url_for("people"))

    name = request.form.get("name", "").strip()
    photo = request.files.get("face_photo")
    captured = request.form.get("face_capture", "").strip()

    if not name or len(name) > 60:
        flash("Enter a name (up to 60 characters).", "error")
        return redirect(url_for("people"))

    has_photo = photo is not None and bool(photo.filename)

    if has_photo and captured:
        flash(
            "Choose either an uploaded photo or a webcam capture, not both.",
            "error",
        )
        return redirect(url_for("people"))

    if not has_photo and not captured:
        flash(
            "Capture a webcam photo or upload a clear photo containing one face.",
            "error",
        )
        return redirect(url_for("people"))

    if has_photo:
        extension = photo.filename.rsplit(".", 1)[-1].lower()

        if extension not in FACE_IMAGE_EXTENSIONS:
            flash("Please upload a JPG or PNG face photo.", "error")
            return redirect(url_for("people"))

        if photo.content_length and photo.content_length > MAX_FACE_PHOTO_SIZE:
            flash("Photo is too large. Maximum photo size is 10 MB.", "error")
            return redirect(url_for("people"))

    temp_path = UPLOAD_FOLDER / (
        f"enroll_{datetime.now().strftime('%Y%m%d_%H%M%S_%f')}.png"
    )

    try:
        if captured:
            try:
                header, encoded = captured.split(",", 1)

                supported_headers = {
                    "data:image/jpeg;base64",
                    "data:image/png;base64",
                }

                if header not in supported_headers:
                    raise ValueError("Unsupported webcam image format.")

                # Reject implausibly large Base64 strings before decoding.
                if len(encoded) > ((MAX_CAPTURE_SIZE + 2) // 3) * 4:
                    raise ValueError("Webcam image is too large.")

                image_bytes = base64.b64decode(
                    encoded,
                    validate=True,
                )

                if not image_bytes or len(image_bytes) > MAX_CAPTURE_SIZE:
                    raise ValueError("Webcam image is too large or empty.")

                # Save JPEG captures with a .jpg extension.
                suffix = ".jpg" if header == "data:image/jpeg;base64" else ".png"
                temp_path = temp_path.with_suffix(suffix)
                temp_path.write_bytes(image_bytes)

            except (ValueError, binascii.Error):
                flash(
                    "Could not read the webcam capture. "
                    "Please capture again or upload a photo.",
                    "error",
                )
                return redirect(url_for("people"))

        else:
            temp_path = temp_path.with_suffix(
                "." + photo.filename.rsplit(".", 1)[-1].lower()
            )
            photo.save(temp_path)

            if temp_path.stat().st_size > MAX_FACE_PHOTO_SIZE:
                flash("Photo is too large. Maximum photo size is 10 MB.", "error")
                return redirect(url_for("people"))

        message = enroll_face(name, str(temp_path))
        flash(message, "success")

    except ValueError as exc:
        flash(str(exc), "error")

    except Exception as exc:
        app.logger.exception("Face enrollment failed")
        flash(f"Could not enroll this face: {exc}", "error")

    finally:
        temp_path.unlink(missing_ok=True)

    return redirect(url_for("people"))


@app.route("/people/<int:label>/delete", methods=["POST"])
def remove_person(label):
    try:
        message = delete_person(label)
        flash(message, "success")

    except ValueError as exc:
        flash(str(exc), "error")

    except Exception as exc:
        app.logger.exception("Profile deletion failed")
        flash(f"Could not delete profile: {exc}", "error")

    return redirect(url_for("people"))


@app.route("/health")
def health():
    import cv2

    return jsonify({
        "status": "ok",
        "opencv_version": cv2.__version__,
        "opencv_face_module": hasattr(cv2, "face"),
        "registered_people": len(list_registered_people()),
        "yolo_weights_found": (BASE_DIR / "yolov8n.pt").exists(),
    })


@app.route("/live")
def live():
    return render_template("live.html")


@app.route("/live-feed")
def live_feed():
    return Response(
        generate_frames(),
        mimetype="multipart/x-mixed-replace; boundary=frame",
        headers={
            "Cache-Control": "no-store, no-cache, must-revalidate, max-age=0"
        },
    )


if __name__ == "__main__":
    app.run(debug=False, threaded=True)
