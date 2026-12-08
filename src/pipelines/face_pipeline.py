import dlib
import numpy as np
import face_recognition_models
from PIL import Image, ImageDraw, ImageOps
from sklearn.svm import SVC
import streamlit as st

from src.database.db import get_all_students


@st.cache_resource
def load_dlib_models():
    detector = dlib.get_frontal_face_detector()

    sp = dlib.shape_predictor(
        face_recognition_models.pose_predictor_model_location()
    )

    facerec = dlib.face_recognition_model_v1(
        face_recognition_models.face_recognition_model_location()
    )

    return detector, sp, facerec


def _prepare_rgb_image(image_np):
    """Ensure image is a contiguous uint8 3-channel RGB numpy array."""
    if isinstance(image_np, Image.Image):
        img = ImageOps.exif_transpose(image_np).convert("RGB")
        arr = np.array(img, dtype=np.uint8)
    else:
        arr = np.asarray(image_np)
        if arr.ndim == 2:
            arr = np.stack([arr] * 3, axis=-1)
        elif arr.ndim == 3 and arr.shape[2] == 4:
            arr = arr[:, :, :3]
        if arr.dtype != np.uint8:
            arr = arr.astype(np.uint8)
    return np.ascontiguousarray(arr)


def get_face_descriptors_with_boxes(image_np):
    """Detect faces and return a list of (bounding_box, 128-d embedding) tuples."""
    rgb_img = _prepare_rgb_image(image_np)
    detector, sp, facerec = load_dlib_models()
    faces = detector(rgb_img, 1)

    results = []
    for face in faces:
        shape = sp(rgb_img, face)
        face_descriptor = facerec.compute_face_descriptor(rgb_img, shape, 1)
        box = (face.left(), face.top(), face.right(), face.bottom())
        results.append((box, np.array(face_descriptor, dtype=np.float64)))
    return results


def get_face_embaddings(image_np):
    return [emb for _, emb in get_face_descriptors_with_boxes(image_np)]


get_face_embeddings = get_face_embaddings


@st.cache_data(ttl=10)
def get_trained_model():
    X = []
    y = []
    names = {}

    student_db = get_all_students()
    if not student_db:
        return None

    for student in student_db:
        embedding = student.get("face_embedding") or student.get("face_embadding")
        if embedding:
            sid = int(student.get("student_id"))
            X.append(np.array(embedding, dtype=np.float64))
            y.append(sid)
            names[sid] = student.get("name", f"Student {sid}")

    if len(X) == 0:
        return None

    X_arr = np.vstack(X)
    clf = None
    if len(set(y)) >= 2:
        clf = SVC(kernel="linear", class_weight="balanced")
        clf.fit(X_arr, y)

    return {"clf": clf, "X": X_arr, "y": y, "names": names}


def train_classifier():
    get_trained_model.clear()
    model_data = get_trained_model()
    return bool(model_data)


def analyze_faces(class_image_np, resemblance_threshold=0.6):
    """Detect all faces in an image and match each against stored student embeddings."""
    detections = get_face_descriptors_with_boxes(class_image_np)
    model_data = get_trained_model()

    if not model_data:
        return [
            {
                "box": box,
                "matched": False,
                "student_id": None,
                "name": "Unknown",
                "closest_name": None,
                "distance": None,
                "confidence": 0.0,
            }
            for box, _ in detections
        ]

    X_train = model_data["X"]
    y_train = model_data["y"]
    names = model_data["names"]

    analyses = []
    for box, encoding in detections:
        distances = np.linalg.norm(X_train - encoding, axis=1)
        best_idx = int(np.argmin(distances))
        best_dist = float(distances[best_idx])
        best_id = int(y_train[best_idx])
        is_match = best_dist <= resemblance_threshold
        confidence = round(max(0.0, min(100.0, (1.0 - best_dist) * 100.0)), 1)

        analyses.append({
            "box": box,
            "matched": is_match,
            "student_id": best_id if is_match else None,
            "name": names.get(best_id, f"Student {best_id}") if is_match else "Unknown",
            "closest_name": names.get(best_id, f"Student {best_id}"),
            "distance": round(best_dist, 4),
            "confidence": confidence,
        })

    return analyses


def annotate_faces_image(image_pil_or_np, analyses):
    """Draw bounding boxes and labels from analyze_faces() onto a PIL RGB image."""
    img = Image.fromarray(_prepare_rgb_image(image_pil_or_np))
    draw = ImageDraw.Draw(img)

    for item in analyses:
        left, top, right, bottom = item["box"]
        color = "#16a34a" if item["matched"] else "#dc2626"
        label = item["name"]
        if item["distance"] is not None:
            label = f"{label} ({item['distance']:.2f})"

        draw.rectangle([left, top, right, bottom], outline=color, width=3)
        text_y = max(0, top - 16)
        draw.rectangle([left, text_y, max(right, left + len(label) * 7 + 8), text_y + 16], fill=color)
        draw.text((left + 4, text_y + 2), label, fill="white")

    return img


def predict_attendance(class_image_np, resemblance_threshold=0.6):
    analyses = analyze_faces(class_image_np, resemblance_threshold=resemblance_threshold)
    model_data = get_trained_model()

    detected_student = {}
    if not model_data:
        return detected_student, [], len(analyses)

    all_students = sorted(list(set(model_data["y"])))
    for item in analyses:
        if item["matched"] and item["student_id"] is not None:
            detected_student[item["student_id"]] = True

    return detected_student, all_students, len(analyses)
