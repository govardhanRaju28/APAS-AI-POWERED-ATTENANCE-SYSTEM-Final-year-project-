import os
import numpy as np
import pickle
import tensorflow as tf
from flask import Flask, request, jsonify
from PIL import Image
import numpy as np
#from ultralytics import YOLO
import cv2
from datetime import datetime
import psycopg2

from keras_facenet import FaceNet
#from tensorflow.keras.preprocessing.image import load_img, img_to_array

app = Flask(__name__)

# ================= LOAD MODELS =================
print("Loading models...")

model = tf.keras.models.load_model("D:/main41/attendance-hero-main/backend/model/face_classifier_model29.keras")

with open("D:/main41/attendance-hero-main/backend/model/label_encoder29.pkl", "rb") as f:
    encoder = pickle.load(f)

embedder = FaceNet()
#yolo_model = YOLO("D:/main41/attendance-hero-main/backend/model/yolov8s-face-lindevs.onnx")

print("Models loaded successfully!")

# ================= HELPERS =================

def preprocess_image(file):
    target_size=(160,160)
    img = Image.open(file).convert("RGB")         # Load image
    #img = np.array(img).astype("float32")
    img = img.resize(target_size)  # Resize
    img = np.array(img)            # Convert to numpy array

    return np.expand_dims(img, axis=0)

def get_embedding(img_array):
    return embedder.embeddings(img_array)[0]

def predict_face(file):
    img_array = preprocess_image(file)
    emb = get_embedding(img_array)

    probs = model.predict(np.expand_dims(emb, axis=0))[0]
    pred_idx = np.argmax(probs)

    roll_id = encoder.inverse_transform([pred_idx])[0]
    confidence = float(probs[pred_idx])

    return roll_id, confidence
"""def mark_attendance(file):
    # Run detection
    results = yolo_model.predict(source=file, conf=0.5, save=True, classes=[0])
    roll_ids = []
    # Get bounding boxes
    boxes = results[0].boxes.xyxy
    for i, box in enumerate(boxes):
        print('hi')
        x_min, y_min, x_max, y_max = box.cpu().numpy().astype(int)

        # Crop face/person
        person_crop = file[y_min:y_max, x_min:x_max]

        '''# Skip empty crops
        if person_crop.size == 0:
            continue'''
        IMG_SIZE = (160, 160)             # MobileNetV2 input size
        BATCH_SIZE = 32
        face = cv2.resize(person_crop, IMG_SIZE)
        face = np.expand_dims(face, axis=0)
        emb = get_embedding(face)
        probs = model.predict(np.expand_dims(emb, axis=0))[0]
        pred_idx = np.argmax(probs)
        roll_id = encoder.inverse_transform([pred_idx])[0]
        confidence = probs[pred_idx]
        roll_ids.append(roll_id)
    return roll_ids ,confidence

"""


face_cascade = cv2.CascadeClassifier(
    cv2.data.haarcascades + 'haarcascade_frontalface_default.xml'
)
def detect_and_predict(file):
    # Read image
    image = Image.open(file).convert("RGB")
    image = np.array(image)

    # Convert to grayscale for detection
    gray = cv2.cvtColor(image, cv2.COLOR_RGB2GRAY)

    # Detect faces
    faces = face_cascade.detectMultiScale(
        gray,
        scaleFactor=1.3,
        minNeighbors=5,
        minSize=(50, 50)
    )

    results = []

    for (x, y, w, h) in faces:
        # Crop face
        face = image[y:y+h, x:x+w]

        # Resize to FaceNet input size
        face = cv2.resize(face, (160, 160))

        # Normalize (IMPORTANT for FaceNet)
        face = face.astype("float32")
        #face = (face - np.mean(face)) / np.std(face)

        # Add batch dimension
        face = np.expand_dims(face, axis=0)

        # Get embedding
        embedding = embedder.embeddings(face)[0]

        # Predict
        probs = model.predict(np.expand_dims(embedding, axis=0))[0]
        pred_idx = np.argmax(probs)

        roll_id = encoder.inverse_transform([pred_idx])[0]
        confidence = float(probs[pred_idx])

        results.append({
            "roll_id": roll_id,
            "confidence": round(confidence, 3),
            "box": [int(x), int(y), int(w), int(h)]
        })

    return results

# ================= API =================

@app.route("/")
def home():
    return jsonify({"message": "Face Recognition API Running"})

@app.route("/mark-attendance", methods=["POST"])
def predict():
    try:
        if "image" not in request.files:
            return jsonify({"error": "No image uploaded"}), 400

        file = request.files["image"]

        #roll_id, confidence = mark_attendance(file)
        results=detect_and_predict(file)

        present = list(set([
            r["roll_id"] for r in results if r["confidence"] > 0.5
        ]))
        all_students = list(encoder.classes_)
        absent = list(set(all_students) - set(present))
        
        return jsonify({
            "present": present,
            "absent": absent,
            "total_present": len(present),
            "total_absent": len(absent)
        })

    except Exception as e:
        return jsonify({"error": str(e)}), 500

@app.route("/class-roster", methods=["GET"])
def get_roster():
    students = list(encoder.classes_)   # your trained labels
    return jsonify({
        "students": students
    })

def get_db_connection():
    return psycopg2.connect(
        host="localhost",
        database="postgres",
        user="postgres",
        password=2026
    )

@app.route("/save-attendance", methods=["POST"])
def save_attendance():
    try:
        data = request.get_json()

        subject = data.get("subject")
        date = data.get("date")
        present = data.get("present", [])

        # convert date
        date = datetime.fromisoformat(date).date()

        all_students = list(encoder.classes_)
        absent = list(set(all_students) - set(present))

        conn = get_db_connection()
        cur = conn.cursor()

        # get subject_id (you must map this properly)
        cur.execute("SELECT id FROM subjects WHERE subject_name=%s", (subject,))
        result = cur.fetchone()

        if result is None:
            return jsonify({"error": "Subject not found"}), 400

        subject_id = result[0]

        for student in all_students:

            cur.execute("SELECT id FROM students WHERE roll_no=%s", (student,))
            student_row = cur.fetchone()

            if student_row is None:
                print(f"❌ Student not found: {student}")
                continue

            student_id = student_row[0]
            status = "Present" if student in present else "Absent"

            cur.execute("""
                INSERT INTO attendance_records (student_id, subject_id, date, status)
                VALUES (
                    (SELECT id FROM students WHERE roll_no=%s),
                    %s,
                    %s,
                    %s
                )
                ON CONFLICT (student_id, subject_id, date)
                DO UPDATE SET status = EXCLUDED.status
            """, (student, subject_id, date, status))

        conn.commit()
        cur.close()
        conn.close()

        return jsonify({"message": "Attendance saved successfully"})

    except Exception as e:
        return jsonify({"error": str(e)}), 500

@app.route("/subjects", methods=["GET"])
def get_subjects():
    try:
        conn = get_db_connection()
        cur = conn.cursor()

        cur.execute("SELECT id, subject_name FROM subjects")
        rows = cur.fetchall()

        subjects = [
        {"id": row[0], "name": row[1]}   # keep "name" for Flutter compatibility
        for row in rows
        ]   

        cur.close()
        conn.close()

        return jsonify({"subjects": subjects})

    except Exception as e:
        return jsonify({"error": str(e)}), 500

@app.route("/overall-attendance", methods=["GET"])
def overall_attendance():
    try:
        roll_no = request.args.get("roll_no")

        conn = get_db_connection()
        cur = conn.cursor()
        print('getting overall attendance for rollno',roll_no)
        

        cur.execute("SELECT id FROM students WHERE roll_no=%s", (roll_no,))
        student = cur.fetchone()

        if not student:
            return jsonify({"error": "Student not found"}), 404

        student_id = student[0]

        cur.execute("""
            SELECT status FROM attendance_records
            WHERE student_id=%s
        """, (student_id,))

        records = cur.fetchall()

        total = len(records)
        present = sum(1 for r in records if r[0] == "Present")
        absent = total - present

        percentage = (present / total * 100) if total > 0 else 0
        print('total',total,'present',present,'percentage',percentage)
        return jsonify({
            "total": total,
            "present": present,
            "absent": absent,
            "percentage": round(percentage, 2)
        })

    except Exception as e:
        return jsonify({"error": str(e)}), 500

# ================= RUN =================

if __name__ == "__main__":
    app.run(host="0.0.0.0", port=5000, debug=True)
