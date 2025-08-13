from flask import Flask, render_template, request, redirect, url_for
import face_recognition
import cv2
from pymongo import MongoClient
from datetime import datetime

app = Flask(__name__)

# Connect to MongoDB using MongoDB Compass connection string
client = MongoClient('mongodb://localhost:27017/')
db = client['attendance_system']
students_collection = db['students']
attendance_collection = db['attendance']

# Home page
@app.route('/')
def home():
    return render_template('index.html')

# Register a new student
@app.route('/register', methods=['POST'])
def register():
    reg_number = request.form['reg_number']
    image = request.files['image']
    image_path = f"static/uploads/{reg_number}.jpg"
    image.save(image_path)

    # Load the image and generate face encoding
    student_image = face_recognition.load_image_file(image_path)
    face_encoding = face_recognition.face_encodings(student_image)[0]

    # Store the student's details in MongoDB
    students_collection.insert_one({
        'reg_number': reg_number,
        'face_encoding': face_encoding.tolist()  # Convert numpy array to list
    })
    return redirect(url_for('home'))

# Mark attendance
@app.route('/attendance')
def attendance():
    video_capture = cv2.VideoCapture(0)

    while True:
        ret, frame = video_capture.read()
        rgb_frame = cv2.cvtColor(frame, cv2.COLOR_BGR2RGB)

        # Detect faces in the frame
        face_locations = face_recognition.face_locations(rgb_frame)
        face_encodings = face_recognition.face_encodings(rgb_frame, face_locations)

        for face_encoding in face_encodings:
            # Compare with registered students
            for student in students_collection.find():
                stored_encoding = student['face_encoding']
                match = face_recognition.compare_faces([stored_encoding], face_encoding)
                if match[0]:
                    reg_number = student['reg_number']
                    # Mark attendance in MongoDB
                    mark_attendance(reg_number)
                    return f"Attendance marked for {reg_number}"

        cv2.imshow('Video', frame)
        if cv2.waitKey(1) & 0xFF == ord('q'):
            break

    video_capture.release()
    cv2.destroyAllWindows()
    return "Attendance marked"

# Function to mark attendance in MongoDB
def mark_attendance(reg_number):
    now = datetime.now()
    attendance_collection.insert_one({
        'reg_number': reg_number,
        'date': now.strftime("%Y-%m-%d"),
        'time': now.strftime("%H:%M:%S")
    })

# Fetch attendance records
@app.route('/records')
def records():
    records = list(attendance_collection.find())
    return render_template('records.html', records=records)

if __name__ == '__main__':
    app.run(debug=True)