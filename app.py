# menampilkan hasil deteksi secara real-time melalui browser
# * ================= IMPORT LIBRARY ================= */
from flask import Flask, render_template, Response  # Flask untuk web server
import pickle  # untuk load model ML
import cv2  # OpenCV untuk kamera dan image processing
import mediapipe as mp  # untuk deteksi tangan.
import numpy as np  # untuk operasi data numerik

# ================= FLASK APP =================
app = Flask(__name__)  # membuat aplikasi Flask utk membuat web server

# ================= LOAD MODEL =================
model_dict = pickle.load(open('model.p', 'rb'))  # load file model hasil training
model = model_dict['model']  # ambil model dari dictionary

# ================= CAMERA =================
cap = cv2.VideoCapture(0)  # akses webcam (0 = kamera default)

# ================= MEDIAPIPE SETUP =================
mp_hands = mp.solutions.hands  # modul deteksi tangan
mp_drawing = mp.solutions.drawing_utils  # modul untuk menggambar landmark

# inisialisasi deteksi tangan
hands = mp_hands.Hands(
    static_image_mode=False,       # mode video realtime
    max_num_hands=2,               # maksimal 2 tangan
    min_detection_confidence=0.5,  # threshold deteksi awal
    min_tracking_confidence=0.5    # threshold tracking
)

# ================= FRAME GENERATOR =================
def generate_frames():

    while True:

        # ambil frame dari kamera
        success, frame = cap.read()
        if not success:
            break  # jika gagal ambil frame, keluar loop

        # ukuran frame
        H, W, _ = frame.shape

        # konversi BGR ke RGB (MediaPipe butuh RGB)
        frame_rgb = cv2.cvtColor(frame, cv2.COLOR_BGR2RGB)

        # proses deteksi tangan
        results = hands.process(frame_rgb)

        # ================= JIKA TANGAN TERDETEKSI =================
        if results.multi_hand_landmarks:

            data_aux = []  # fitur untuk model
            x_ = []  # koordinat x
            y_ = []  # koordinat y

            # looping setiap tangan
            for hand_landmarks in results.multi_hand_landmarks:

                # gambar landmark tangan
                mp_drawing.draw_landmarks(
                    frame,
                    hand_landmarks,
                    mp_hands.HAND_CONNECTIONS
                )

                # ambil semua titik landmark
                for lm in hand_landmarks.landmark:
                    data_aux.append(lm.x)  # x coordinate
                    data_aux.append(lm.y)  # y coordinate
                    x_.append(lm.x)
                    y_.append(lm.y)

            # ================= NORMALISASI DATA =================
            # jika hanya 1 tangan (42 fitur), tambah padding
            if len(data_aux) == 42:
                data_aux += [0] * 42

            # ================= PREDIKSI MODEL =================
            if len(data_aux) == 84:

                # ubah ke numpy array dan prediksi
                prediction = model.predict([np.asarray(data_aux)])

                # hasil label
                label = str(prediction[0])

                # bounding box tangan
                x1, y1 = int(min(x_) * W), int(min(y_) * H)
                x2, y2 = int(max(x_) * W), int(max(y_) * H)

                # gambar kotak di tangan
                cv2.rectangle(frame, (x1, y1), (x2, y2), (0, 255, 0), 2)

                # tampilkan teks hasil prediksi
                cv2.putText(
                    frame,
                    label,
                    (x1, y1 - 10),
                    cv2.FONT_HERSHEY_SIMPLEX,
                    1,
                    (0, 255, 0),
                    2
                )

        # ================= ENCODE FRAME =================
        ret, buffer = cv2.imencode('.jpg', frame)  # convert ke jpg
        frame = buffer.tobytes()  # ubah ke bytes

        # streaming ke browser
        yield (b'--frame\r\n'
               b'Content-Type: image/jpeg\r\n\r\n' + frame + b'\r\n')


# ================= ROUTES =================
@app.route('/')
def home():
    return render_template('index.html')  # halaman utama

@app.route('/detect')
def detect():
    return render_template('detect.html')  # halaman deteksi

@app.route('/video')
def video():
    return Response(
        generate_frames(),
        mimetype='multipart/x-mixed-replace; boundary=frame'
    )  # stream video ke frontend


# ================= RUN SERVER =================
if __name__ == "__main__":
    app.run(host='0.0.0.0', port=5000, debug=True)  # jalankan Flask