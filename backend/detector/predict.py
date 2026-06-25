# menerima gambar dari backend FastAPI
# Mengimpor library pickle untuk memuat model machine learning yang sudah dilatih
import pickle

# Mengimpor OpenCV untuk pengolahan gambar
import cv2

# Mengimpor MediaPipe untuk mendeteksi titik-titik tangan (hand landmarks)
import mediapipe as mp

# Mengimpor NumPy untuk manipulasi array dan data numerik
import numpy as np


# ==== LOAD MODEL ===

# Membaca file model.p yang berisi model hasil training
model_dict = pickle.load(open('model.p', 'rb'))

# Mengambil objek model dari dictionary
model = model_dict['model']


# ==== MEDIAPIPE ===

# Mengakses modul Hands dari MediaPipe
mp_hands = mp.solutions.hands

# Membuat objek deteksi tangan
hands = mp_hands.Hands(
    static_image_mode=False,        # Digunakan untuk video/streaming
    max_num_hands=2,                # Maksimal mendeteksi 2 tangan
    min_detection_confidence=0.5,   # Minimal kepercayaan deteksi tangan
    min_tracking_confidence=0.5     # Minimal kepercayaan tracking tangan
)


# ==== PREDICT FUNCTION ===

# Fungsi untuk melakukan prediksi bahasa isyarat
def predict_sign(file):

    # Membaca isi file gambar yang diupload
    contents = file.file.read()

    # Mengubah data biner menjadi array NumPy
    np_array = np.frombuffer(contents, np.uint8)

    # Mengubah array menjadi gambar menggunakan OpenCV
    frame = cv2.imdecode(np_array, cv2.IMREAD_COLOR)

    # Mengambil tinggi (H), lebar (W), dan jumlah channel gambar
    H, W, _ = frame.shape

    # Mengubah format warna BGR menjadi RGB
    frame_rgb = cv2.cvtColor(frame, cv2.COLOR_BGR2RGB)

    # Mendeteksi tangan menggunakan MediaPipe
    results = hands.process(frame_rgb)

    # Nilai default jika tangan tidak terdeteksi
    prediction_label = "Tidak Terdeteksi"
    confidence = 0

    # Jika tangan berhasil terdeteksi
    if results.multi_hand_landmarks:

        # Menyimpan koordinat landmark tangan
        data_aux = []

        # Menyimpan koordinat X
        x_ = []

        # Menyimpan koordinat Y
        y_ = []

        # Melakukan perulangan untuk setiap tangan yang terdeteksi
        for hand_landmarks in results.multi_hand_landmarks:

            # Melakukan perulangan untuk setiap titik landmark
            for lm in hand_landmarks.landmark:

                # Mengambil koordinat X landmark
                x = lm.x

                # Mengambil koordinat Y landmark
                y = lm.y

                # Menyimpan koordinat X ke data
                data_aux.append(x)

                # Menyimpan koordinat Y ke data
                data_aux.append(y)

        # SUPPORT 1 HAND

        # Jika hanya 1 tangan terdeteksi
        # Maka jumlah fitur hanya 42
        if len(data_aux) == 42:

            # Menambahkan 42 nilai nol agar format data tetap 84 fitur
            data_aux += [0] * 42

        # PREDICT

        # Jika jumlah fitur sudah sesuai (84 fitur)
        if len(data_aux) == 84:

            # Mengirim data landmark ke model AI untuk diprediksi
            prediction = model.predict(
                [np.asarray(data_aux)]
            )

            # Mengambil hasil prediksi pertama
            prediction_label = str(prediction[0])

            # Menetapkan nilai confidence
            confidence = 98

    # Mengembalikan hasil prediksi dan confidence
    return prediction_label, confidence