# melakukan deteksi bahasa isyarat
import pickle
import cv2
import mediapipe as mp
import numpy as np

# ----------------------------------------------------
# MEMUAT MODEL MACHINE LEARNING YANG SUDAH DILATIH
# ----------------------------------------------------
# model.p berisi hasil training (misalnya Random Forest)
model_dict = pickle.load(open('./model.p', 'rb'))
model = model_dict['model']

# Mengaktifkan kamera (webcam default)
cap = cv2.VideoCapture(0)

# Inisialisasi MediaPipe Hands
mp_hands = mp.solutions.hands
mp_drawing = mp.solutions.drawing_utils

# Konfigurasi deteksi tangan untuk video real-time
hands = mp_hands.Hands(
    static_image_mode=False,          # mode video 
    max_num_hands=2,                  # maksimal 2 tangan
    min_detection_confidence=0.5,     # minimal kepercayaan deteksi awal
    min_tracking_confidence=0.5       # minimal kepercayaan tracking tangan
)

# ----------------------------------------------------
# LOOP UTAMA (REAL-TIME DETECTION)
# ----------------------------------------------------
while True:

    # Membaca frame dari kamera
    ret, frame = cap.read()
    if not ret:
        break

    # Mendapatkan ukuran frame (tinggi, lebar)
    H, W, _ = frame.shape

    # Konversi BGR (OpenCV) ke RGB (MediaPipe)
    frame_rgb = cv2.cvtColor(frame, cv2.COLOR_BGR2RGB)

    # Proses deteksi tangan
    results = hands.process(frame_rgb)

    # Jika tangan terdeteksi
    if results.multi_hand_landmarks:

        data_aux = []  # fitur landmark
        x_ = []        # koordinat x untuk bounding box
        y_ = []        # koordinat y untuk bounding box

        # Loop setiap tangan yang terdeteksi
        for hand_landmarks in results.multi_hand_landmarks:

            # Gambar titik dan garis tangan di frame
            mp_drawing.draw_landmarks(
                frame,
                hand_landmarks,
                mp_hands.HAND_CONNECTIONS
            )

            # Ambil semua landmark tangan
            for lm in hand_landmarks.landmark:
                x = lm.x
                y = lm.y

                data_aux.append(x)
                data_aux.append(y)

                x_.append(x)
                y_.append(y)

        # ----------------------------------------------------
        # PENYESUAIAN FITUR (SUPPORT 1 TANGAN)
        # ----------------------------------------------------
        # Jika hanya 1 tangan terdeteksi (42 fitur), tambahkan 0
        if len(data_aux) == 42:
            data_aux += [0] * 42

        # ----------------------------------------------------
        # PREDIKSI JIKA DATA SESUAI (84 FITUR)
        # ----------------------------------------------------
        if len(data_aux) == 84:

            # Mengubah data menjadi array numpy untuk model
            prediction = model.predict([np.asarray(data_aux)])

            # Hasil prediksi label (huruf/angka/kata)
            label = str(prediction[0])

            # Membuat bounding box berdasarkan posisi tangan
            x1, y1 = int(min(x_) * W), int(min(y_) * H)
            x2, y2 = int(max(x_) * W), int(max(y_) * H)

            # Menggambar kotak di sekitar tangan
            cv2.rectangle(frame, (x1, y1), (x2, y2), (0, 0, 0), 3)

            # Menampilkan hasil prediksi di atas tangan
            cv2.putText(frame, label, (x1, y1 - 10),
                        cv2.FONT_HERSHEY_SIMPLEX,
                        1, (0, 0, 0), 2)

    # Menampilkan hasil ke layar
    cv2.imshow("frame", frame)

    # Tekan tombol 'q' untuk keluar dari program
    if cv2.waitKey(1) & 0xFF == ord('q'):
        break

# Melepas kamera setelah program selesai
cap.release()

# Menutup semua jendela OpenCV
cv2.destroyAllWindows()