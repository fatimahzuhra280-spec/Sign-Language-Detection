# mengubah gambar menjadi data koordinat (landmark)
import os
import pickle
import mediapipe as mp
import cv2

# Inisialisasi MediaPipe Hands untuk mendeteksi tangan
# static_image_mode=True → cocok untuk dataset gambar 
# min_detection_confidence=0.3 → batas minimal keyakinan deteksi
mp_hands = mp.solutions.hands
hands = mp_hands.Hands(static_image_mode=True, min_detection_confidence=0.3)

# Folder dataset utama
DATA_DIR = './data'

# List untuk menyimpan fitur (landmark tangan) dan label kelas
data = []
labels = []

# Loop semua folder kelas (A-Z, 0-9, kata)
for dir_ in os.listdir(DATA_DIR):

    # Path folder tiap kelas
    dir_path = os.path.join(DATA_DIR, dir_)

    # Lewati jika bukan folder (misalnya file lain)
    if not os.path.isdir(dir_path):
        continue

    # Loop semua gambar dalam setiap kelas
    for img_path in os.listdir(dir_path):

        # Membaca gambar
        img = cv2.imread(os.path.join(dir_path, img_path))

        # Jika gambar tidak bisa dibaca, skip
        if img is None:
            continue

        # Konversi BGR (OpenCV) ke RGB (MediaPipe butuh RGB)
        img_rgb = cv2.cvtColor(img, cv2.COLOR_BGR2RGB)

        # Proses deteksi tangan pada gambar
        results = hands.process(img_rgb)

        # Jika tangan terdeteksi
        if results.multi_hand_landmarks:

            # Tempat menyimpan koordinat landmark tangan
            data_aux = []

            # Loop semua tangan yang terdeteksi
            for hand_landmarks in results.multi_hand_landmarks:

                # Ambil semua titik landmark (x, y)
                for lm in hand_landmarks.landmark:
                    data_aux.append(lm.x)
                    data_aux.append(lm.y)

            # ----------------------------------------------------
            # NORMALISASI DATA (PENTING UNTUK MACHINE LEARNING)
            # ----------------------------------------------------
            # Target: setiap data harus memiliki 84 fitur

            # Jika hanya 42 fitur (1 tangan saja), tambahkan 0
            if len(data_aux) == 42:
                data_aux += [0] * 42

            # Jika terlalu banyak fitur, potong agar tetap 84
            elif len(data_aux) > 84:
                data_aux = data_aux[:84]

            # Simpan hanya jika panjang data sesuai standar (84 fitur)
            if len(data_aux) == 84:
                data.append(data_aux)   # data landmark
                labels.append(dir_)     # label kelas (nama folder)

# ----------------------------------------------------
# SIMPAN DATASET KE FILE PICKLE
# ----------------------------------------------------
with open('data.pickle', 'wb') as f:
    pickle.dump({'data': data, 'labels': labels}, f)

# Output informasi hasil dataset
print("Dataset siap!")
print("Total data:", len(data))