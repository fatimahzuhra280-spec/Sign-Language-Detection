# mengambil gambar tangan
import os # membuat folder otomatis
import cv2

# Folder utama untuk menyimpan dataset hasil capture
DATA_DIR = './data'

# Jika folder belum ada, maka akan dibuat otomatis
if not os.path.exists(DATA_DIR):
    os.makedirs(DATA_DIR)

# Jumlah gambar yang akan diambil untuk setiap kelas
dataset_size = 100

# Daftar kelas yang akan dikumpulkan datanya
# Terdiri dari:
# - Huruf A-Z
# - Angka 0-9
# - Kata BISINDO sederhana
classes = [
    # Huruf (A-Z)
     'A', 'B', 'C', 'D', 'E', 'F', 'G', 'H', 'I', 'J',
     'K', 'L', 'M', 'N', 'O', 'P', 'Q', 'R', 'S', 'T',
     'U', 'V', 'W', 'X', 'Y', 'Z',

    # Angka (1-9)
     '1', '2', '3', '4', '5', '6', '7', '8', '9',
    

    # Kata 
     'MAKAN', 'MINUM','AKU', 'MELIHAT',
     'KAMU', 'TIDUR', 'SAYA', 'MANDI', 
     'BERDIRI', 'RUMAH', 'PERKENALKAN', 
     'MINTA', 'TULI', 'NGAPAIN', 'NANGIS', 
     'MAKE UP', 'DEMAM', 'DIAM', 'MAU', 'PEREMPUAN'

]

# Mengaktifkan kamera (0 = webcam default)
cap = cv2.VideoCapture(0)

# Loop untuk setiap kelas (huruf, angka, kata)
for label in classes:

    # Membuat folder khusus untuk setiap label/kelas
    class_dir = os.path.join(DATA_DIR, label)
    if not os.path.exists(class_dir):
        os.makedirs(class_dir)

    print(f'Collecting data for class: {label}')

    # Tahap 1: Menunggu user siap sebelum pengambilan data
    while True:
        ret, frame = cap.read()

        # Menampilkan instruksi di layar
        cv2.putText(frame,
                    f'Kelas: {label} - Tekan Q untuk mulai!',
                    (30, 50),
                    cv2.FONT_HERSHEY_SIMPLEX,
                    1.0,
                    (0, 255, 0),
                    2,
                    cv2.LINE_AA)

        cv2.imshow('frame', frame)

        # Jika tombol Q ditekan, mulai pengambilan data
        if cv2.waitKey(25) & 0xFF == ord('q'):
            break

    # Tahap 2: Mengambil dataset gambar dari webcam
    # counter : penanda nomor urut file yang tersimpan
    # counter = len(os.listdir(class_dir))  # menambah jumlah dataset 
    counter = 0
    while counter < dataset_size:
        ret, frame = cap.read()

        # Menampilkan progress pengambilan data
        cv2.putText(frame,
                    f'{label}: {counter}/{dataset_size}',
                    (30, 50),
                    cv2.FONT_HERSHEY_SIMPLEX,
                    1.0,
                    (0, 255, 0),
                    2,
                    cv2.LINE_AA)

        cv2.imshow('frame', frame)

        # Delay kecil agar frame stabil
        cv2.waitKey(25)

        # Menyimpan gambar ke folder sesuai label
        cv2.imwrite(os.path.join(class_dir, f'{counter}.jpg'), frame)

        counter += 1

# Menutup kamera setelah semua data selesai dikumpulkan
cap.release()

# Menutup semua window OpenCV
cv2.destroyAllWindows()