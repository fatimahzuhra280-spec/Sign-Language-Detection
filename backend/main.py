# API yang menerima data dari frontend
# Mengimpor FastAPI untuk membuat REST API
from fastapi import FastAPI, File, UploadFile, Form

# Mengimpor middleware CORS agar frontend dapat mengakses backend
from fastapi.middleware.cors import CORSMiddleware

# Mengimpor fungsi prediksi bahasa isyarat dari file predict.py
from detector.predict import predict_sign


# Membuat objek aplikasi FastAPI
app = FastAPI()

# Konfigurasi CORS
# Mengizinkan semua domain, metode, dan header mengakses API
app.add_middleware(
    CORSMiddleware,
    allow_origins=["*"],      # Mengizinkan semua origin
    allow_credentials=True,   # Mengizinkan credential seperti cookie
    allow_methods=["*"],      # Mengizinkan semua metode HTTP
    allow_headers=["*"],      # Mengizinkan semua header
)

# Endpoint utama untuk mengecek apakah API berjalan
@app.get("/")
def home():
    return {
        "message": "Sign Language API Running"
    }


# Endpoint untuk melakukan prediksi gambar bahasa isyarat
@app.post("/predict")
async def predict(
    # Menerima file gambar yang diunggah pengguna
    file: UploadFile = File(...),

    # Menerima mode prediksi dari form data
    mode: str = Form(...)
):

    # Memanggil fungsi predict_sign untuk memproses gambar
    prediction, confidence = predict_sign(file)

    # Mengembalikan hasil prediksi dalam format JSON
    return {
        "prediction": prediction,  # Hasil klasifikasi
        "confidence": confidence   # Tingkat kepercayaan model
    }