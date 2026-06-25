// ================= CANVAS & CONTEXT =================
// Membuat canvas virtual untuk mengambil frame dari video
const canvas = document.createElement("canvas");

// Mengambil context 2D untuk menggambar video ke canvas
const ctx = canvas.getContext("2d");

// ================= ELEMENT HTML =================
// Mengambil elemen video dari HTML
const video = document.getElementById("video");

// Tombol start dan stop
const startBtn = document.getElementById("startBtn"); 
const stopBtn = document.getElementById("stopBtn");

// Elemen untuk menampilkan hasil prediksi
const predictionText = document.getElementById("prediction");
const confidenceText = document.getElementById("confidence");
const sentenceText = document.getElementById("sentence");

// ================= VARIABEL GLOBAL =================
// Stream kamera (webcam)
let stream;

// Menyimpan hasil kata/huruf menjadi kalimat
let accumulatedSentence = []; 

// ================= START CAMERA =================
// Fungsi untuk menyalakan kamera
async function startCamera() {
    try {
        // Mengambil izin kamera dari browser
        stream = await navigator.mediaDevices.getUserMedia({
            video: {
                width: 1280,  // resolusi lebar
                height: 720   // resolusi tinggi
            },
            audio: false // tanpa audio
        });

        // Menampilkan stream ke elemen video
        video.srcObject = stream;

        // Memulai video
        await video.play();

        console.log("Kamera berhasil dinyalakan.");

    } catch (error) {
        // Jika kamera gagal dibuka
        console.error("Gagal membuka kamera:", error);
        alert("Kamera tidak bisa dibuka. Pastikan Anda menggunakan localhost / Live Server dan memberi izin kamera.");
    }
}

// ================= STOP CAMERA =================
// Fungsi untuk mematikan kamera
function stopCamera() {
    if (stream) {
        // Menghentikan semua track kamera
        stream.getTracks().forEach(track => {
            track.stop();
        });

        // Menghapus stream dari video
        video.srcObject = null;
        stream = null;

        console.log("Kamera dimatikan.");
    }
}

// ================= BUTTON EVENT =================
// Event ketika tombol START ditekan
startBtn.addEventListener("click", () => {

    // Reset kalimat setiap kali start ulang
    accumulatedSentence = [];
    sentenceText.innerText = "Belum ada Hasil";

    // Menyalakan kamera
    startCamera();
});

// Event ketika tombol STOP ditekan
stopBtn.addEventListener("click", () => {

    // Mematikan kamera
    stopCamera();
});

// ================= FETCH API (PREDICTION) =================
// Fungsi untuk mengambil hasil prediksi dari backend (Python/FastAPI)
async function getPrediction() {

    // Jika kamera belum aktif, hentikan proses
    if (!stream || video.videoWidth === 0) return;

    // Set ukuran canvas sesuai video
    canvas.width = video.videoWidth;
    canvas.height = video.videoHeight;

    // Menggambar frame video ke canvas
    ctx.drawImage(video, 0, 0);

    // Mengubah canvas menjadi file gambar (blob)
    canvas.toBlob(async (blob) => {
        if (!blob) return;

        // Membuat form data untuk dikirim ke backend
        const formData = new FormData();

        // Menambahkan gambar frame
        formData.append("file", blob, "frame.jpg"); 
        
        // Parameter tambahan agar backend tidak error (FastAPI)
        formData.append("mode", "letter"); 

        try {
            // Mengirim data ke server Python (FastAPI)
            const response = await fetch("http://127.0.0.1:8000/predict", {
                method: "POST",
                body: formData
            });

            // Jika response error
            if (!response.ok) {
                throw new Error(`Server Python merespon dengan status: ${response.status}`);
            }

            // Mengambil data JSON dari backend
            const data = await response.json();

            // Debug hasil backend di console
            console.log("Data asli dari Python Backend:", data);

            // ================= AUTO DETECT RESPONSE FORMAT =================
            // Mengantisipasi berbagai nama variabel dari backend
            const hasilPrediksi = data.prediction || data.class || data.label || data.hasil || "-";
            const hasilAkurasi = data.confidence ?? data.accuracy ?? data.persentase ?? 0;

            // Menampilkan hasil ke UI
            predictionText.innerText = hasilPrediksi;
            confidenceText.innerText = hasilAkurasi + "%";

            // ================= LOGIKA KALIMAT =================
            // Hanya proses jika hasil valid dan akurasi tinggi
            if (hasilPrediksi !== "-" && hasilPrediksi !== "Bukan Huruf" && hasilAkurasi > 70) {
                
                // Cegah duplikasi huruf/kata berulang
                if (accumulatedSentence[accumulatedSentence.length - 1] !== hasilPrediksi) {
                    
                    // Tambahkan ke array kalimat
                    accumulatedSentence.push(hasilPrediksi);

                    // Gabungkan jadi kalimat
                    sentenceText.innerText = accumulatedSentence.join(" ");
                }
            }

        } catch (error) {
            // Error jaringan / CORS / server down
            console.error("Gagal mengambil prediksi dari API:", error);
        }
    }, "image/jpeg");
}

// ================= AUTO RUN =================
// Menjalankan deteksi otomatis setiap 2 detik
setInterval(() => {
    getPrediction();
}, 2000);