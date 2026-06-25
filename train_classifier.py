# melatih model agar mengenali landmark tangan
# ----------------------------------------------------
# TRAINING MODEL MACHINE LEARNING (CLASSIFIER)
# ----------------------------------------------------

import pickle
import numpy as np

# Import algoritma Random Forest untuk klasifikasi
from sklearn.ensemble import RandomForestClassifier

# Untuk membagi data menjadi data training dan testing
from sklearn.model_selection import train_test_split

# Untuk mengecek akurasi model
from sklearn.metrics import accuracy_score

# ----------------------------------------------------
# MEMUAT DATASET HASIL EKSTRAKSI LANDMARK
# ----------------------------------------------------
data_dict = pickle.load(open('./data.pickle', 'rb'))

# Mengubah data menjadi array numpy agar bisa diproses model
data = np.asarray(data_dict['data'])
labels = np.asarray(data_dict['labels'])

# ----------------------------------------------------
# MEMBAGI DATA TRAINING DAN DATA TESTING
# ----------------------------------------------------
# 80% data untuk training, 20% untuk testing
# stratify=labels → memastikan setiap kelas seimbang
x_train, x_test, y_train, y_test = train_test_split(
    data,
    labels,
    test_size=0.2,
    shuffle=True,
    stratify=labels
)

# ----------------------------------------------------
# MEMBUAT MODEL RANDOM FOREST
# ----------------------------------------------------
# Random Forest = kumpulan banyak decision tree
model = RandomForestClassifier()

# Melatih model menggunakan data training
model.fit(x_train, y_train)

# ----------------------------------------------------
# PENGUJIAN MODEL
# ----------------------------------------------------
# Memprediksi data testing
y_predict = model.predict(x_test)

# Menghitung akurasi prediksi
score = accuracy_score(y_test, y_predict)

# Menampilkan hasil akurasi
print('{}% of samples were classified correctly!'.format(score * 100))

# ----------------------------------------------------
# MENYIMPAN MODEL HASIL TRAINING
# ----------------------------------------------------
with open('model.p', 'wb') as f:
    pickle.dump({'model': model}, f)

print('Model saved successfully!')