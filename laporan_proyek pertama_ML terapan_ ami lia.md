# Laporan Proyek Machine Learning - Ami Lia Rizki

## Latar belakang proyek

Kualitas anggur (wine) merupakan salah satu faktor penting yang memengaruhi harga jual dan preferensi konsumen. Dalam industri minuman, khususnya anggur, produsen harus mampu menjaga konsistensi kualitas produknya agar tetap kompetitif di pasaran. Oleh karena itu, diperlukan sebuah pendekatan analitis berbasis data untuk membantu mengukur dan memprediksi kualitas anggur secara objektif berdasarkan karakteristik kimiawinya.

Dengan kemajuan teknologi, machine learning dapat dimanfaatkan untuk memodelkan hubungan antara komposisi kimia anggur dan kualitasnya. Hal ini tidak hanya mempercepat proses evaluasi, tetapi juga meningkatkan akurasi penilaian kualitas secara keseluruhan. Penelitian ini relevan dengan industri makanan dan minuman serta berpotensi untuk meningkatkan efisiensi produksi dan kepuasan pelanggan.

**Rubrik/Kriteria Tambahan (Opsional)**:
Beberapa penelitian sebelumnya menunjukkan bahwa model klasifikasi dapat diterapkan untuk membantu industri minuman dalam mengidentifikasi standar kualitas produk, sehingga mengurangi ketergantungan pada tester manusia [1].
[1] Cortez, P., Cerdeira, A., Almeida, F., Matos, T., & Reis, J. (2009). Modeling wine preferences by data mining from physicochemical properties. Decision Support Systems, 47(4), 547–553.

## Business Understanding
### Problem Statements

1. Bagaimana cara memprediksi kualitas anggur berdasarkan atribut kimia yang terkandung di dalamnya?

2. Algoritma machine learning apa yang paling efektif dalam klasifikasi kualitas wine?


### Goals

1. Membangun model prediksi kualitas wine dari data fitur-fitur kimia menggunakan pendekatan klasifikasi.

2. Melakukan evaluasi terhadap beberapa algoritma (Decision Tree dan Random Forest) untuk menentukan model terbaik berdasarkan metrik evaluasi.




### Solution statements
1. Mengimplementasikan dua algoritma klasifikasi: Decision Tree sebagai baseline model dan Random Forest sebagai model ansambel yang dapat meningkatkan performa.

2. Melakukan tuning hyperparameter terhadap kedua model menggunakan GridSearchCV untuk mendapatkan kombinasi parameter terbaik.

3. Menilai performa masing-masing model menggunakan metrik klasifikasi seperti akurasi, precision, recall, F1-score, dan ROC-AUC.

## Data Understanding
Dataset yang digunakan adalah dataset kualitas wine merah dari UCI Machine Learning Repository, yang dapat diakses melalui tautan berikut: https://archive.ics.uci.edu/ml/datasets/wine+quality

### Variabel-variabel pada Restaurant UCI dataset adalah sebagai berikut:

Dataset yang digunakan dalam proyek ini adalah dataset kualitas wine merah yang terdiri dari 1599 baris data dan 12 kolom fitur. Setiap baris merepresentasikan satu sampel wine dengan berbagai fitur kimia dan fisik yang diukur, serta kolom target yaitu quality yang menunjukkan kualitas wine dalam skala 0–10.

- fixed acidity: kadar asam tetap

- volatile acidity: kadar asam yang mudah menguap

- citric acid: kadar asam sitrat

- residual sugar: sisa gula setelah fermentasi

- chlorides: kadar klorida

- free sulfur dioxide: sulfur dioksida bebas

- total sulfur dioxide: total sulfur dioksida

- density: kepadatan

- pH: tingkat keasaman

- sulphates: kadar sulfat

- alcohol: kadar alkohol

- quality: label target (nilai kualitas wine)

Berdasarkan hasil eksplorasi awal, seluruh kolom pada dataset memiliki nilai yang lengkap tanpa adanya missing value. Tipe data yang digunakan pada setiap kolom sebagian besar berupa float64, sedangkan kolom quality bertipe int64.

-sanjutnya terdapat 240 baris duplikat yang ditemykan melalui kode data_wine.duplicated().sum() 

Secara statistik, nilai-nilai pada tiap fitur memiliki variasi yang cukup besar. Sebagai contoh, kadar alkohol berada pada rentang 8.4 hingga 14.9, sedangkan nilai kualitas wine (kolom quality) berkisar antara 3 hingga 8, dengan mayoritas nilai berada di angka 5 dan 6. Nilai-nilai ini diperoleh dari hasil observasi menggunakan fungsi .info(), .describe(), serta analisis duplikasi data menggunakan .duplicated().sum().

## Data Preparation

-   kode data_wine = data_wine.drop_duplicates() berfungsi untuk menghapus semua baris duplikat tersebut dari dataset, sehingga hanya menyisakan satu versi dari setiap baris yang identik.

Kemudian, kode data_wine.duplicated().sum() dijalankan kembali untuk memastikan bahwa semua duplikat telah dihapus. Jika berhasil, hasil dari perintah ini akan menunjukkan angka nol, yang berarti tidak ada lagi data yang duplikat. sehingga tidak terdapat lagi data duplikat

- Pada fitur citric acid, terdapat nilai 0 yang tidak masuk akal dalam konteks kimiawi. Oleh karena itu, nilai 0 pada kolom tersebut diganti menjadi NaN menggunakan fungsi replace(), lalu dilakukan imputasi dengan median menggunakan SimpleImputer.Langkah ini penting untuk menjaga integritas data karena citric acid tidak seharusnya bernilai nol.

-Setelah dilakukan imputasi, dilakukan pengecekan ulang untuk memastikan tidak ada nilai NaN yang tersisa dalam dataset. Hasilnya, tidak ditemukan nilai kosong pada semua kolom.

-Dataset awal memiliki kolom quality yang merepresentasikan tingkat kualitas wine dengan skala numerik (biasanya dari 3 sampai 8). Untuk menyederhanakan proses klasifikasi dan fokus pada pemisahan kualitas tinggi dan rendah, variabel quality ditransformasikan menjadi biner:
Label 1 diberikan untuk wine dengan kualitas lebih dari 6.5 (wine berkualitas tinggi),Label 0 diberikan untuk wine dengan kualitas 6.5 atau kurang (wine berkualitas sedang/ rendah).Tujuan dari transformasi ini adalah untuk membentuk permasalahan klasifikasi biner agar model dapat membedakan dengan lebih jelas antara dua kategori kualitas wine.

-Setelah memisahkan fitur (X) dan target (y), data dibagi menjadi dua bagian:67% untuk data latih (X_train, y_train), 33% untuk data uji (X_test, y_test), Pembagian ini dilakukan menggunakan fungsi train_test_split 

-Distribusi kelas dalam variabel target quality menunjukkan ketidakseimbangan, di mana sebagian besar data termasuk dalam kelas 0 (non-high-quality wine). Hal ini dapat menyebabkan model cenderung bias terhadap kelas mayoritas.Untuk mengatasi hal ini, digunakan teknik SMOTE (Synthetic Minority Oversampling Technique). SMOTE membuat sampel sintetis dari kelas minoritas (label 1) untuk menyeimbangkan jumlah data antara kedua kelas. Setelah SMOTE, distribusi kelas menjadi seimbang (masing-masing 50%), yang dibuktikan melalui:
0    0.5
1    0.5


-

## Modeling
Dua algoritma digunakan dalam proses pemodelan:
1. Decision Tree
Algoritma ini membagi data berdasarkan fitur yang paling informatif menggunakan kriteria seperti Gini atau Entropy. Decision Tree sederhana dan mudah diinterpretasi, namun rentan terhadap overfitting.

2. Random Forest
Merupakan metode ansambel yang membentuk banyak pohon keputusan dan menggabungkan prediksinya. Random Forest lebih stabil dan cenderung memiliki performa lebih baik dari Decision Tree, namun interpretasinya lebih kompleks.

## Model Development

- Decision Tree Classifier
Model Decision Tree dikembangkan menggunakan pendekatan GridSearchCV untuk mencari nilai optimal dari parameter max_depth dan random_state. Proses tuning dilakukan dengan 10-fold cross-validation, dengan hasil sebagai berikut:
rameters = {'max_depth':[1, 3, 5, 10, 15, 20, 30],'random_state':[1945]}

Hasil GridSearchCV menunjukkan bahwa parameter terbaik adalah:{'max_depth': 10, 'random_state': 1945}

- Random Forest Classifier
Model Random Forest juga dituning menggunakan GridSearchCV dengan kombinasi beberapa parameter sebagai berikut:
parameters = {
    'n_estimators': [50, 100, 200, 300, 400],
    'max_features': ['sqrt', 'log2', None],
    'max_samples': [0.6, 0.8, 0.9],
    'random_state': [542],
    'n_jobs': [4]
}

Hasil tuning menunjukkan konfigurasi terbaik sebagai berikut:{'n_estimators': 100, 'max_features': 'sqrt', 'max_samples': 0.9, 'random_state': 542, 'n_jobs': 4}

 model akhir yang digunakan untuk evaluasi memiliki parameter sebagai berikut:forest_best_clf = RandomForestClassifier(
    n_estimators=100,
    max_features="sqrt",
    max_samples=0.9,
    random_state=542,
    n_jobs=4,
    class_weight='balanced'
)
Model ini dipilih karena memberikan performa terbaik berdasarkan metrik evaluasi (F1-Score, ROC-AUC, Precision-Recall AUC), terutama dalam menangani data tidak seimbang melalui class_weight='balanced'.

## Evaluation
Evaluasi dilakukan dengan beberapa metrik utama:
Pada tahap evaluasi, dua model yang diuji adalah Decision Tree dan Random Forest dengan parameter terbaik yang diperoleh dari proses tuning hyperparameter. Metrik evaluasi yang digunakan meliputi Accuracy, F1-Score, ROC-AUC, Precision-Recall AUC, serta classification report.

- Akurasi: Proporsi prediksi benar dari seluruh data uji.

- Precision: Seberapa tepat model dalam memprediksi kelas positif.

- Recall: Kemampuan model dalam menemukan semua kasus positif.

- F1-Score: Harmonik rata-rata dari precision dan recall.

- ROC-AUC: Luas di bawah kurva ROC, mengukur kemampuan klasifikasi model secara keseluruhan.

- Precision-Recall AUC: Cocok digunakan untuk data yang tidak seimbang.

Dari hasil evaluasi:
- Model Decision Tree menggunakan parameter max_depth=10 dan random_state=1945. Model ini dievaluasi pada data uji dan menghasilkan akurasi sebesar 81%, F1-Score 0,48, ROC-AUC 0,75, serta Precision-Recall AUC sebesar 0,44. Dari classification report, terlihat bahwa model ini memberikan performa yang baik pada kelas mayoritas (kelas 0) dengan precision 0,93 dan recall 0,84. Namun, performa pada kelas minoritas (kelas 1) masih lebih rendah, dengan precision 0,39 dan recall 0,63.

- Model Random Forest dengan parameter terbaik (n_estimators=100, max_features='sqrt', max_samples=0.9, dan random_state=542) memberikan skor cross-validation sebesar 92,8% dan Out-of-Bag (OOB) score sebesar 92,8%. Saat diuji pada data uji, model ini menghasilkan akurasi sebesar 83%, F1-Score 0,51, ROC-AUC 0,87, serta Precision-Recall AUC 0,47. Berdasarkan classification report, model menunjukkan performa seimbang dengan precision 0,94 dan recall 0,86 pada kelas mayoritas, serta precision 0,42 dan recall 0,65 pada kelas minoritas..





