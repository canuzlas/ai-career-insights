# 📝 Proje Yapısı ve Dosya Açıklamaları

## 📁 Dizin Yapısı

```
ai-career-insights/
│
├── 📂 data/                           # Veri dosyaları
│   ├── 📂 raw/                        # Ham veri
│   │   └── salaries.csv               # Kaggle'dan indirilen orijinal veri
│   └── 📂 processed/                  # İşlenmiş veri
│       └── salaries_processed.csv     # Temizlenmiş ve encode edilmiş veri
│
├── 📂 notebooks/                      # Jupyter Notebook'lar
│   ├── 01_eda.ipynb                   # Keşifsel Veri Analizi
│   └── 02_modeling.ipynb              # Model geliştirme (opsiyonel)
│
├── 📂 src/                            # Kaynak kod modülleri
│   ├── data_preprocessing.py          # Veri ön işleme fonksiyonları
│   ├── feature_engineering.py         # Özellik mühendisliği ve NLP
│   ├── train_model.py                 # Model eğitimi ve karşılaştırma
│   └── predict_salary.py              # Tahmin fonksiyonları
│
├── 📂 app/                            # Web uygulaması
│   └── streamlit_app.py               # Streamlit web arayüzü
│
├── 📂 models/                         # Eğitilmiş modeller (otomatik oluşur)
│   ├── best_salary_predictor.pkl      # En iyi model
│   ├── best_salary_predictor_results.json  # Model metrikleri
│   └── model_comparison.png           # Karşılaştırma grafiği
│
├── 📄 requirements.txt                # Python bağımlılıkları
├── 📄 README.md                       # Proje ana dokümantasyonu
├── 📄 QUICKSTART.md                   # Hızlı başlangıç rehberi
├── 📄 .gitignore                      # Git ignore kuralları
└── 📄 download_data.sh                # Veri indirme script'i
```

## 📄 Dosya Açıklamaları

### 📂 `data/`

#### `data/raw/salaries.csv`
- **Kaynak:** Kaggle - Data Science Job Salaries
- **Boyut:** ~600 kayıt
- **Sütunlar:**
  - `work_year`: Çalışma yılı (2020-2023)
  - `experience_level`: Deneyim seviyesi (EN, MI, SE, EX)
  - `employment_type`: İş türü (FT, PT, CT, FL)
  - `job_title`: İş unvanı
  - `salary_in_usd`: Maaş (USD) - **hedef değişken**
  - `employee_residence`: Çalışan ülkesi
  - `company_location`: Şirket ülkesi
  - `company_size`: Şirket büyüklüğü (S, M, L)
  - `remote_ratio`: Uzaktan çalışma oranı (0, 50, 100)

#### `data/processed/salaries_processed.csv`
- Temizlenmiş ve işlenmiş veri
- Encode edilmiş kategorik değişkenler
- Temizlenmiş metin sütunları
- Yeni feature'lar eklenmiş

---

### 📂 `notebooks/`

#### `01_eda.ipynb`
**Keşifsel Veri Analizi Notebook'u**

**İçerik:**
1. 📦 Kütüphane import ve veri yükleme
2. 🔍 Veri kalitesi kontrolü
3. 💰 Maaş dağılımı analizi
4. 🎓 Deneyim seviyesi analizi
5. 🏠 Uzaktan çalışma analizi
6. 🏢 Şirket büyüklüğü analizi
7. 🌍 Coğrafi analiz
8. 💼 İş unvanı analizi
9. 📅 Yıllık trend analizi
10. 🔗 Korelasyon analizi
11. 📊 Özet içgörüler

**Görselleştirmeler:**
- Histogram, box plot, violin plot
- Bar chart, line chart
- Heatmap
- Plotly interactive charts

---

### 📂 `src/`

#### `data_preprocessing.py`
**Veri Ön İşleme Modülü**

**Fonksiyonlar:**
- `load_data()`: Veriyi yükle
- `handle_missing_values()`: Eksik değerleri işle
- `remove_outliers()`: Aykırı değerleri temizle
- `encode_categorical()`: Kategorik encode
- `clean_text()`: Metin temizleme
- `preprocess_pipeline()`: Tam pipeline

**Kullanım:**
```python
from data_preprocessing import preprocess_pipeline
df_processed, encoders = preprocess_pipeline()
```

#### `feature_engineering.py`
**Özellik Mühendisliği Modülü**

**Fonksiyonlar:**
- `extract_seniority_level()`: İş başlığından seviye çıkar
- `create_experience_score()`: Deneyim skoru oluştur
- `extract_job_keywords()`: Anahtar kelime çıkar
- `get_tfidf_features()`: TF-IDF vektörleri
- `get_sentence_embeddings()`: BERT embeddings
- `create_geographical_features()`: Coğrafi özellikler
- `feature_engineering_pipeline()`: Tam pipeline

**Kullanım:**
```python
from feature_engineering import feature_engineering_pipeline
df_fe, artifacts = feature_engineering_pipeline(df, use_embeddings=False)
```

#### `train_model.py`
**Model Eğitimi Modülü**

**SalaryPredictor Sınıfı:**
- Model eğitimi ve değerlendirme
- Çoklu model karşılaştırma
- En iyi model seçimi
- Model kaydetme

**Modeller:**
1. Linear Regression
2. Ridge Regression
3. Lasso Regression
4. Random Forest
5. XGBoost
6. CatBoost

**Kullanım:**
```bash
python src/train_model.py
```

#### `predict_salary.py`
**Tahmin Modülü**

**SalaryEstimator Sınıfı:**
- Model yükleme
- Input preprocessing
- Tahmin yapma
- Güven aralığı hesaplama

**Kullanım:**
```python
from predict_salary import SalaryEstimator

estimator = SalaryEstimator()
result = estimator.predict(
    job_title='Data Scientist',
    experience_level='SE',
    remote_ratio=100,
    company_size='L'
)
```

---

### 📂 `app/`

#### `streamlit_app.py`
**Web Uygulaması**

**Sayfalar:**
1. 🔮 Maaş Tahmini - İnteraktif tahmin arayüzü
2. 📈 Veri Analizi - İstatistikler ve grafikler
3. ℹ️ Hakkında - Proje bilgisi

**Özellikler:**
- Kullanıcı dostu arayüz
- Real-time tahmin
- İnteraktif görselleştirmeler
- Model performans metrikleri

**Kullanım:**
```bash
streamlit run app/streamlit_app.py
```

---

### 📂 `models/`

#### `best_salary_predictor.pkl`
- Eğitilmiş en iyi model
- Joblib ile serialize edilmiş
- Feature names ve metadata içerir

#### `best_salary_predictor_results.json`
```json
{
    "Linear Regression": {
        "R2": 0.85,
        "MAE": 12500,
        "RMSE": 18000,
        "MAPE": 15.3
    },
    ...
}
```

#### `model_comparison.png`
- Model performans karşılaştırma grafiği
- 4 panel: R², MAE, RMSE, MAPE

---

### 📄 Root Dosyalar

#### `requirements.txt`
Tüm Python bağımlılıkları:
- pandas, numpy
- scikit-learn, xgboost, catboost
- matplotlib, seaborn, plotly
- streamlit
- nltk, sentence-transformers

#### `README.md`
- Proje açıklaması
- Kurulum talimatları
- Teknoloji yığını
- Model performansı
- Kullanım örnekleri

#### `QUICKSTART.md`
- Adım adım kurulum
- Sorun giderme
- Örnek komutlar
- SSS

#### `.gitignore`
Git'te ignore edilecek dosyalar:
- `__pycache__/`
- `*.pyc`
- `data/raw/*.csv`
- `models/*.pkl`
- `.env`

#### `download_data.sh`
Veri indirme otomasyonu:
```bash
chmod +x download_data.sh
./download_data.sh
```

---

## 🔄 Veri Akışı

```
1. RAW DATA (Kaggle)
   ↓
2. data_preprocessing.py
   ↓
3. feature_engineering.py
   ↓
4. train_model.py
   ↓
5. TRAINED MODEL (models/*.pkl)
   ↓
6. predict_salary.py / streamlit_app.py
   ↓
7. PREDICTIONS
```

---

## 📊 Model Pipeline

```
INPUT (Job Details)
  ↓
Text Cleaning
  ↓
Feature Engineering
  ↓
Encoding
  ↓
TF-IDF / Embeddings
  ↓
MODEL PREDICTION
  ↓
OUTPUT (Salary Estimate)
```

---

## 🎯 En İyi Pratikler

1. **Veri İndirme:** Önce `download_data.sh` çalıştırın
2. **EDA:** Veriyi anlamak için notebook'u inceleyin
3. **Pipeline:** Sırayla script'leri çalıştırın
4. **Model:** En az bir kez `train_model.py` çalıştırın
5. **Test:** `predict_salary.py` ile test edin
6. **Deploy:** `streamlit run` ile web uygulamasını çalıştırın

---

## 📞 Destek

Sorular için:
- GitHub Issues
- Pull Requests
- Discussion Board

**Happy Coding! 🚀**
