# 🚀 Hızlı Başlangıç Rehberi

## 📋 Ön Gereksinimler

- Python 3.9+
- pip
- Kaggle hesabı

## 🔧 Kurulum Adımları

### 1. Repository'yi klonlayın

```bash
git clone https://github.com/yourusername/ai-career-insights.git
cd ai-career-insights
```

### 2. Virtual environment oluşturun

```bash
python -m venv venv
source venv/bin/activate  # Mac/Linux
# venv\Scripts\activate   # Windows
```

### 3. Gerekli paketleri yükleyin

```bash
pip install -r requirements.txt
```

### 4. Kaggle API'yi kurun

1. [Kaggle](https://www.kaggle.com) hesabınıza giriş yapın
2. Account > API > Create New API Token
3. İndirilen `kaggle.json` dosyasını `~/.kaggle/` klasörüne taşıyın
4. Dosya izinlerini ayarlayın:

```bash
chmod 600 ~/.kaggle/kaggle.json
```

### 5. Veriyi indirin

**Otomatik (önerilen):**

```bash
chmod +x download_data.sh
./download_data.sh
```

**Manuel:**

```bash
cd data/raw
kaggle datasets download -d ruchi798/data-science-job-salaries
unzip data-science-job-salaries.zip
cd ../..
```

## 🎯 Proje Akışı

### Adım 1: Keşifsel Veri Analizi (EDA)

```bash
jupyter notebook notebooks/01_eda.ipynb
```

Bu notebook şunları içerir:
- ✅ Veri yükleme ve temel istatistikler
- ✅ Maaş dağılımı analizi
- ✅ Deneyim seviyesi etkisi
- ✅ Remote çalışma analizi
- ✅ Coğrafi analiz
- ✅ Görselleştirmeler

### Adım 2: Veri Ön İşleme

```bash
python src/data_preprocessing.py
```

**Çıktı:** `data/processed/salaries_processed.csv`

İşlemler:
- Eksik değer kontrolü
- Aykırı değer temizleme
- Kategorik encoding
- Metin temizleme

### Adım 3: Özellik Mühendisliği

Bu adım `train_model.py` içinde otomatik olarak çalışır, ancak test için:

```bash
python src/feature_engineering.py
```

Oluşturulan özellikler:
- Seniority level extraction
- Experience score
- TF-IDF features
- Geographical features

### Adım 4: Model Eğitimi

```bash
python src/train_model.py
```

**Çıktı:**
- `models/best_salary_predictor.pkl` - En iyi model
- `models/best_salary_predictor_results.json` - Performans metrikleri
- `models/model_comparison.png` - Karşılaştırma grafiği

Eğitilen modeller:
1. Linear Regression (Baseline)
2. Ridge Regression
3. Lasso Regression
4. Random Forest
5. XGBoost
6. CatBoost

### Adım 5: Tahmin Testi

```bash
python src/predict_salary.py
```

Demo tahminler görüntülenir.

### Adım 6: Web Uygulamasını Çalıştırma

```bash
streamlit run app/streamlit_app.py
```

Tarayıcınızda `http://localhost:8501` açılır.

## 📊 Örnek Kullanım

### Python Kodu ile Tahmin

```python
from src.predict_salary import SalaryEstimator

estimator = SalaryEstimator()

result = estimator.predict_with_confidence(
    job_title='Senior Data Scientist',
    experience_level='SE',
    employment_type='FT',
    remote_ratio=100,
    company_size='L',
    company_location='US'
)

print(f"Tahmini Maaş: ${result['prediction']:,.0f}")
print(f"Güven Aralığı: ${result['lower_bound']:,.0f} - ${result['upper_bound']:,.0f}")
```

## 🐛 Sorun Giderme

### ImportError: No module named 'xxx'

```bash
pip install -r requirements.txt --upgrade
```

### Kaggle API hatası

```bash
# Kaggle CLI'yi yeniden yükleyin
pip install --upgrade kaggle

# API token'ınızı kontrol edin
ls -la ~/.kaggle/
cat ~/.kaggle/kaggle.json
```

### Model bulunamadı hatası

```bash
# Önce modeli eğitin
python src/train_model.py
```

### NLTK data hatası

```python
import nltk
nltk.download('stopwords')
nltk.download('wordnet')
nltk.download('punkt')
```

## 📝 Geliştirme Modunda Çalıştırma

```bash
# Auto-reload ile Jupyter
jupyter notebook --NotebookApp.iopub_data_rate_limit=1000000000

# Streamlit ile auto-reload
streamlit run app/streamlit_app.py --server.runOnSave true
```

## 🧪 Test

```bash
# Tüm pipeline'ı test et
python -m pytest tests/

# Specific modül test
python src/data_preprocessing.py
python src/feature_engineering.py
python src/predict_salary.py
```

## 🚀 Deployment

### Streamlit Cloud

1. GitHub'a push edin
2. [share.streamlit.io](https://share.streamlit.io) adresine gidin
3. Repository'nizi bağlayın
4. `app/streamlit_app.py` dosyasını seçin
5. Deploy!

### Render

1. `render.yaml` oluşturun
2. Render dashboard'dan deploy edin

## 📚 Ek Kaynaklar

- [Kaggle Dataset](https://www.kaggle.com/datasets/ruchi798/data-science-job-salaries)
- [Streamlit Docs](https://docs.streamlit.io)
- [Scikit-learn Docs](https://scikit-learn.org)
- [XGBoost Docs](https://xgboost.readthedocs.io)

## ❓ Sık Sorulan Sorular

**S: Veri nereden geliyor?**  
C: Kaggle'dan Data Science Job Salaries veri seti kullanılıyor.

**S: Hangi modeli kullanmalıyım?**  
C: `train_model.py` otomatik olarak en iyi modeli seçer (genellikle XGBoost veya Random Forest).

**S: Kendi verimi nasıl eklerim?**  
C: `data/raw/` klasörüne CSV formatında ekleyin ve aynı sütun isimlerini kullanın.

**S: API olarak kullanabilir miyim?**  
C: Evet! FastAPI ile API endpoint oluşturabilirsiniz (opsiyonel).

---

**🎉 Başarılar! Sorularınız için issue açabilirsiniz.**
