# Models Klasörü

Bu klasör eğitilmiş makine öğrenmesi modellerini içerir.

## Oluşturulan Dosyalar

Modelleri eğittikten sonra şu dosyalar oluşturulur:

- `best_salary_predictor.pkl` - En iyi performans gösteren model
- `best_salary_predictor_results.json` - Model performans metrikleri
- `model_comparison.png` - Model karşılaştırma grafiği

## Model Eğitimi

```bash
cd ..
python src/train_model.py
```

## Model Kullanımı

```python
from src.predict_salary import SalaryEstimator

# Model yükle
estimator = SalaryEstimator('models/best_salary_predictor.pkl')

# Tahmin yap
prediction = estimator.predict(
    job_title='Data Scientist',
    experience_level='SE',
    employment_type='FT',
    remote_ratio=100,
    company_size='L',
    company_location='US'
)

print(f"Tahmini Maaş: ${prediction:,.0f}")
```

## Not

Model dosyaları `.gitignore` ile ignore edilmiştir. Her kullanıcı kendi modelini eğitmelidir.
