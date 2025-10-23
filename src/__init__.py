"""
AI Career Insights - Source Package
-----------------------------------
İş ilanı verilerinden maaş tahmini için makine öğrenmesi modülleri.

Modüller:
- data_preprocessing: Veri temizleme ve ön işleme
- feature_engineering: Özellik mühendisliği ve NLP
- train_model: Model eğitimi ve karşılaştırma
- predict_salary: Maaş tahmini fonksiyonları
"""

__version__ = '1.0.0'
__author__ = 'Can Uzlaş'

from . import data_preprocessing
from . import feature_engineering
from . import train_model
from . import predict_salary

__all__ = [
    'data_preprocessing',
    'feature_engineering', 
    'train_model',
    'predict_salary'
]
