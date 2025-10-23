# İşlenmiş Veri Klasörü

Bu klasör `data_preprocessing.py` ve `feature_engineering.py` tarafından oluşturulan işlenmiş veri dosyalarını içerir.

## Oluşturulan Dosyalar

- `salaries_processed.csv` - Temizlenmiş ve encode edilmiş veri

## Oluşturma

```bash
cd ../..
python src/data_preprocessing.py
```

Bu komut:
1. Ham veriyi yükler
2. Eksik değerleri işler
3. Aykırı değerleri temizler
4. Kategorik değişkenleri encode eder
5. İşlenmiş veriyi bu klasöre kaydeder
