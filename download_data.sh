#!/bin/bash

# AI Career Insights - Veri İndirme Script'i
# Bu script Kaggle'dan Data Science Job Salaries veri setini indirir

echo "======================================================================"
echo "📦 AI Career Insights - Veri İndirme"
echo "======================================================================"

# Kaggle API kontrolü
if ! command -v kaggle &> /dev/null
then
    echo "❌ Kaggle CLI bulunamadı!"
    echo "💡 Lütfen önce Kaggle CLI'yi yükleyin:"
    echo "   pip install kaggle"
    echo ""
    echo "📝 Kaggle API token'ınızı da ayarlayın:"
    echo "   1. Kaggle.com'da Account > API > Create New API Token"
    echo "   2. İndirilen kaggle.json dosyasını ~/.kaggle/ klasörüne taşıyın"
    echo "   3. chmod 600 ~/.kaggle/kaggle.json"
    exit 1
fi

echo "✅ Kaggle CLI bulundu!"
echo ""

# data/raw klasörüne git
cd "$(dirname "$0")/data/raw" || exit

echo "📂 Hedef klasör: $(pwd)"
echo ""

# Veri setini indir
echo "📥 Veri seti indiriliyor..."
kaggle datasets download -d ruchi798/data-science-job-salaries

if [ $? -eq 0 ]; then
    echo "✅ İndirme başarılı!"
    echo ""
    
    # Zip dosyasını aç
    echo "📦 Dosya açılıyor..."
    unzip -o data-science-job-salaries.zip
    
    if [ $? -eq 0 ]; then
        echo "✅ Dosya başarıyla açıldı!"
        
        # Zip dosyasını sil
        echo "🗑️  Zip dosyası siliniyor..."
        rm data-science-job-salaries.zip
        
        echo ""
        echo "======================================================================"
        echo "✅ VERİ İNDİRME TAMAMLANDI!"
        echo "======================================================================"
        echo "📊 Veri dosyası: $(pwd)/salaries.csv"
        echo ""
        echo "🎯 Sonraki adımlar:"
        echo "   1. jupyter notebook notebooks/01_eda.ipynb"
        echo "   2. python src/data_preprocessing.py"
        echo "   3. python src/train_model.py"
        echo "   4. streamlit run app/streamlit_app.py"
        echo "======================================================================"
    else
        echo "❌ Dosya açılırken hata oluştu!"
        exit 1
    fi
else
    echo "❌ İndirme başarısız!"
    echo "💡 Kaggle API ayarlarınızı kontrol edin."
    exit 1
fi
