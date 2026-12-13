# AI NLP Sentiment Analizi

Türkçe ve İngilizce metinler için duygu analizi yapan iki bileşenli NLP projesi.

## Yapı

- `backend/`: FastAPI API ve NLP modeli
- `frontend/`: Streamlit kullanıcı arayüzü
- `.streamlit/config.toml`: Streamlit tema ayarları
- `.env.example`: Ortam değişkenleri örneği

## Kurulum

Python 3.11 veya daha yeni sürüm önerilir. TensorFlow, Python 3.14'te varsayılan olarak kurulmaz;
Python 3.11-3.13 sürümlerinde isteğe bağlı TensorFlow bağımlılığı etkinleştirilir.

```powershell
py -3 -m venv .venv
.\.venv\Scripts\Activate.ps1
python -m pip install --upgrade pip
pip install -r backend\requirements.txt
pip install -r frontend\requirements.txt
pip install pytest
Copy-Item .env.example .env
```

## Çalıştırma

İki terminal kullanın:

```powershell
cd backend
uvicorn app:app --reload --host 127.0.0.1 --port 8000
```

```powershell
streamlit run frontend/app.py
```

`BACKEND_URL=http://127.0.0.1:8000` ayarlandığında Streamlit API'yi kullanır.
Ayarlanmadığında yerel hafif duygu analiz motoru çalışır.

## Transformer modeli

Varsayılan olarak dış model indirilmez ve uygulama yerel motorla çalışır. Hugging Face modelini etkinleştirmek için:

```dotenv
USE_TRANSFORMERS=true
MODEL_NAME=distilbert-base-uncased-finetuned-sst-2-english
```

Model ağırlıkları `.gitignore` kapsamına alınır ve repoya eklenmemelidir.

## API

- `GET /health`: servis durumunu döndürür
- `POST /predict`: JSON gövdesi `{"text":"Harika bir deneyimdi"}`

Örnek:

```powershell
Invoke-RestMethod -Uri http://127.0.0.1:8000/predict -Method Post -ContentType "application/json" -Body '{"text":"Harika bir deneyimdi"}'
```

## Test

```powershell
python -m pytest -q
```

## Streamlit Community Cloud

Repository kökündeki Streamlit giriş dosyası `frontend/app.py` olarak ayarlanmalı.
`Secrets` kullanacaksanız `[ ]` biçiminde gerçek gizli bilgileri ekleyin ve
`.streamlit/secrets.toml` dosyasını Git'e eklemeyin.
