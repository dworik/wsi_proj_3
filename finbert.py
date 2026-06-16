import pandas as pd
import torch
from transformers import AutoTokenizer, AutoModelForSequenceClassification
from tqdm import tqdm
import numpy as np

print("=== ETAP 1: ŁADOWANIE DANYCH ===")
plik_wejsciowy = 'ostateczne_dane_projektowe.csv'
print(f"Wczytywanie {plik_wejsciowy}...")
df = pd.read_csv(plik_wejsciowy, low_memory=False)

df['TWEET'] = df['TWEET'].fillna("")
tweets = df['TWEET'].astype(str).tolist()

print("\n=== ETAP 2: ŁADOWANIE FinBERTa ===")
device = torch.device('cuda' if torch.cuda.is_available() else 'cpu')
print(f"Używane urządzenie: {device}")

tokenizer = AutoTokenizer.from_pretrained("ProsusAI/finbert")
model = AutoModelForSequenceClassification.from_pretrained("ProsusAI/finbert", use_safetensors=True)
model.to(device)
model.eval()

batch_size = 64 
predictions = []

print("\n=== ETAP 3: URUCHOMIENIE FinBERTa NA CAŁYM ZBIORZE ===")
with torch.no_grad():
    for i in tqdm(range(0, len(tweets), batch_size)):
        batch_tweets = tweets[i:i + batch_size]
        
        # Tokenizacja tekstu do limitu 128 znaków
        inputs = tokenizer(batch_tweets, padding=True, truncation=True, max_length=128, return_tensors="pt")
        
        # Wrzucenie na GPU
        inputs = {key: val.to(device) for key, val in inputs.items()}
        
        # Predykcja
        outputs = model(**inputs)
        logits = outputs.logits
        predicted_classes = torch.argmax(logits, dim=-1).cpu().numpy()
        
        predictions.extend(predicted_classes)

# Mapowanie wyników FinBERTa z liczb na czytelny tekst
label_mapping = {0: 'Positive', 1: 'Negative', 2: 'Neutral'}
final_labels = [label_mapping[pred] for pred in predictions]

print("\n=== ETAP 4: ZAPISYWANIE POŁĄCZONYCH WYNIKÓW ===")
df['FINBERT_SENTIMENT'] = final_labels

nazwa_pliku_wyjsciowego = 'df_master_ML_READY_with_all_sentiments.csv'
df.to_csv(nazwa_pliku_wyjsciowego, index=False)

print(f"\nplik zapisany jako: '{nazwa_pliku_wyjsciowego}'.")