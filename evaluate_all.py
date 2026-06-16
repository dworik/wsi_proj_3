import os
import pandas as pd
from transformers import pipeline
from tqdm import tqdm

tqdm.pandas()

print("=== ETAP 1: ŁADOWANIE MODELU ===")
folder_modelu = os.path.abspath("moj_finansowy_model_gotowy")

print(f"Ładowanie własnego modelu z: {folder_modelu}")
moj_pipeline = pipeline("text-classification", model=folder_modelu, tokenizer=folder_modelu, device=0)

print("\n=== ETAP 2: ŁADOWANIE DANYCH Z KAGGLE ===")
df = pd.read_csv('reduced_dataset-release.csv', on_bad_lines='skip', low_memory=False)

# Zachowujemy tylko te wiersze, które mają tweety, daty i nazwy spółek
df.dropna(subset=['TWEET', 'DATE', 'STOCK'], inplace=True)
print(f"Ilość tweetów do oceny: {len(df)}")

def classify_tweet(text):
    try:
        wynik = moj_pipeline(str(text)[:512])[0]
        label = wynik['label']
        
        if label == 'LABEL_1': return 1
        elif label == 'LABEL_0': return -1
        else: return 0
    except:
        return 0

print("\n=== ETAP 3: WIELKIE OCENIANIE (TO MOŻE POTRWAĆ KILKA MINUT) ===")
df['MY_CUSTOM_SENTIMENT'] = df['TWEET'].progress_apply(classify_tweet)

print("\n=== ETAP 4: ZAPISYWANIE WYNIKÓW ===")
nazwa_pliku_wyjsciowego = 'ostateczne_dane_projektowe.csv'
df.to_csv(nazwa_pliku_wyjsciowego, index=False)

print(f"SUKCES! Gotowy zbiór został zapisany jako '{nazwa_pliku_wyjsciowego}'.")