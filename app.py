import pandas as pd
from scipy.stats import spearmanr
from transformers import pipeline

# 1. ŁADOWANIE I CZYSZCZENIE DANYCH
print("Ładowanie pliku...")
df = pd.read_csv('reduced_dataset-release.csv', on_bad_lines='skip')

# Usunięcie pustych wartości z kluczowych kolumn
df.dropna(subset=['STOCK', 'DATE', 'TWEET', '1_DAY_RETURN', '3_DAY_RETURN', '7_DAY_RETURN'], inplace=True)

# Sprawdzenie, czy data ma prawidłowy format
df = df[pd.to_datetime(df['DATE'], format='%d/%m/%Y', errors='coerce').notna()]


# 2. ANALIZA SENTYMENTU FINBERT
print("Ładowanie modelu FinBERT (to może chwilę potrwać)...")
# finbert oceni sentyment na wyjściu jako 'positive', 'negative' lub 'neutral'
sentiment_pipeline = pipeline("sentiment-analysis", model="ProsusAI/finbert", device=0) # Zmień device=0 jeśli masz kartę graficzną NVIDIA (CUDA)

def get_finbert_score(text):
    try:
        # Finbert ma limit 512 tokenów per tekst
        result = sentiment_pipeline(str(text)[:512])[0]
        label = result['label']
        if label == 'positive': return 1
        elif label == 'negative': return -1
        else: return 0
    except:
        return 0

print("Przetwarzanie tweetów przez model NLP...")
# Wskazówka: Do testów kodu użyj df.head(500), żeby nie czekać godzinami
df['FINBERT_SCORE'] = df['TWEET'].apply(get_finbert_score).head(500)


# 3. AGREGACJA WYNIKÓW DZIENNYCH
print("Agregowanie danych dla poszczególnych spółek i dni...")
daily_data = df.groupby(['DATE', 'STOCK']).agg({
    'FINBERT_SCORE': 'mean',
    '1_DAY_RETURN': 'first',
    '3_DAY_RETURN': 'first',
    '7_DAY_RETURN': 'first',
    'TWEET': 'count'
}).reset_index()


# 4. OBLICZANIE KORELACJI
print("\n--- WYNIKI KORELACJI FINBERT ---")
windows = ['1_DAY_RETURN', '3_DAY_RETURN', '7_DAY_RETURN']

for window in windows:
    # Usuwamy ewentualne braki przy zepsutych zwrotach
    valid_data = daily_data.dropna(subset=['FINBERT_SCORE', window])
    
    corr, p_value = spearmanr(valid_data['FINBERT_SCORE'], valid_data[window])
    print(f"\nOkno: {window}")
    print(f"Korelacja Spearmana: {corr:.4f}")
    print(f"P-value: {p_value:.4e}")
    if p_value < 0.05:
        print(" -> Korelacja JEST istotna statystycznie!")
    else:
        print(" -> Brak istotności statystycznej.")