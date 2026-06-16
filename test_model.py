import os
from transformers import pipeline

folder_modelu = os.path.abspath("moj_finansowy_model_gotowy")
print(f"Szukam modelu w lokalizacji: {folder_modelu}")

if not os.path.exists(folder_modelu):
    print("BŁĄD: Nie znaleziono folderu z modelem")
    exit()

print("Ładowanie modelu...")
moj_pipeline = pipeline("text-classification", model=folder_modelu, tokenizer=folder_modelu, device=0)

test_tweets = [
    "Tesla reports record high profits, stock is up 20% today! Excellent news.",
    "The company faces bankruptcy after massive fraud scandal and huge losses.",
    "Amazon"
]

print("\n--- TEST SUROWYCH WYNIKÓW MODELU ---")
for text in test_tweets:
    surowy_wynik = moj_pipeline(text)[0]
    
    print(f"\nTweet: '{text}'")
    print(f"Surowy wynik: {surowy_wynik}")