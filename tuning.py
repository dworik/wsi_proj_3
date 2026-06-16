import torch
import pandas as pd
import numpy as np
from datasets import load_dataset
from transformers import AutoTokenizer, AutoModelForSequenceClassification, TrainingArguments, Trainer, pipeline
import evaluate

device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
if torch.cuda.is_available():
    print(f"karta graficzna: {torch.cuda.get_device_name(0)}")
else:
    print("Nie znaleziono karty.")

print("\n=== ETAP 1: POBIERANIE DANYCH DO NAUKI ===")

dataset = load_dataset("zeroshot/twitter-financial-news-sentiment")

model_name = "distilbert-base-uncased"
tokenizer = AutoTokenizer.from_pretrained(model_name)

def tokenize_function(examples):
    return tokenizer(examples["text"], padding="max_length", truncation=True, max_length=128)

tokenized_datasets = dataset.map(tokenize_function, batched=True)

print("\n=== ETAP 2: TRENOWANIE MODELU ===")
model = AutoModelForSequenceClassification.from_pretrained(model_name, num_labels=3)
model.to(device)

metric = evaluate.load("accuracy")
def compute_metrics(eval_pred):
    logits, labels = eval_pred
    predictions = np.argmax(logits, axis=-1)
    return metric.compute(predictions=predictions, references=labels)

training_args = TrainingArguments(
    output_dir="./moje_wyniki_treningu",
    eval_strategy="epoch",
    learning_rate=2e-5,
    per_device_train_batch_size=8,  
    per_device_eval_batch_size=8,
    num_train_epochs=3, 
    weight_decay=0.01,
    logging_steps=10
)

trainer = Trainer(
    model=model,
    args=training_args,
    train_dataset=tokenized_datasets["train"],
    eval_dataset=tokenized_datasets["validation"],
    compute_metrics=compute_metrics,
)

print("Rozpoczynam trening...")
trainer.train()

print("\nZapisywanie wytrenowanego modelu na dysku...")
trainer.save_model("./moj_finansowy_model_gotowy")
tokenizer.save_pretrained("./moj_finansowy_model_gotowy")

print("\n=== ETAP 3: UŻYCIE MODELU NA DANYCH PROJEKTOWYCH ===")
moj_pipeline = pipeline("text-classification", model="./moj_finansowy_model_gotowy", tokenizer="./moj_finansowy_model_gotowy", device=0 if torch.cuda.is_available() else -1)

df_kaggle = pd.read_csv('reduced_dataset-release.csv', on_bad_lines='skip', low_memory=False)
df_kaggle.dropna(subset=['TWEET'], inplace=True)

df_test = df_kaggle.head(50).copy()

def classify_tweet(text):
    try:
        wynik = moj_pipeline(str(text)[:512])[0]
        label = wynik['label']
        
        if label == 'LABEL_1': return 1
        elif label == 'LABEL_0': return -1
        else: return 0
    except:
        return 0

df_test['MY_CUSTOM_SENTIMENT'] = df_test['TWEET'].apply(classify_tweet)

print("\n--- WYNIKI DLA PIERWSZYCH KILKU TWEETÓW ---")
print(df_test[['TWEET', 'MY_CUSTOM_SENTIMENT', 'LSTM_POLARITY']].head(50))

df_test.to_csv("ocenione_moim_modelem.csv", index=False)