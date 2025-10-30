# src/train_sentiment_model.py (skeleton)
import pandas as pd
from sklearn.model_selection import train_test_split
from transformers import DistilBertTokenizerFast, DistilBertForSequenceClassification, Trainer, TrainingArguments
import torch
import numpy as np
from sklearn.metrics import precision_recall_fscore_support, accuracy_score

LABEL_MAP = {'negative':0, 'neutral':1, 'positive':2}

def label_from_rating(r):
    if r <= 2: return 'negative'
    if r == 3: return 'neutral'
    return 'positive'

def compute_metrics(pred):
    labels = pred.label_ids
    preds = np.argmax(pred.predictions, axis=1)
    acc = accuracy_score(labels, preds)
    p,r,f,_ = precision_recall_fscore_support(labels, preds, average='macro')
    return {'accuracy':acc, 'precision':p, 'recall':r, 'f1':f}

def main():
    df = pd.read_csv('data/cleaned_feedback.csv')
    df['label'] = df['rating'].apply(label_from_rating).map(LABEL_MAP)
    train_df, test_df = train_test_split(df, test_size=0.2, random_state=42, stratify=df['label'])
    tokenizer = DistilBertTokenizerFast.from_pretrained('distilbert-base-uncased')
    # dataset class
    class SimpleDataset(torch.utils.data.Dataset):
        def __init__(self, texts, labels):
            self.enc = tokenizer(texts.tolist(), truncation=True, padding=True, max_length=256)
            self.labels = labels.tolist()
        def __len__(self): return len(self.labels)
        def __getitem__(self, idx):
            item = {k: torch.tensor(v[idx]) for k,v in self.enc.items()}
            item['labels'] = torch.tensor(self.labels[idx])
            return item
    train_ds = SimpleDataset(train_df['clean_text'], train_df['label'])
    val_ds = SimpleDataset(test_df['clean_text'], test_df['label'])
    model = DistilBertForSequenceClassification.from_pretrained('distilbert-base-uncased', num_labels=3)
    training_args = TrainingArguments(
        output_dir='models/distilbert_sentiment',
        num_train_epochs=2,
        per_device_train_batch_size=16,
        per_device_eval_batch_size=32,
        evaluation_strategy='epoch',
        save_strategy='epoch',
        logging_steps=50,
        learning_rate=2e-5,
        weight_decay=0.01
    )
    trainer = Trainer(model=model, args=training_args, train_dataset=train_ds, eval_dataset=val_ds, compute_metrics=compute_metrics)
    trainer.train()
    trainer.save_model('models/distilbert_sentiment')
    tokenizer.save_pretrained('models/distilbert_sentiment')
    print("Saved model to models/distilbert_sentiment")

if __name__ == '__main__':
    main()
