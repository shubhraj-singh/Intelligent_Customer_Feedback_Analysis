# src/dataset_generator.py
import csv
import random
from datetime import datetime, timedelta
import lorem   # pip install lorem

SOURCES = ['email', 'chat', 'social_media', 'survey', 'in_app']
POSITIVES = [
    "Great product, loved the experience.",
    "Very satisfied with the customer service.",
    "Good value for money, will recommend.",
    "Fast delivery and excellent packaging.",
]
NEUTRALS = [
    "Product is okay, nothing special.",
    "Average experience, expected some improvements.",
    "The app works as intended.",
]
NEGATIVES = [
    "Terrible user experience, crashed often.",
    "Late delivery and item was damaged.",
    "Customer support didn't help at all.",
    "Product stopped working within a week."
]

def random_feedback():
    polarity = random.choices(['positive','neutral','negative'], weights=[0.45,0.2,0.35])[0]
    if polarity == 'positive':
        template = random.choice(POSITIVES)
        extra = " " + lorem.sentence()
    elif polarity == 'neutral':
        template = random.choice(NEUTRALS)
        extra = ""
    else:
        template = random.choice(NEGATIVES)
        extra = " " + lorem.sentence()
    # add small noise
    if random.random() < 0.1:
        template = template.replace(".", "!!!")
    return template + extra, polarity

def generate_csv(path='data/simulated_feedback.csv', n=1500):
    start = datetime.now() - timedelta(days=180)
    with open(path, 'w', newline='', encoding='utf-8') as f:
        writer = csv.writer(f)
        writer.writerow(['id','source','datetime','feedback_text','rating'])
        for i in range(1, n+1):
            dt = start + timedelta(minutes=random.randint(0, 180*24*60))
            src = random.choice(SOURCES)
            text, polarity = random_feedback()
            # synthetic rating correlated with polarity
            rating = random.choices([1,2,3,4,5], weights=[0.05,0.1,0.25,0.35,0.25])[0]
            if polarity == 'positive' and rating < 4:
                rating = random.randint(4,5)
            if polarity == 'negative' and rating > 3:
                rating = random.randint(1,3)
            writer.writerow([i, src, dt.isoformat(), text, rating])

if __name__ == '__main__':
    generate_csv()
    print("Generated data/simulated_feedback.csv")