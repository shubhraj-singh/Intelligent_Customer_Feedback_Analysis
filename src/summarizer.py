# src/summarizer.py
from transformers import pipeline

# instantiate summarizer (can be heavy)
def get_summarizer(model_name='facebook/bart-large-cnn'):
    return pipeline("summarization", model=model_name, tokenizer=model_name)

def short_and_long_summary(text, summarizer, short_max=45, long_max=150):
    short = summarizer(text, max_length=short_max, min_length=10, do_sample=False)[0]['summary_text']
    long = summarizer(text, max_length=long_max, min_length=50, do_sample=False)[0]['summary_text']
    return short, long

if __name__ == '__main__':
    s = get_summarizer()
    example = "Very long feedback ... (insert long text here)"
    print(short_and_long_summary(example, s))
