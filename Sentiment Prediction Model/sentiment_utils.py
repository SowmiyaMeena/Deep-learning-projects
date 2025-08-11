import re
from tensorflow.keras.preprocessing.sequence import pad_sequences

def clean_text(text):
    text = text.lower()
    text = re.sub(r'[^a-zA-Z0-9\s]', '', text)
    return text

def preprocess_and_predict(text, tokenizer, model, max_length):
    cleaned = clean_text(text)
    seq = tokenizer.texts_to_sequences([cleaned])
    pad = pad_sequences(seq, maxlen=max_length, padding='post')
    score = model.predict(pad)[0][0]
    return {
        'positive': round(float(score), 3),
        'negative': round(1 - float(score), 3)
    }