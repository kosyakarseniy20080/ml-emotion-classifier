import joblib
import torch
import numpy as np


def load_preprocessor(path):
    return joblib.load(path)

def preprocess_text(text, preprocessor, max_len=50):
    word2idx = preprocessor['word2idx']
    tokens = text.lower().split()
    indices = [word2idx.get(t, 0) for t in tokens]
    if len(indices) < max_len:
        indices += [0] * (max_len - len(indices))
    else:
        indices = indices[:max_len]
    return torch.tensor([indices], dtype=torch.long)