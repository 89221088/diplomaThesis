import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
from surprise import Dataset, Reader, SVD
from surprise.model_selection import train_test_split, cross_validate 
from surprise import accuracy
import requests
import zipfile
import io
import os  
from transformers import pipeline


import numpy
print(numpy.__version__) 

import os
print(os.environ.get("HTTP_PROXY"))
print(os.environ.get("HTTPS_PROXY"))


import requests
import urllib3.util.connection as conn

# Disable IPv6
conn.HAS_IPV6 = False

print(requests.get("https://huggingface.co").status_code)
# import dataset
#df = pd.read_csv("../data/fiction_books_merged.csv")

#print head 
#print(df.head())  
 


sentiment_pipeline = pipeline('sentiment-analysis', model='nlptown/bert-base-multilingual-uncased-sentiment')

text = "The movie was absolutely fantastic! I loved every moment of it."

result = sentiment_pipeline(text)[0]

label_map = {
    '1 star': 'Very Negative',
    '2 stars': 'Negative',
    '3 stars': 'Neutral',
    '4 stars': 'Positive',
    '5 stars': 'Very Positive'
}

custom_label = label_map[result['label']]
confidence_percentage = result['score'] * 100

print(f"Sentiment: {custom_label}")
print(f"Confidence: {confidence_percentage:.2f}%")