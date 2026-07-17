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
import random
import spacy
from nltk.sentiment import SentimentIntensityAnalyzer

import numpy
print(numpy.__version__) 
import nltk

nltk.download("vader_lexicon")


# import dataset
#df = pd.read_csv("../data/fiction_books_merged.csv") 



#nlp = spacy.load("en_core_web_sm")


#print("spaCy is installed successfully!")
#review = "The characters were amazing, but the ending was disappointing."

#doc = nlp(review)

#for token in doc:
#    print(token.text, token.lemma_, token.pos_) 


aspect_keywords = {
    "characters": [
        "character",
        "characters",
        "hero",
        "heroine",
        "protagonist",
        "villain",
        "figure",
        "personality"
    ],

    "plot": [
        "plot",
        "story",
        "storyline",
        "narrative",
        "events"
    ],

    "writing_style": [
        "writing",
        "style",
        "editing",
        "edited",
        "prose",
        "language",
        "description"
    ],

    "theme": [
        "theme",
        "message",
        "book",
        "point"
    ],

    "ending": [
        "ending",
        "conclusion",
        "finale",
        "resolution"
    ]
}
df = pd.read_csv("../data/fiction_books_merged.csv") 


sia = SentimentIntensityAnalyzer()


def analyze_review(review):

    results = []

    # split review into sentences
    sentences = review.split(".")

    for sentence in sentences:

        sentence = sentence.strip()

        if not sentence:
            continue

        # check aspects
        for aspect in aspect_keywords:

            if aspect in sentence.lower():

                score = sia.polarity_scores(sentence)["compound"]

                if score > 0.05:
                    sentiment = "positive"

                elif score < -0.05:
                    sentiment = "negative"

                else:
                    sentiment = "neutral"


                results.append({
                    "aspect": aspect,
                    "sentiment": sentiment,
                    "score": score
                })

    return results 


review = df["review/text"].iloc[10] 

print(review)

results = analyze_review(review)

print("Printing results:")
print(results)