import pandas as pd
import nltk
from vaderSentiment.vaderSentiment import SentimentIntensityAnalyzer
from tqdm import tqdm
nltk.download('punkt_tab')

#df = pd.read_csv("reviews_with_aspects.csv")

#df = df.sample(    n=300,random_state=42).reset_index(drop=True)



#df = pd.read_csv("../data/fiction_books_merged.csv")  
#df = df.sample(n=50000,random_state=42).reset_index(drop=True) 


df = pd.read_csv("smallSample.csv")  
df = df.sample(n=300,random_state=42).reset_index(drop=True) 


df['review'] = df['review/summary'].astype(str) + ' ' + df['review/text'].astype(str)



analyzer = SentimentIntensityAnalyzer()
print(df.shape)


aspect_results = []

aspects = {

    "story": [
        "story", "plot", "storyline", "narrative",
        "twist", "conflict", "arc", "subplots",
        "pace", "progression"
    ],

    "characters": [
        "character", "characters", "protagonist",
        "hero", "heroine", "villain", "antagonist",
        "cast", "relationship", "chemistry",
        "dialogue", "development", "growth"
    ],

    "writing_style": [
        "writing", "writing style", "prose",
        "language", "descriptive", "description",
        "narration", "voice", "flow",
        "readable", "beautifully written",
        "well-written", "poetic"
    ],

    "theme": [
        "theme", "themes", "message",
        "meaning", "symbolism", "moral",
        "social commentary", "philosophy",
        "lesson", "idea"
    ],

    "ending": [
        "ending", "ending scene", "ending chapter",
        "finale", "conclusion", "resolution",
        "last chapter", "ending twist",
        "climax", "epilogue"
    ],

    "pacing": [
        "pacing", "pace", "fast-paced",
        "slow-paced", "slow", "quick",
        "dragged", "boring", "engaging",
        "page-turner"
    ],

    "worldbuilding": [
        "worldbuilding", "world",
        "setting", "universe",
        "environment", "magic system",
        "kingdom", "city", "atmosphere"
    ],

    "emotion": [
        "emotional", "emotion",
        "heartbreaking", "touching",
        "moving", "sad", "happy",
        "funny", "hilarious",
        "tearjerker", "emotional impact"
    ],

    "suspense": [
        "suspense", "tension",
        "thrilling", "thriller",
        "mystery", "mysterious",
        "unexpected", "surprising",
        "predictable", "cliffhanger"
    ],

    "romance": [
        "romance", "romantic",
        "love story", "relationship",
        "chemistry", "couple",
        "love interest"
    ],

    "humor": [
        "funny", "humor",
        "humorous", "comedy",
        "laugh", "witty",
        "sarcastic"
    ],

    "originality": [
        "original", "unique",
        "creative", "fresh",
        "innovative", "predictable",
        "cliche", "formulaic"
    ],

    "genre": [
        "fantasy", "science fiction",
        "sci-fi", "horror",
        "mystery", "thriller",
        "historical", "romance",
        "adventure", "crime"
    ],

    "readability": [
        "easy to read", "accessible",
        "complex", "confusing",
        "clear", "simple",
        "dense", "length"
    ]
}

#for idx, row in df.iterrows():
for idx, row in tqdm(df.iterrows(), total=len(df), desc="Processing reviews"):

    review = str(row["review"])

    sentences = nltk.sent_tokenize(review)


    for sentence in sentences:

        sentence_lower = sentence.lower()


        for main_aspect, keywords in aspects.items():

            for keyword in keywords:

                if keyword.lower() in sentence_lower:


                    score = analyzer.polarity_scores(sentence)


                    aspect_results.append({

                        "Book": row["Title"],
                        "Aspect": main_aspect,
                        "Keyword": keyword,
                        "Sentence": sentence,
                        "Sentiment": score["compound"]

                    })

                    break


    aspect_df = pd.DataFrame(aspect_results)

print(aspect_df.head(20))


book_aspects = (
    aspect_df
    .groupby(
        ["Book","Aspect"]
    )["Sentiment"]
    .mean()
    .reset_index()
)

print(book_aspects.head()) 


book_aspects = (
    aspect_df
    .groupby(["Book", "Aspect"])["Sentiment"]
    .mean()
    .unstack(fill_value=0)
    .reset_index()
)

final_df = df.merge(
    book_aspects,
    left_on="Title",
    right_on="Book",
    how="left"
)

final_df.to_csv("books_with_aspect_sentiments.csv", index=False)  

df1 = pd.read_csv("books_with_aspect_sentiments.csv")


print(df1.head()) 