from sklearn.metrics.pairwise import cosine_similarity
import pandas as pd

from surprise import SVD 
from sklearn.metrics import mean_squared_error 
from sklearn.metrics import mean_absolute_error
import numpy as np

from surprise import Dataset, Reader, SVD
from surprise.model_selection import train_test_split
from surprise import accuracy 
from tqdm import tqdm

 
from sklearn.metrics.pairwise import cosine_similarity

from surprise.model_selection import train_test_split as surprise_train_test_split
from sklearn.preprocessing import StandardScaler 
from sklearn.model_selection import train_test_split 
from collections import defaultdict


scaler = StandardScaler()

#df1 = pd.read_csv("books_with_aspect_sentiments.csv") 

df = pd.read_csv("aspects_small_sample.csv") #50 000 reviews

#df = df.sample(n=5000,random_state=42).reset_index(drop=True) 

print(df.head())
print(df.shape) 

aspect_cols = [
    "story",
    "characters",
    "writing_style",
    "theme",
    "ending",
    "emotion",
    "genre",
    "humor",
    "originality",
    "pacing",
    "readability",
    "suspense",
    "worldbuilding"
]


book_aspects = (
    df.groupby("Title")[aspect_cols] #grouping BY ID TO AVOID DUPLICATE PROBLEM
      .mean() 
      .fillna(0)
)

print(book_aspects.head())



book_aspects_scaled = scaler.fit_transform(book_aspects)

similarity = cosine_similarity(book_aspects_scaled) #scaling so its more realistic


#similarity = cosine_similarity(book_aspects)

similarity_df = pd.DataFrame(
    similarity,
    index=book_aspects.index,
    columns=book_aspects.index
)

# similarity_df["Book A"].sort_values(ascending=False).head(6)  idea  


# Example book (first book in dataset)
example_book = "harry potter and the chamber of secrets"


print(f"Recommendations similar to '{example_book}':\n")

recommendations = (
    similarity_df[example_book]
    .sort_values(ascending=False)
    .iloc[1:6]   # Skip the book itself
)

top_book = recommendations.index[0]

print(recommendations)


 



comparison = pd.concat(
    [
        book_aspects.loc[example_book],
        book_aspects.loc[top_book]
    ],
    axis=1
)

comparison.columns = [example_book,top_book]

# Calculate average aspect score
comparison["Average"] = comparison[[example_book, top_book]].mean(axis=1)

# Sort highest aspects first
comparison = comparison.sort_values(
    "Average",
    ascending=False
)

print("\nAspect comparison:\n")
print(comparison)

####### FIGURE 

import matplotlib.pyplot as plt
import numpy as np

plot_data = comparison.sort_values("Average", ascending=False)

x = np.arange(len(plot_data.index))
width = 0.35

plt.figure(figsize=(10, 6))

plt.bar(
    x - width/2,
    plot_data[example_book],
    width,
    label=example_book,
    color="#4340DD"
)

plt.bar(
    x + width/2,
    plot_data[top_book],
    width,
    label=top_book,
    color="#DD408C"
)

plt.xticks(
    x,
    plot_data.index,
    rotation=45,
    ha="right"
)

plt.ylabel("Aspect score")
plt.xlabel("Aspect")
plt.title(
    f"Aspect-based similarity explanation:\n{example_book} vs {top_book}"
)

plt.legend()
plt.tight_layout()

plt.show()
#######################TESTIN RECS


train, test = train_test_split(
    df,
    test_size=0.2,
    random_state=42
)


def predict_rating(user_id, book, train, similarity_df, k=5):

    user_history = train[
        train["User_id"] == user_id
    ]

    # If user has no ratings
    if len(user_history) == 0:
        return train["review/score"].mean()


    # If book is unknown
    if book not in similarity_df.columns:
        return user_history["review/score"].mean()


    # Books rated by user
    #rated_books = [
     #    b for b in user_history["Book"]
      #  if b in similarity_df.index
    # ]
    #FIXED  


    ratings = (
    user_history
    .groupby("book")["review/score"] ####### ID INSTEAD OF BOOK
    .mean()
)

    rated_books = ratings.index.intersection(
    similarity_df.index
    ).tolist() 
    
    
    rated_books = ( 
    user_history["Book"]
    .drop_duplicates()
    .loc[lambda x: x.isin(similarity_df.index)]
    .tolist()
) 

    if len(rated_books) == 0:
        return train["review/score"].mean()

   # print("rated_books:")
   # print(rated_books)

    #print("unique:")
    #print(len(rated_books) == len(set(rated_books)))
    # Similarity between user's books and candidate book
    similarities = similarity_df.loc[
        rated_books,
        book
    ]


    # Select top k similar books
    top_similar = (
        similarities
        .sort_values(ascending=False)
        .head(k)
    )


    # User ratings per book  MOVED ABOVE
    #ratings = (
     #   user_history
      #  .groupby("Book")["review/score"]
       # .mean())




    # Align similarity and ratings
    combined = pd.DataFrame({
        "similarity": top_similar,
        "rating": ratings
    }).dropna()


    if len(combined) == 0:
        return train["review/score"].mean()


    denominator = combined["similarity"].sum()


    if denominator == 0:
        return user_history["review/score"].mean()


    prediction = (
        combined["similarity"] *
        combined["rating"]
    ).sum() / denominator


    return prediction



actual = []
predicted = []


for _, row in test.iterrows():

    pred = predict_rating(
        row["User_id"],
        row["book"],
        train,
        similarity_df
    )

    actual.append(row["review/score"])
    predicted.append(pred)


mse = mean_squared_error(
    actual,
    predicted
)

rmse = np.sqrt(mse)

print("just predicting rating")
print("MSE:", mse)
print("RMSE:", rmse) #################### POOR PERFORMANCE 



############## HYBRID MF AND THIS 


############## HYBRID MF + ASPECT BASED RECOMMENDER


import pandas as pd
import numpy as np

from sklearn.model_selection import train_test_split
from sklearn.preprocessing import StandardScaler
from sklearn.metrics.pairwise import cosine_similarity
from sklearn.metrics import mean_squared_error

from surprise import Dataset, Reader, SVD



# -----------------------------
# 1. Train/Test split
# -----------------------------

train_df, test_df = train_test_split(
    df,
    test_size=0.2,
    random_state=42
)



# -----------------------------
# 2. Create SVD training data
# -----------------------------

reader = Reader(
    rating_scale=(1,5)
)


ratings_train = (
    train_df
    .groupby(["User_id", "Id"])["review/score"]
    .mean()
    .reset_index()
)


data = Dataset.load_from_df(
    ratings_train,
    reader
)


trainset = data.build_full_trainset()



# -----------------------------
# 3. Train SVD model
# -----------------------------

model = SVD(
    n_factors=50,
    n_epochs=30,
    lr_all=0.005,
    reg_all=0.02
)


model.fit(trainset)



# -----------------------------
# 4. Create book aspect profiles
# -----------------------------

book_aspects = (
    train_df
    .groupby("Id")[aspect_cols]
    .mean()
    .fillna(0)
)



# -----------------------------
# 5. Calculate book similarity
# -----------------------------

#scaler = StandardScaler()


#book_aspects_scaled = scaler.fit_transform(
 #   book_aspects) 


similarity = cosine_similarity(book_aspects) #TRY WITHOUT SCALING


similarity_df = pd.DataFrame(
    similarity,
    index=book_aspects.index,
    columns=book_aspects.index
)


#####hybrid f 

def hybrid_score(user_id, candidate_book, alpha=0.15):

    similarities = []

    user_history = train_df[
        train_df["User_id"] == user_id
    ][["Id", "review/score"]]

    for _, row in user_history.iterrows():

        rated_book = row["Id"]

        if (
            rated_book in similarity_df.index and
            candidate_book in similarity_df.columns
        ):

            sim = similarity_df.loc[rated_book, candidate_book]
            similarities.append((sim, row["review/score"]))

    # Keep only the 5 most similar books
    similarities = sorted(
        similarities,
        key=lambda x: x[0],
        reverse=True
    )[:5]

    weighted_sum = 0
    similarity_sum = 0

    for sim, rating in similarities:

        sim = max(sim, 0)

        weighted_sum += sim * rating
        similarity_sum += sim

    if similarity_sum > 0:
        content_prediction = weighted_sum / similarity_sum
    else:
        content_prediction = 3.0

    mf_prediction = model.predict(user_id, candidate_book).est

    content_score = (content_prediction - 1) / 4
    mf_score = (mf_prediction - 1) / 4

    hybrid = alpha * content_score + (1 - alpha) * mf_score

    return 1 + hybrid * 4

###########TESTING 

for alpha in [0, 0.05, 0.1, 0.15, 0.2]:
    actual = []
    predicted = []

    for _, row in test_df.iterrows():
        predicted.append(
            hybrid_score(
                row["User_id"],
                row["Id"],
                alpha=alpha
            )
        )
        actual.append(row["review/score"])

    rmse = np.sqrt(mean_squared_error(actual, predicted)) 

    print(alpha, rmse) 
    mae=mean_absolute_error(actual,predicted) 
    print(alpha,mae)
    print("##################")



######recs 

def explain_recommendation(user_id, candidate_book, top_k=3):
    """
    Returns the books and aspects that most influenced the recommendation.
    """

    if candidate_book not in book_aspects.index:
        return None

    user_history = train_df[
        train_df["User_id"] == user_id
    ][["Id", "review/score"]]

    explanations = []

    for _, row in user_history.iterrows():

        rated_book = row["Id"]

        if rated_book not in book_aspects.index:
            continue

        # similarity between the books
        sim = similarity_df.loc[rated_book, candidate_book]

        # aspect differences
        candidate_vector = book_aspects.loc[candidate_book]
        rated_vector = book_aspects.loc[rated_book]

        aspect_similarity = 1 - np.abs(candidate_vector - rated_vector)

        top_aspects = (
            aspect_similarity
            .sort_values(ascending=False)
            .head(3)
            .index
            .tolist()
        )

        explanations.append({
            "rated_book": rated_book,
            "user_rating": row["review/score"],
            "similarity": sim,
            "top_aspects": top_aspects
        })

    explanations = sorted(
        explanations,
        key=lambda x: x["similarity"],
        reverse=True
    )

    return explanations[:top_k]
# -----------------------------
# 7. Example recommendations
# -----------------------------

# -----------------------------
# 7. Generate recommendations
# -----------------------------

user_id = train_df["User_id"].iloc[0]

user_rated_books = (
    train_df[
        train_df["User_id"] == user_id
    ]["Id"]
    .unique()
    .tolist()
)

scores = {}

for book in book_aspects.index:

    if book not in user_rated_books:

        scores[book] = hybrid_score(
            user_id,
            book,
            alpha=0.2
        )

recommendations = sorted(
    scores.items(),
    key=lambda x: x[1],
    reverse=True
)

#print("\nRecommendations:\n")

#for book, score in recommendations[:10]:
#    print(f"{book}: {score:.3f}") 


print("\nTop Recommendations\n")

book = "the catcher in the rye"

for book, score in recommendations[:10]:

    print("=" * 60)
    print(f"Book: {book}")
    print(f"Predicted rating: {score:.2f}")

    explanation = explain_recommendation(user_id, book)

    if explanation:

        print("Why this book was recommended:")

        for e in explanation:

            print(
                f" • Similar to book '{e['rated_book']}' "
                f"(your rating: {e['user_rating']:.1f}, "
                f"similarity: {e['similarity']:.2f})"
            )

            print(
                f"   Matching aspects: {', '.join(e['top_aspects'])}"
            )

    print()

# -----------------------------
# 8. Evaluate Hybrid Model
# -----------------------------


actual = []
predicted = []


for _, row in test_df.iterrows():


    user_id = row["User_id"]

    book = row["Id"]

 
    prediction = hybrid_score(
        user_id,
        book,
        alpha=0.2 #######change here
    )


    actual.append(
        row["review/score"]
    )


    predicted.append(
        prediction
    )



mse = mean_squared_error(
    actual,
    predicted
)


rmse = np.sqrt(mse)

svd_actual = []
svd_predicted = []

for _, row in test_df.iterrows():

    prediction = model.predict(
        row["User_id"],
        row["Id"]
    ).est

    svd_actual.append(row["review/score"])
    svd_predicted.append(prediction)

    svd_rmse = np.sqrt( 
    mean_squared_error(
        svd_actual,
        svd_predicted
    )) 


# Calculate MAE
    svd_mae = mean_absolute_error(
    svd_actual,
    svd_predicted
)

print("SVD RMSE:", svd_rmse)
print("SVD MAE: ", svd_mae)


print("hubrid rmse", rmse) 
print("humbrid mae", mae)





#accuracy.mae(predictions)  



aspect_counts = {}

for aspect in aspect_cols:
    aspect_counts[aspect] = (df[aspect] != 0).sum()

aspect_counts = (
    pd.Series(aspect_counts)
      .sort_values(ascending=False)
)

print(aspect_counts)  


import matplotlib.pyplot as plt

aspect_counts.plot.bar(figsize=(10,5))
plt.xlabel("Aspect")
plt.ylabel("Number of mentions")
plt.title("Frequency of detected aspects")
plt.tight_layout()
plt.show()




mean_sentiment = (
    df[aspect_cols]
    .mean()
    .sort_values(ascending=False)
)

print(mean_sentiment) 


mean_sentiment.plot.bar(figsize=(10,5))
plt.xlabel("sentiemnt")
plt.ylabel("Number of aspects")
plt.title("mean of detected aspects")
plt.tight_layout()
plt.show()

importance = (
    df[aspect_cols]
    .abs()
    .mean()
    .sort_values(ascending=False)
)   



impact_scores = mean_sentiment * aspect_counts

impact_scores.sort_values(ascending=False).plot.bar(
    figsize=(10,5),
    title="Aspect Positive Impact Score"
) 
plt.show()
