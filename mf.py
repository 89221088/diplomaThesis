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

import numpy
print(numpy.__version__) 

# import dataset
df = pd.read_csv("../data/fiction_books_merged.csv")

#print head 
print(df.head())  


#again i will print some important values to not forget them



print(f"Dataset shape: {df.shape}")
print(f"Number of unique users: {df['User_id'].nunique()}")
print(f"Number of unique movies: {df['Id'].nunique()}")
print(f"Range of ratings: {df['review/score'].min()} to {df['review/score'].max()}") 



reader = Reader(rating_scale=(1, 5))
data = Dataset.load_from_df(df[['User_id', 'Id', 'review/score']], reader)
 
trainset, testset = train_test_split(data, test_size=0.2, random_state=42) 


model = SVD(n_factors=20, lr_all=0.01, reg_all=0.01, n_epochs=20, random_state=42)
model.fit(trainset)
 
predictions = model.test(testset)
rmse = accuracy.rmse(predictions)
mae = accuracy.mae(predictions)
 
print(f"Test RMSE: {rmse:.4f}")
print(f"Test MAE: {mae:.4f}")  



cv_results = cross_validate(model, data, measures=['RMSE', 'MAE'], cv=5, verbose=True)
 
print(f"Average RMSE: {cv_results['test_rmse'].mean():.4f}")
print(f"Average MAE: {cv_results['test_mae'].mean():.4f}")



def get_books():
    books_df = pd.read_csv('../data/fiction_books_merged.csv', sep='|', encoding='latin-1', 
                          header=None, usecols=[0, 1], 
                          names=['Id', 'Title'])
    return books_df
 

books_df = get_books()
 
def recommended_books(User_id, n=10):
    all_books = books_df['Id'].unique()
    
    rated_books = df[df['User_id'] == User_id]['Id'].values
    
    unrated_books = np.setdiff1d(all_books, rated_books)
    
    predictions = []
    for Id in unrated_books:
        predicted_rating = model.predict(User_id, Id).est
        predictions.append((Id, predicted_rating))
    
    # Rank predictions by estimated rating
    predictions.sort(key=lambda x: x[1], reverse=True)
    
    # Get top N recommendations
    top_recommendations = predictions[:n]
    
    # Fetch movie titles associated with top N recommendations
    recommendations = pd.DataFrame(top_recommendations, columns=['Id', 'predicted_rating'])
    recommendations = recommendations.merge(books_df, on='Id')
    
    return recommendations 

User_id  = "AUR0VA5H0C66C"
recommendations = recommended_books(User_id, n=10)
 
print(f"\nTop 10 recommended books for user {User_id}:")
print(recommendations[['Title', 'predicted_rating']])