import pandas as pd
import numpy as np  
import os

#BASE_DIR = os.path.dirname(os.path.dirname(__file__))
#file_path = os.path.join(BASE_DIR, "data", "books_data.csv")

#df = pd.read_csv(file_path)

df = pd.read_csv("../data/books_data.csv")

#print(df.head())
#print(df.shape)
#print(df.columns)

#print(df.isnull().sum())

#print(df["categories"].unique())

all_categories = set()

for category_list in df["categories"].dropna():
    for cat in category_list.split("|"):
        all_categories.add(cat)

#print(all_categories)

with open("../data/unique_categories.txt", "w", encoding="utf-8") as f:
  for cat in sorted(all_categories):
        f.write(cat + "\n")


#df = pd.read_csv("data/books_data.csv")

fiction_df = df[df["categories"].str.contains("fiction", case=False, na=False)]

fiction_df.to_csv("../data/books_fiction_only.csv", index=False)

#print(fiction_df.shape)
#print(fiction_df.head())


dfr = pd.read_csv("../data/Books_rating.csv") 


#print(dfr.head())
#print(dfr.shape)
#print(dfr.columns)

#print(dfr.isnull().sum()) 


fiction_books = pd.read_csv("../data/books_fiction_only.csv")

fiction_books = fiction_books.copy()
fiction_books["Title"] = fiction_books["Title"].str.strip().str.lower()
dfr["Title"] = dfr["Title"].str.strip().str.lower()



merged_df = pd.merge(
dfr,
    fiction_books,
    on="Title",
    how="inner"
) 


#print("merged df head")
#print(merged_df.head()) 


#print(merged_df["Title"].count) 

#print(merged_df.shape)
#print(merged_df.columns)


important_colums = [
    "Id",
    "User_id",
    "Title",
    "categories", 
    "review/score", 
    "review/summary", 
    "review/text", 
    "description", 
    "ratingsCount", 
    "Price"
]

merged_df[important_colums].to_csv(
    "../data/fiction_books_merged.csv",
    index=False  
)  


print(merged_df[important_colums].head)  
print(merged_df[important_colums].shape)  

##after this we are bulting the model, i will probably move it in another file 
##this is fine, cleaned data, created merged dataset that i will use 

df_model = merged_df[["User_id", "Title", "review/score"]].dropna() 

df_model["review/score"] = pd.to_numeric(df_model["review/score"])

user_ids = df_model["User_id"].unique()
book_ids = df_model["Title"].unique()

user_to_index = {u: i for i, u in enumerate(user_ids)}
book_to_index = {b: i for i, b in enumerate(book_ids)}

df_model["user_idx"] = df_model["User_id"].map(user_to_index)
df_model["book_idx"] = df_model["Title"].map(book_to_index)

ratings_matrix = np.zeros((len(user_ids), len(book_ids)))

for row in df_model.itertuples(index=False):
    ratings_matrix[row.user_idx, row.book_idx] = row[2]
########################################

class PMF:
    def __init__(self, R, num_factors, learning_rate=0.01, reg_param=0.01, num_epochs=100):
        self.R = R
        self.num_users, self.num_items = R.shape
        self.num_factors = num_factors
        self.learning_rate = learning_rate
        self.reg_param = reg_param
        self.num_epochs = num_epochs  

    def train(self):
        self.U = np.random.normal(
            scale=1. / self.num_factors, size=(self.num_users, self.num_factors))
        self.V = np.random.normal(
            scale=1. / self.num_factors, size=(self.num_items, self.num_factors))

        # Only iterate over non-zero entries
        rows, cols = self.R.nonzero()

        for epoch in range(self.num_epochs):
            for i, j in zip(rows, cols):
                prediction = self.predict(i, j)
                error = self.R[i, j] - prediction

                self.U[i, :] += self.learning_rate * (
                    error * self.V[j, :] - self.reg_param * self.U[i, :])
                self.V[j, :] += self.learning_rate * (
                    error * self.U[i, :] - self.reg_param * self.V[j, :])

            mse = self.compute_mse()
            print(f'Epoch: {epoch+1}, MSE: {mse}')

    def predict(self, i, j):
        return np.dot(self.U[i, :], self.V[j, :])

    def compute_mse(self):
        rows, cols = self.R.nonzero()
        error = 0

        for i, j in zip(rows, cols):
            error += (self.R[i, j] - self.predict(i, j)) ** 2

        return np.sqrt(error / len(rows))

    def full_matrix(self):
        return np.dot(self.U, self.V.T)
    


    # AFTER creating ratings_matrix

model = PMF(
    R=ratings_matrix,
    num_factors=20,
    learning_rate=0.01,
    reg_param=0.02,
    num_epochs=10
)

model.train() 


pred_matrix = model.full_matrix()

print(pred_matrix[:5, :5]) 


import matplotlib.pyplot as plt

