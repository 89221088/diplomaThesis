# Imported libraries
import pandas as pd
import numpy as np
from sklearn.model_selection import train_test_split
from sklearn.dummy import DummyRegressor 
import matplotlib.pyplot as plt
from sklearn import datasets
from sklearn.linear_model import LinearRegression
from sklearn.metrics import root_mean_squared_error, mean_squared_error, r2_score, median_absolute_error


# import dataset
df = pd.read_csv("../data/fiction_books_merged.csv")

#print head 
print(df.head()) 
#save head as csv
df.head().to_csv("df_head.csv", index=False) 

# Split data into features and target, then into training and test sets
#X, y = df.drop(columns='review/score'), df['review/score'] 

X = np.zeros((len(df), 1))
y = df['review/score'] 

#X_train, X_test, y_train, y_test = train_test_split(X, y, train_size=0.5, shuffle=False) 
X_train, X_test, y_train, y_test = train_test_split(X, y, test_size=0.5, random_state=42)

# Choose a strategy for your DummyRegressor ('mean', 'median', 'constant')
# strategy = 'mean' 

for strategy in ["mean", "median"]:
    dummy = DummyRegressor(strategy=strategy)
    dummy.fit(X_train, y_train)
    y_pred = dummy.predict(X_test)

    rmse = root_mean_squared_error(y_test, y_pred)
    print(f"{strategy} RMSE: {rmse:.2f}")

# Initialize the DummyRegressor

#dummy_reg = DummyRegressor(strategy=strategy)

# "Train" the DummyRegressor (although no real training happens)
#dummy_reg.fit(X_train, y_train)


# Use the DummyRegressor to make predictions
#y_pred = dummy_reg.predict(X_test)
#print("Label     :",list(y_test))
#print("Prediction:",list(y_pred))

print(y_test.head(10).values)
print(y_pred[:10])

#rmse = root_mean_squared_error(y_test, y_pred)
#print(f"RMSE: {rmse:.2f}")


print("RMSE:", root_mean_squared_error(y_test, y_pred))
print("MSE:", mean_squared_error(y_test, y_pred))
print("R2:", r2_score(y_test, y_pred))
print("MedAE:", median_absolute_error(y_test, y_pred)) 


print(df.columns)  
print("number of book ids")  
print(df['Id'].nunique()) 
print("number of reviews") 

print(df["review/score"].count() ) 

print("different rating values") 
print(df["review/score"].value_counts()) 


print("len df ") 
print(len(df))
# i think data is filled with 5s  
import matplotlib.pyplot as plt


#df['review/score'].hist()
#plt.title("Rating Distribution")
#plt.show()  



