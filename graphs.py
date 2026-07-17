import pandas as pd
import matplotlib.pyplot as plt 

import pandas as pd
import seaborn as sns
import matplotlib.pyplot as plt


#INFO ABOUT THE DATASET 




df = pd.read_csv("smallSample.csv", low_memory=False) 
print(df.columns)
print(df.head())

print("number of rows")
print(len(df)) 


print(df.shape) 



print("ignore")
df = pd.read_csv("../data/fiction_books_merged.csv", low_memory=False) 
print(df.columns)
print(df.head())

print("number of rows")
print(len(df)) 


print(df.shape) 

#print("how many ratings and how many reviews total")
#print(df["review/score"].value_counts()) 
#print(df["review/text"].value_counts())  




book = "0595344550"

book_df = df[df["Id"] == book]

print("Number of reviews:", len(book_df)) 



info_df = pd.DataFrame({
    "Field": df.columns,
    "Data Type": df.dtypes.astype(str),
    "Missing Values": df.isnull().sum().values
})

fig, ax = plt.subplots(figsize=(10, len(info_df) * 0.5 + 1))
ax.axis('off')

table = ax.table(
    cellText=info_df.values,
    colLabels=info_df.columns,
    loc='center'
)

table.auto_set_font_size(False)
table.set_fontsize(10)
table.scale(1.2, 1.5)




plt.savefig("dataset_schema.png", bbox_inches='tight', dpi=300)
plt.close()

print("Image saved as dataset_schema.png") 

cols = ['review/score','Price','ratingsCount']
corr = df[cols].corr()

plt.figure(figsize=(10, 8))
sns.heatmap(corr, annot=True, cmap='coolwarm')
plt.title("Correlation Matrix (Numeric Features)")
plt.savefig("correlation_matrix.png", dpi=300, bbox_inches='tight')
plt.show()



