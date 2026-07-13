import pandas as pd

# Load your dataframe (example)
df = pd.read_csv("../data/fiction_books_merged.csv") 

# Extract the feature/column
review_text = df[['review/text']]

# Save as a new CSV
review_text.to_csv("review_text.csv", index=False) 