# Import necessary libraries
import numpy as np
import pandas as pd
import seaborn as sns
from pylab import rcParams
import matplotlib.pyplot as plt
from matplotlib import rc
from sklearn.model_selection import train_test_split
from sklearn.metrics import confusion_matrix, classification_report
from collections import defaultdict
from textwrap import wrap

# Torch ML libraries
import transformers
from transformers import BertModel, BertTokenizer, get_linear_schedule_with_warmup
from torch.optim import AdamW
import torch
from torch import nn, optim
from torch.utils.data import Dataset, DataLoader

# Misc.
import warnings
warnings.filterwarnings('ignore') 


# Set intial variables and constants
#%config InlineBackend.figure_format='retina'

# Graph Designs
sns.set_theme(style='whitegrid', palette='muted', font_scale=1.2)
HAPPY_COLORS_PALETTE = ["#01BEFE", "#FFDD00", "#FF7D00", "#FF006D", "#ADFF02", "#8F00FF"]
sns.set_palette(sns.color_palette(HAPPY_COLORS_PALETTE))
rcParams['figure.figsize'] = 12, 8

# Random seed for reproducibilty
RANDOM_SEED = 42
np.random.seed(RANDOM_SEED)
torch.manual_seed(RANDOM_SEED)

# Set GPU
device = torch.device("cuda" if torch.cuda.is_available() else "cpu")  


# import dataset
df = pd.read_csv("../data/fiction_books_merged.csv") 
print(df.shape)
#print head 
print(df.head())  


df.isnull().sum()
#works so far 


sns.countplot(x=df['review/score'])
plt.xlabel('review/score')
plt.show()



def to_sentiment(rating):
    
    rating = int(rating)
    
    # Convert to class
    if rating <= 2:
        return 0
    elif rating == 5:
        return 2
    else:
        return 1

# Apply to the dataset 
df['sentiment'] = df['review/score'].apply(to_sentiment) 

print(df['sentiment'].value_counts()) 

# Plot the distribution
class_names = ['negative', 'neutral', 'positive']


ax = sns.countplot(data=df, x='sentiment') 
#plt.xlabel('review sentiment')
#ax.set_xticklabels(class_names)
#plt.show() 


ax.set_xlabel('review sentiment')
ax.set_xticks([0, 1, 2])
ax.set_xticklabels(class_names)

plt.show()