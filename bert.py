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
import seaborn as sns
import matplotlib.pyplot as plt
import transformers
from transformers import BertModel, BertTokenizer, get_linear_schedule_with_warmup
from torch.optim import AdamW
import torch
from torch import nn, optim 
from torch.utils.data import Dataset, DataLoader 
from tqdm import tqdm
import time  

from transformers import AutoModel, AutoTokenizer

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
print("setting device, gru or cuda")
device = torch.device("cuda" if torch.cuda.is_available() else "cpu")  
print(device) 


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

 
print("review text data info")
print(df['review/text'].dtype)
print(df['review/text'].head())

text_column = 'review/text'

df = df.dropna(subset=[text_column])
df[text_column] = df[text_column].astype(str) 
#DROP MISSING VALUES

# Set the model name
#MODEL_NAME = 'bert-base-uncased' #no capitalization 


MODEL_NAME = 'distilbert-base-uncased'
# Build a BERT based tokenizer
tokenizer = BertTokenizer.from_pretrained(MODEL_NAME) 

# Some of the common BERT tokens
print(tokenizer.sep_token, tokenizer.sep_token_id) # marker for ending of a sentence
print(tokenizer.cls_token, tokenizer.cls_token_id) # start of each sentence, so BERT knows we’re doing classification
print(tokenizer.pad_token, tokenizer.pad_token_id) # special token for padding
print(tokenizer.unk_token, tokenizer.unk_token_id) # tokens not found in training set  



#token_lens = []

#for txt in df[text_column]:
   # tokens = tokenizer.encode(
   #     txt,
   #     max_length=512,
    #    truncation=True
    #) 

#    tokens = tokenizer(
 #   df['review/text'].tolist(),
 #   max_length=512,
  #  truncation=True,
   # padding=True)
    #token_lens.append(len(tokens))



token_lens = []

#for txt in tqdm(
 #   df['review/text'],
 #   desc="Calculating token lengths"):
   # tokens = tokenizer.encode(
    #    txt,
    #    max_length=512,
     #   truncation=True
   # )
   # token_lens.append(len(tokens))





#sns.histplot(token_lens, bins=50, kde=True)

#plt.xlim([0, 512])
#plt.xlabel('Token count')
#plt.show()   


max_len = 128
MAX_LEN = 128 


class GPReviewDataset(Dataset):

    def __init__(self, reviews, targets, tokenizer, max_len):
        self.reviews = reviews
        self.targets = targets
        self.tokenizer = tokenizer
        self.max_len = max_len

    def __len__(self):
        return len(self.reviews)

    def __getitem__(self, item):

        review = str(self.reviews[item])
        target = self.targets[item]

        encoding = self.tokenizer(
            review,
            add_special_tokens=True,
            max_length=self.max_len,
            padding='max_length',
            truncation=True,
            return_token_type_ids=False,
            return_attention_mask=True,
            return_tensors='pt'
        )

        return {
            'review_text': review,
            'input_ids': encoding['input_ids'].flatten(),
            'attention_mask': encoding['attention_mask'].flatten(),
            'targets': torch.tensor(target, dtype=torch.long)
        }



df_train, df_test = train_test_split(df, test_size=0.2, random_state=RANDOM_SEED)
df_val, df_test = train_test_split(df_test, test_size=0.5, random_state=RANDOM_SEED)

print(df_train.shape, df_val.shape, df_test.shape)




def create_data_loader(df, tokenizer, max_len, batch_size):
    ds = GPReviewDataset(
        reviews=df['review/text'].to_numpy(),
        targets=df['sentiment'].to_numpy(),
        tokenizer=tokenizer,
        max_len=max_len
    )

    return DataLoader(
        ds,
        batch_size=batch_size,
        num_workers=0
    )


# Create train, test and val data loaders
BATCH_SIZE = 16
train_data_loader = create_data_loader(df_train, tokenizer, MAX_LEN, BATCH_SIZE)
val_data_loader = create_data_loader(df_val, tokenizer, MAX_LEN, BATCH_SIZE)
test_data_loader = create_data_loader(df_test, tokenizer, MAX_LEN, BATCH_SIZE) 


# Examples 
data = next(iter(train_data_loader))
print(data.keys())

print(data['input_ids'].shape)
print(data['attention_mask'].shape)
print(data['targets'].shape)  


# Load the basic BERT model 
#bert_model = BertModel.from_pretrained(MODEL_NAME) 

#MODEL FOR PRACTICE
self.bert = AutoModel.from_pretrained(MODEL_NAME)

# Build the Sentiment Classifier class 
 
class SentimentClassifier(nn.Module):

    def __init__(self, n_classes):
        super(SentimentClassifier, self).__init__()

        self.bert = BertModel.from_pretrained(MODEL_NAME)
        self.drop = nn.Dropout(p=0.3)
        self.out = nn.Linear(
            self.bert.config.hidden_size,
            n_classes
        )

    def forward(self, input_ids, attention_mask):

        output = self.bert(
            input_ids=input_ids,
            attention_mask=attention_mask
        )

        pooled_output = output.pooler_output

        output = self.drop(pooled_output)

        return self.out(output)




    # Instantiate the model and move to classifier
model = SentimentClassifier(len(class_names))
model = model.to(device) 


# Number of hidden units
print(bert_model.config.hidden_size) 


# Number of iterations 
EPOCHS = 1  

# Optimizer Adam 
#optimizer = AdamW(model.parameters(), lr=2e-5, correct_bias=False) that is the old version 

optimizer = AdamW(
    model.parameters(),
    lr=2e-5
)

total_steps = len(train_data_loader) * EPOCHS

scheduler = get_linear_schedule_with_warmup(
    optimizer,
    num_warmup_steps=0,
    num_training_steps=total_steps
)

# Set the loss function 
loss_fn = nn.CrossEntropyLoss().to(device)  
# Function for a single training iteration


def train_epoch(model, data_loader, loss_fn, optimizer, device, scheduler, n_examples):

    model = model.train()

    losses = []
    correct_predictions = 0

   # for d in data_loader: 

    for d in tqdm(data_loader, desc="Training"):

        input_ids = d["input_ids"].to(device)
        attention_mask = d["attention_mask"].to(device)
        targets = d["targets"].to(device)

        outputs = model(
            input_ids=input_ids,
            attention_mask=attention_mask
        )

        _, preds = torch.max(outputs, dim=1)

        loss = loss_fn(outputs, targets)

        correct_predictions += torch.sum(preds == targets)

        losses.append(loss.item())

        # Backward propagation
        loss.backward()

        # Prevent exploding gradients
        nn.utils.clip_grad_norm_(
            model.parameters(),
            max_norm=1.0
        )

        # Update weights
        optimizer.step()
        scheduler.step()

        # Reset gradients
        optimizer.zero_grad()

    return (
        correct_predictions.double() / n_examples,
        np.mean(losses)
    )

def eval_model(model, data_loader, loss_fn, device, n_examples):
    model = model.eval()
    
    losses = []
    correct_predictions = 0
    
    with torch.no_grad():
        for d in data_loader:
            input_ids = d["input_ids"].to(device)
            attention_mask = d["attention_mask"].to(device)
            targets = d["targets"].to(device)
            
            # Get model ouptuts
            outputs = model(
                input_ids=input_ids,
                attention_mask=attention_mask
            )
            
            _, preds = torch.max(outputs, dim=1)
            loss = loss_fn(outputs, targets)
            
            correct_predictions += torch.sum(preds == targets)
            losses.append(loss.item())
            
    return correct_predictions.double() / n_examples, np.mean(losses) 



history = defaultdict(list)
best_accuracy = 0

for epoch in range(EPOCHS):
    
    # Show details 
    print(f"Epoch {epoch + 1}/{EPOCHS}")
    print("-" * 10)
    
    train_acc, train_loss = train_epoch(
        model,
        train_data_loader,
        loss_fn,
        optimizer,
        device,
        scheduler,
        len(df_train)
    )
    
    print(f"Train loss {train_loss} accuracy {train_acc}")
    
    # Get model performance (accuracy and loss)
    val_acc, val_loss = eval_model(
        model,
        val_data_loader,
        loss_fn,
        device,
        len(df_val)
    )
    
    print(f"Val   loss {val_loss} accuracy {val_acc}")
    print()
    
    history['train_acc'].append(train_acc)
    history['train_loss'].append(train_loss)
    history['val_acc'].append(val_acc)
    history['val_loss'].append(val_loss)
    
    # If we beat prev performance
    if val_acc > best_accuracy:
        torch.save(model.state_dict(), 'best_model_state.bin')
        best_accuracy = val_acc 

        # Plot training and validation accuracy
plt.plot(history['train_acc'], label='train accuracy')
plt.plot(history['val_acc'], label='validation accuracy')

# Graph chars
plt.title('Training history')
plt.ylabel('Accuracy')
plt.xlabel('Epoch')
plt.legend()
plt.ylim([0, 1]); 


test_acc, _ = eval_model(
  model,
  test_data_loader,
  loss_fn,
  device,
  len(df_test)
)

test_acc.item() 


def get_predictions(model, data_loader):
    model = model.eval()

    review_texts = []
    predictions = []
    prediction_probs = []
    real_values = []

    with torch.no_grad():
        for d in data_loader:
            texts = d["review_text"]
            input_ids = d["input_ids"].to(device)
            attention_mask = d["attention_mask"].to(device)
            targets = d["targets"].to(device)

            # Get outouts
            outputs = model(
                input_ids=input_ids,
                attention_mask=attention_mask
            )
            _, preds = torch.max(outputs, dim=1)

            review_texts.extend(texts)
            predictions.extend(preds)
            prediction_probs.extend(outputs)
            real_values.extend(targets)

    predictions = torch.stack(predictions).cpu()
    prediction_probs = torch.stack(prediction_probs).cpu()
    real_values = torch.stack(real_values).cpu()

    return review_texts, predictions, prediction_probs, real_values 


y_review_texts, y_pred, y_pred_probs, y_test = get_predictions(
    model,
    test_data_loader
) 


print(classification_report(y_test, y_pred, target_names=class_names))
 



def show_confusion_matrix(confusion_matrix):
    hmap = sns.heatmap(confusion_matrix, annot=True, fmt="d", cmap="Blues")
    hmap.yaxis.set_ticklabels(hmap.yaxis.get_ticklabels(), rotation=0, ha='right')
    hmap.xaxis.set_ticklabels(hmap.xaxis.get_ticklabels(), rotation=30, ha='right')
    plt.ylabel('True sentiment')
    plt.xlabel('Predicted sentiment')

cm = confusion_matrix(y_test, y_pred)
df_cm = pd.DataFrame(cm, index=class_names, columns=class_names)
show_confusion_matrix(df_cm)   