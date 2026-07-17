import numpy as np # linear algebra
import pandas as pd # data processing, CSV file I/O (e.g. pd.read_csv)
import os
import re 
import spacy
from tqdm import tqdm
from spacy import displacy
from vaderSentiment.vaderSentiment import SentimentIntensityAnalyzer
import operator


analyzer = SentimentIntensityAnalyzer()

print(analyzer.polarity_scores("This movie is fantastic!"))



aspect = "Great book"

scores = analyzer.polarity_scores(aspect)

print('text is : Great book')
print(scores) 

# import dataset
df = pd.read_csv("smallSample.csv")  #working with 50 000 reviews. 
print(df.shape)
#print head 
print(df.head())  
 

#df = df.sample(n=300, random_state=42).reset_index(drop=True) #resets the index 

#print(df.head())

#print("taking random 5000 rows for practice")
#print(df.shape)

#nlp = spacy.load('en_core_web_lg', parse=True, tag=True, entity=True)  that == old version 
nlp = spacy.load('en_core_web_lg')


      
txt = 'Great book and good plot'
doc = nlp(txt)
#spacy.d==placy.render(doc,style='dep',jupyter=True) 

#d==placy.serve(doc, style="dep") WORKS USE ONLY ONCE OPEN IN BROWSER LOCALHOST 5000

txt =  "wonderfully written book "
doc = nlp(txt)
#spacy.d==placy.render(doc,style='dep',jupyter=True) 
#==placy.serve(doc, style="dep")


txt =  "not a  well written book ..."
doc = nlp(txt)


#spacy.d==placy.render(doc,style='dep',jupyter=True) 
#d==placy.serve(doc, style="dep")
print([token.text for token in doc])     

# Lists that will become new columns
all_aspects = []
all_sentiments = []


#df['review']=df['review/summary'] +df['review/text']


import nltk

nltk.download('punkt_tab')

# Combine summary and review text
df['review1'] = (
    df['review/summary'].fillna('') + ". " +
    df['review/text'].fillna('')
)

# Split every review into sentences
df['review'] = df['review1'].apply(
    lambda x: nltk.sent_tokenize(str(x))
)

competitors = ['other books']
aspect_terms = [] 
comp_terms = []
easpect_terms = []
ecomp_terms = []
enemy = []  #will not be using th== i think 



def clean_review(x):
    if isinstance(x, list):
        return " ".join(x)
    elif pd.isna(x):
        return ""
    else:
        return str(x)

df['review'] = df['review'].apply(clean_review)
for x in tqdm(range(len(df['review']))):
    amod_pairs = []
    advmod_pairs = []
    compound_pairs = []
    xcomp_pairs = []
    neg_pairs = []
    eamod_pairs = []
    eadvmod_pairs = []
    ecompound_pairs = []
    eneg_pairs = []
    excomp_pairs = []
    enemlist = []
    #if len(str(df['review'][x])) != 0: NaN would become nan so changing to th== bottom line
    if pd.notna(df['review'].iloc[x]) and len(str(df['review'].iloc[x])) != 0:
        lines = str(df['review'][x]).replace('*',' ').replace('-',' ').replace('so ',' ').replace('be ',' ').replace('are ',' ').replace('just ',' ').replace('get ','').replace('were ',' ').replace('When ','').replace('when ','').replace('again ',' ').replace('where ','').replace('how ',' ').replace('has ',' ').replace('Here ',' ').replace('here ',' ').replace('now ',' ').replace('see ',' ').replace('why ',' ').split('.')       
        for line in lines:
            enemiest = []
            for eny in competitors:
                enem = re.search(eny,line)
                if enem != None:
                    enemlist.append(enem.group())
            if len(enemlist)==0:
                doc = nlp(line)
                str1=''
                str2=''
                for token in doc:
                    if token.pos_ == 'NOUN':
                        for j in token.lefts:
                            if j.dep_ == 'compound':
                                compound_pairs.append((j.text+' '+token.text,token.text))
                            if j.dep_ == 'amod' and j.pos_ == 'ADJ': #primary condition
                                str1 = j.text+' '+token.text
                                amod_pairs.append(j.text+' '+token.text)
                                for k in j.lefts:
                                    if k.dep_ == 'advmod': #secondary condition to get adjective of adjectives
                                        str2 = k.text+' '+j.text+' '+token.text
                                        amod_pairs.append(k.text+' '+j.text+' '+token.text)
                                mtch = re.search(re.escape(str1),re.escape(str2))
                                if mtch != None:
                                    amod_pairs.remove(str1)
                    if token.pos_ == 'VERB':
                        for j in token.lefts:
                            if j.dep_ == 'advmod' and j.pos_ == 'ADV':
                                advmod_pairs.append(j.text+' '+token.text)
                            if j.dep_ == 'neg' and j.pos_ == 'ADV':
                                neg_pairs.append(j.text+' '+token.text)
                        for j in token.rights:
                            if j.dep_ == 'advmod'and j.pos_ == 'ADV':
                                advmod_pairs.append(token.text+' '+j.text)
                    if token.pos_ == 'ADJ':
                        for j,h in zip(token.rights,token.lefts):
                            if j.dep_ == 'xcomp' and h.dep_ != 'neg':
                                for k in j.lefts:
                                    if k.dep_ == 'aux':
                                        xcomp_pairs.append(token.text+' '+k.text+' '+j.text)
                            elif j.dep_ == 'xcomp' and h.dep_ == 'neg':
                                if k.dep_ == 'aux':
                                        neg_pairs.append(h.text +' '+token.text+' '+k.text+' '+j.text)
            
            else:
                enemlist.append(enemlist)
                doc = nlp(line)
                str1=''
                str2=''
                for token in doc:
                    if token.pos_ == 'NOUN':
                        for j in token.lefts:
                            if j.dep_ == 'compound':
                                ecompound_pairs.append((j.text+' '+token.text,token.text))
                            if j.dep_ == 'amod' and j.pos_ == 'ADJ': #primary condition
                                str1 = j.text+' '+token.text
                                eamod_pairs.append(j.text+' '+token.text)
                                for k in j.lefts:
                                    if k.dep_ == 'advmod': #secondary condition to get adjective of adjectives
                                        str2 = k.text+' '+j.text+' '+token.text
                                        eamod_pairs.append(k.text+' '+j.text+' '+token.text)
                                mtch = re.search(re.escape(str1),re.escape(str2))
                                if mtch != None:
                                    eamod_pairs.remove(str1)
                    if token.pos_ == 'VERB':
                        for j in token.lefts:
                            if j.dep_ == 'advmod' and j.pos_ == 'ADV':
                                eadvmod_pairs.append(j.text+' '+token.text)
                            if j.dep_ == 'neg' and j.pos_ == 'ADV':
                                eneg_pairs.append(j.text+' '+token.text)
                        for j in token.rights:
                            if j.dep_ == 'advmod'and j.pos_ == 'ADV':
                                eadvmod_pairs.append(token.text+' '+j.text)
                    if token.pos_ == 'ADJ':
                        for j in token.rights:
                            if j.dep_ == 'xcomp':
                                for k in j.lefts:
                                    if k.dep_ == 'aux':
                                        excomp_pairs.append(token.text+' '+k.text+' '+j.text)
     
        pairs = list(set(amod_pairs+advmod_pairs+neg_pairs+xcomp_pairs))
        epairs = list(set(eamod_pairs+eadvmod_pairs+eneg_pairs+excomp_pairs))
        for i in range(len(pairs)):
            if len(compound_pairs)!=0:
                for comp in compound_pairs:
                    mtch = re.search(re.escape(comp[1]),re.escape(pairs[i]))
                    if mtch != None:
                        pairs[i] = pairs[i].replace(mtch.group(),comp[0])
        for i in range(len(epairs)):
            if len(ecompound_pairs)!=0:
                for comp in ecompound_pairs:
                    mtch = re.search(re.escape(comp[1]),re.escape(epairs[i]))
                    if mtch != None:
                        epairs[i] = epairs[i].replace(mtch.group(),comp[0])
            
    aspect_terms.append(pairs)
    comp_terms.append(compound_pairs)
    easpect_terms.append(epairs)
    ecomp_terms.append(ecompound_pairs)
    enemy.append(enemlist)
df['compound_nouns'] = comp_terms
df['aspect_keywords'] = aspect_terms
#df['competition'] = enemy
#df['competition_comp_nouns'] = ecomp_terms
#df['competition_aspects'] = easpect_terms
df.head()   



analyser = SentimentIntensityAnalyzer() 

sentiment = []
for i in range(len(df)):
    score_dict={'pos':0,'neg':0,'neu':0}
    if len(df['aspect_keywords'][i])!=0: 
        for aspects in df['aspect_keywords'][i]:
            sent = analyser.polarity_scores(aspects)
            score_dict['neg'] += sent['neg']
            score_dict['pos'] += sent['pos']
        #score_dict['neu'] += sent['neu']
        sentiment.append(max(score_dict.items(), key=operator.itemgetter(1))[0])
    else:
        sentiment.append('NaN')
df['sentiment'] = sentiment
df.head() 



int_sent = []
for sent in df['sentiment']:
    if sent == 'NaN':
        int_sent.append('NaN')
    elif sent == 'pos':
        int_sent.append('1')
    else:
        int_sent.append('0')
df['int_sent'] = int_sent
df.head() 


###### OVO CU MORATI DA POPRAVIM    
import math
pos = []
for i in range(len(df)):
    if not math.isnan(df['review/score'][i]):
        if int(df['review/score'][i])==5:
            pos.append('1')
        else:
            pos.append('0')
    else:
        pos.append('0')
df['Positive Review'] = pos
df.head()

d = {'sent':df['Positive Review'],'sent_pred':df['int_sent']}
metric_df = pd.DataFrame(data=d)
metric_df.head() 



len(metric_df.sent)


metric_df = metric_df[metric_df.sent_pred != 'NaN']
len(metric_df.sent) 


from sklearn.metrics import accuracy_score,auc,f1_score,recall_score,precision_score
print('accuracy')
print(accuracy_score(metric_df.sent, metric_df.sent_pred))
print('f1 score')
print(f1_score(metric_df.sent, metric_df.sent_pred,pos_label='1'))
print('recall')
print(recall_score(metric_df.sent, metric_df.sent_pred,pos_label='1'))
print('precision')
print(precision_score(metric_df.sent, metric_df.sent_pred,pos_label='1')) 



#############TEST  



analyzer = SentimentIntensityAnalyzer()

# Take one review from your dataframe
review_example= df['review'].iloc[4]


# Analyze sentiment
score = analyzer.polarity_scores(review_example)

print("Review:")
print(review_example)

print("\nVADER scores:")
print(score) 


score = analyzer.polarity_scores(review_example)

compound = score['compound']

if compound >= 0.05:
    sentiment = "positive"
elif compound <= -0.05:
    sentiment = "negative"
else:
    sentiment = "neutral"

print("Review:")
print(review_example)

print("\nScores:")
print(score)

print("\nPredicted sentiment:")
print(sentiment) 



print("\nExtracted aspects:")
print(df['aspect_keywords'].iloc[4])   



print(len(df)) 
print(len(aspect_terms))
print(len(all_aspects))
print(len(all_sentiments))

# Add new columns
df['aspect_keywords'] = aspect_terms 
#df["sentiment"] =sentiment 

print(df.head()) 









df.to_csv("reviews_with_aspects.csv", index=False) 

df["aspect_keywords"] = df["aspect_keywords"].apply(
    lambda x: ", ".join(x) if isinstance(x, list) else ""
) 




print(df.shape) 
print(df.columns.tolist())  