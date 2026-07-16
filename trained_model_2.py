import pandas as pd
df = pd.read_csv(r"C:\Users\dell\Downloads\email_classification_dataset.csv")

# %%
df['text'][0]

# %%
df.head()

# %%
from sklearn.preprocessing import LabelEncoder
label_encoder = LabelEncoder()
df['target'] = label_encoder.fit_transform(df['target'])

import pickle
with open("label_encoder.pkl", "wb") as f:
    pickle.dump(label_encoder, f)

# %%
df.head()

# %%
df = df.drop_duplicates(keep='first')

# %%
df['text'].isnull().sum()

# %%
import nltk
nltk.download('punkt')
nltk.download('stopwords')

from nltk.corpus import stopwords
from nltk.stem.porter import PorterStemmer
import string

ps = PorterStemmer()
stop_words = set(stopwords.words('english'))

def transform_text(text):
    text = text.lower()
    text = nltk.word_tokenize(text)

    y = []
    for i in text:
        if i.isalnum():
            y.append(i)

    text = y[:]
    y.clear()

    for i in text:
        if i not in stop_words and i not in string.punctuation:
            y.append(i)

    text = y[:]
    y.clear()

    for i in text:
        y.append(ps.stem(i))

    return " ".join(y)

# %%
transform_text("i am a 19 year old boy #7645 898 for you")

# %%
df['text'] = df['text'].apply(transform_text)

# %%
df.head()

# %%
from wordcloud import WordCloud
import matplotlib.pyplot as plt

wc = WordCloud(width=500, height=500, min_font_size=10, background_color='black')
spam_wc = wc.generate(df[df['target']==1]['text'].str.cat(sep=" "))

plt.figure(figsize=(10,10))
plt.imshow(spam_wc)
plt.axis("off")
plt.show()

# %%
from sklearn.feature_extraction.text import TfidfVectorizer

vectorizer = TfidfVectorizer(
    ngram_range=(1,2),
    min_df=2,
    max_df=0.95,
    max_features=5000
)

x = vectorizer.fit_transform(df['text'])
y = df['target']

with open("vectorizer.pkl", "wb") as f:
    pickle.dump(vectorizer, f)

# %%
from sklearn.model_selection import train_test_split

x_train, x_test, y_train, y_test = train_test_split(
    x,
    y,
    test_size=0.25,
    random_state=42,
    stratify=y
)

# %%
from sklearn.ensemble import ExtraTreesClassifier

model = ExtraTreesClassifier(random_state=42)
model.fit(x_train, y_train)

y_pred = model.predict(x_test)

from sklearn.metrics import accuracy_score, precision_score, recall_score, f1_score, classification_report, confusion_matrix

print("Accuracy :", accuracy_score(y_test, y_pred))
print("Precision :", precision_score(y_test, y_pred))
print("Recall :", recall_score(y_test, y_pred))
print("F1 Score :", f1_score(y_test, y_pred))
print(confusion_matrix(y_test, y_pred))
print(classification_report(y_test, y_pred))

# %%
with open("model.pkl", "wb") as file:
    pickle.dump(model, file)

# %%
spam = df[df['target']==1].iloc[8]['text']

email_vector = vectorizer.transform([spam])

print("transformed", spam)

prediction = model.predict(email_vector)[0]
predicted_label = label_encoder.inverse_transform([prediction])[0]

print(prediction)
print("Predicted label:", predicted_label)
print(model.predict_proba(email_vector))

# %%
print(label_encoder.classes_)