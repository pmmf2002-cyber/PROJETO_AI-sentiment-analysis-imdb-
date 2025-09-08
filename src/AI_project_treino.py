import os, re, pathlib
import pandas as pd

DATA_DIR = r"C:\Users\pmmf2\OneDrive\Coursea\Datasets_treino\aclImdb"

"""def load_split(split_dir):
    rows = []
    for label in ["pos","neg"]:
        folder = pathlib.Path(split_dir) / label
        for fp in folder.glob("*.txt"):
            text = fp.read_text(encoding="utf-8",errors="ignore")
            m = re.match(r"(\d+)_(\d+)\.txt",fp.name)
            _id = int(m.group(1)) if m else None
            rating = int(m.group(2)) if m else None
            rows.append({
                "id": _id,
                "rating": rating,
                "review": text,
                "label": 1 if label == "pos" else 0
            })
    return pd.DataFrame(rows)

df_train = load_split(os.path.join(DATA_DIR,"train"))
df_test = load_split(os.path.join(DATA_DIR,"test"))

df_train = df_train.sample(frac=1, random_state=42).reset_index(drop=True)
df_test  = df_test.sample(frac=1, random_state=42).reset_index(drop=True)

print(df_train.shape, df_test.shape)
df_train.head(2)

df_train.to_csv("imdb_train.csv", index=False)
df_test.to_csv("imdb_test.csv", index=False) """

df_train = pd.read_csv("imdb_train.csv")
df_test = pd.read_csv("imdb_test.csv")

print(df_train.shape, df_test.shape)
df_train.head(3)

df_train = df_train[["review","label"]]
df_test = df_test[["review","label"]]

from sklearn.model_selection import train_test_split

train_texts, val_texts, train_labels, val_labels = train_test_split(
    df_train["review"],df_train["label"], test_size=0.2, random_state=42, stratify=df_train["label"]) 

import re
from bs4 import BeautifulSoup


def clean_text(s):
    s = BeautifulSoup(s, "html.parser").get_text(" ")
    s = s.lower()
    s = re.sub(r"[^a-z0-9\s]"," ",s)
    s = re.sub(r"\s+"," ",s).strip()
    return s

train_clean = train_texts.apply(clean_text)
val_clean = val_texts.apply(clean_text)
test_clean = df_test["review"].apply(clean_text)

from sklearn.feature_extraction.text import TfidfVectorizer

tfidf = TfidfVectorizer(max_features=50000,ngram_range=(1,2),min_df=2)

X_train = tfidf.fit_transform(train_clean)
X_val = tfidf.transform(val_clean)
X_test = tfidf.transform(test_clean)

y_train = train_labels.values
y_val = val_labels.values
y_test = df_test["label"].values

from sklearn.naive_bayes import MultinomialNB
from sklearn.metrics import classification_report

nb = MultinomialNB()
nb.fit(X_train, y_train)

pred_val = nb.predict(X_val)
print("Naive Bayes Validation")
print(classification_report(y_val, pred_val))

from sklearn.linear_model import LogisticRegression

lr = LogisticRegression(max_iter=200, n_jobs=-1)
lr.fit(X_train, y_train)

pred_val = lr.predict(X_val)
print("Logistic Regression Validation")
print(classification_report(y_val, pred_val))

from sklearn.metrics import accuracy_score, f1_score

pred_test = lr.predict(X_test)
print("Test Accuracy:", accuracy_score(y_test, pred_test))
print("Test F1:", f1_score(y_test, pred_test))


import matplotlib.pyplot as plt
import seaborn as sns
from sklearn.metrics import confusion_matrix

def plot_confusion(y_true, y_pred, title="Matriz de Confusão"):
    cm = confusion_matrix(y_true, y_pred)
    labels = ["Negativo", "Positivo"]

    plt.figure(figsize=(5,4))
    sns.heatmap(cm, annot=True, fmt="d", cmap="Blues",
                xticklabels=labels, yticklabels=labels)
    plt.xlabel("Predito")
    plt.ylabel("Real")
    plt.title(title)
    plt.show()

# Exemplo com test set
plot_confusion(y_test, pred_test, "Confusão - Logistic Regression")


from sklearn.metrics import precision_recall_curve, average_precision_score

y_probs = lr.predict_proba(X_test)[:,1]  # probabilidade de classe positiva
precision, recall, thresholds = precision_recall_curve(y_test, y_probs)
avg_prec = average_precision_score(y_test, y_probs)

plt.figure(figsize=(6,4))
plt.plot(recall, precision, marker=".")
plt.xlabel("Recall")
plt.ylabel("Precisão")
plt.title(f"Curva Precisão-Recall (AP = {avg_prec:.2f})")
plt.show()


plt.figure(figsize=(6,4))
plt.hist(y_probs[y_test==1], bins=30, alpha=0.6, label="Positivos")
plt.hist(y_probs[y_test==0], bins=30, alpha=0.6, label="Negativos")
plt.xlabel("Probabilidade prevista")
plt.ylabel("Nº de reviews")
plt.title("Distribuição das probabilidades - Logistic Regression")
plt.legend()
plt.show()


import joblib
import os

# cria pasta "models" 
os.makedirs("models", exist_ok=True)

# guarda o vetorizer e o modelo de regressão logística
joblib.dump(tfidf, "models/tfidf_vectorizer.joblib")
joblib.dump(lr, "models/logistic_regression.joblib")

print("✅ Modelo e vetorizer guardados em 'models/'")
