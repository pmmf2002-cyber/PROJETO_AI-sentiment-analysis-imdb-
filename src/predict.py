import joblib

# carregar
vectorizer = joblib.load("models/tfidf_vectorizer.joblib")
model = joblib.load("models/logistic_regression.joblib")

# exemplo de previsão
text = "This movie was absolutely amazing!"
X = vectorizer.transform([text])
pred = model.predict(X)[0]
proba = model.predict_proba(X)[0,1]

print("Review:", text)
print("Classe prevista:", "Positivo" if pred == 1 else "Negativo")
print("Probabilidade de positivo:", proba)
