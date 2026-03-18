import pandas as pd
import re
import string
from sklearn.model_selection import train_test_split
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.linear_model import LogisticRegression
from sklearn.pipeline import Pipeline
import joblib

# -------- TEXT CLEANING FUNCTION --------
def clean_text(text):
    text = str(text).lower()
    text = re.sub(r'\d+', '', text)  # remove numbers
    text = text.translate(str.maketrans('', '', string.punctuation))  # remove punctuation
    return text

# -------- LOAD DATA --------
df = pd.read_csv("../data/customer_support_tickets.csv")

# Combine text columns
df["text"] = df["Ticket Subject"] + " " + df["Ticket Description"] + " " + df["Product Purchased"]

# Clean text
df["text"] = df["text"].apply(clean_text)

# Drop missing values
df = df.dropna(subset=["text", "Ticket Type", "Ticket Priority"])

# -------- MODEL 1: Ticket Type --------
X = df["text"]
y_type = df["Ticket Type"]

X_train, X_test, y_train, y_test = train_test_split(X, y_type, test_size=0.2, random_state=42)

model_type = Pipeline([
    ("tfidf", TfidfVectorizer(stop_words="english", max_features=5000)),
    ("clf", LogisticRegression(max_iter=500))
])

model_type.fit(X_train, y_train)

print("Improved Ticket Type accuracy:", model_type.score(X_test, y_test))

joblib.dump(model_type, "ticket_type_model.pkl")


# -------- MODEL 2: Ticket Priority --------
y_priority = df["Ticket Priority"]

X_train, X_test, y_train, y_test = train_test_split(X, y_priority, test_size=0.2, random_state=42)

model_priority = Pipeline([
    ("tfidf", TfidfVectorizer(stop_words="english", max_features=5000)),
    ("clf", LogisticRegression(max_iter=500))
])

model_priority.fit(X_train, y_train)

print("Improved Ticket Priority accuracy:", model_priority.score(X_test, y_test))

joblib.dump(model_priority, "ticket_priority_model.pkl")