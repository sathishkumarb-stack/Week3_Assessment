
import pandas as pd

data = [
    ("Payment failed during checkout", "Billing"),
    ("I was charged twice for my order", "Billing"),
    ("Need refund for cancelled order", "Billing"),
    ("Invoice amount is incorrect", "Billing"),
    ("My subscription payment failed", "Billing"),
    ("Please explain my latest bill", "Billing"),
    ("Refund not received yet", "Billing"),
    ("Unexpected extra charge on card", "Billing"),
    ("Unable to download invoice", "Billing"),
    ("Payment deducted but order failed", "Billing"),
    ("My bill shows wrong tax amount", "Billing"),
    ("Need billing history", "Billing"),
    ("Charged twice for my order", "Billing"),
    ("BILLING ISSUE WITH PAYMENT", "Billing"),
    ("payment failed during checkout", "Billing"),

    ("Application crashes when opening", "Technical"),
    ("Website is loading very slowly", "Technical"),
    ("Unable to connect to the server", "Technical"),
    ("Getting error code 500", "Technical"),
    ("App stops working after update", "Technical"),
    ("Page is not loading properly", "Technical"),
    ("Unable to upload my document", "Technical"),
    ("Internet connection error in app", "Technical"),
    ("Software installation failed", "Technical"),
    ("Screen freezes during login", "Technical"),
    ("Server connection keeps dropping", "Technical"),
    ("Technical error while saving data", "Technical"),
    ("application crashes when opening", "Technical"),
    ("TECHNICAL ERROR IN WEBSITE", "Technical"),
    ("Website is loading very slowly", "Technical"),

    ("I forgot my account password", "Account"),
    ("Please update my registered email", "Account"),
    ("My account has been locked", "Account"),
    ("Unable to reset my password", "Account"),
    ("Want to change my phone number", "Account"),
    ("Cannot access my profile", "Account"),
    ("Please delete my account", "Account"),
    ("Need help with account verification", "Account"),
    ("My username is not working", "Account"),
    ("Account login is blocked", "Account"),
    ("Forgot password for my account", "Account"),
    ("Need to update profile details", "Account"),
    ("MY ACCOUNT HAS BEEN LOCKED", "Account"),
    ("Please update my registered email", "Account"),
    ("Account verification failed", "Account"),

    (None, "Billing"),
    ("Unable to login to my account", None),
    ("", "Technical")
]

df = pd.DataFrame(data, columns=["text", "category"])


# Add 3 duplicate records
extra_duplicates = df.iloc[[0, 1, 16]].copy()

# Add 2 more records with missing values
extra_missing = pd.DataFrame([
    (None, "Technical"),
    ("Need help with payment", None)
], columns=["text", "category"])

df = pd.concat(
    [df, extra_duplicates, extra_missing],
    ignore_index=True
)

# Convert empty text into missing value
df["text"] = df["text"].replace("", pd.NA)

# Save raw dataset
df.to_csv("tickets_raw.csv", index=False)

print("tickets_raw.csv created successfully!")
print("Total rows:", len(df))
print(df.head())


# STEP 3 - DATA AUDIT

print("\n========== DATA AUDIT ==========")

# 1. Total rows and columns
print("\nDataset Shape:")
print(df.shape)

# 2. Missing values
print("\nMissing Values:")
print(df.isnull().sum())

# 3. Missing percentage
print("\nMissing Percentage:")
print((df.isnull().mean() * 100).round(2))

# 4. Duplicate rows
print("\nDuplicate Rows:")
print(df.duplicated().sum())

# 5. Category balance
print("\nCategory Balance:")
print(df["category"].value_counts(dropna=False))

# 6. Inconsistent casing
print("\nUnique Categories:")
print(df["category"].unique())

print("\n========== AUDIT COMPLETED ==========")


# STEP 4 - DATA CLEANING

print("\n========== DATA CLEANING ==========")

# Before cleaning summary
before_rows = len(df)
before_duplicates = df.duplicated().sum()
before_missing = df.isnull().sum().sum()

# Remove rows with missing text or category
df_clean = df.dropna(subset=["text", "category"]).copy()

# Remove duplicate records
df_clean = df_clean.drop_duplicates().copy()

# Fix inconsistent casing
df_clean["text"] = df_clean["text"].str.strip()
df_clean["category"] = df_clean["category"].str.strip().str.title()

# After cleaning summary
after_rows = len(df_clean)
after_duplicates = df_clean.duplicated().sum()
after_missing = df_clean.isnull().sum().sum()

# Save clean dataset
df_clean.to_csv("tickets_clean.csv", index=False)

print("\nBefore Cleaning:")
print("Rows:", before_rows)
print("Missing values:", before_missing)
print("Duplicates:", before_duplicates)

print("\nAfter Cleaning:")
print("Rows:", after_rows)
print("Missing values:", after_missing)
print("Duplicates:", after_duplicates)

print("\nCategory Balance After Cleaning:")
print(df_clean["category"].value_counts())

print("\ntickets_clean.csv created successfully!")


# STEP 5 - MODEL EVALUATION

from sklearn.model_selection import train_test_split
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.linear_model import LogisticRegression
from sklearn.dummy import DummyClassifier
from sklearn.metrics import (
    accuracy_score,
    f1_score,
    confusion_matrix,
    classification_report
)

# Input and output
X = df_clean["text"]
y = df_clean["category"]

# Split dataset (80/20)
X_train, X_test, y_train, y_test = train_test_split(
    X, y,
    test_size=0.2,
    random_state=42,
    stratify=y
)

# Convert text into TF-IDF vectors
vectorizer = TfidfVectorizer(
    ngram_range=(1, 2),
    stop_words="english"
)

X_train_tfidf = vectorizer.fit_transform(X_train)
X_test_tfidf = vectorizer.transform(X_test)

# Baseline Model
baseline = DummyClassifier(strategy="most_frequent")
baseline.fit(X_train_tfidf, y_train)

baseline_pred = baseline.predict(X_test_tfidf)

# Logistic Regression Model
model = LogisticRegression(max_iter=1000)
model.fit(X_train_tfidf, y_train)

model_pred = model.predict(X_test_tfidf)

# Evaluation
print("\n========== MODEL EVALUATION ==========")

print("\nBaseline Accuracy:",
      round(accuracy_score(y_test, baseline_pred), 2))

print("Baseline Macro F1:",
      round(f1_score(y_test, baseline_pred, average="macro"), 2))

print("\nLogistic Regression Accuracy:",
      round(accuracy_score(y_test, model_pred), 2))

print("Logistic Regression Macro F1:",
      round(f1_score(y_test, model_pred, average="macro"), 2))

# Confusion Matrix
print("\nBaseline Confusion Matrix:")
print(confusion_matrix(y_test, baseline_pred, labels=["Account", "Billing", "Technical"]))

print("\nLogistic Regression Confusion Matrix:")
print(confusion_matrix(y_test, model_pred, labels=["Account", "Billing", "Technical"]))

print("\nClassification Report:")
print(classification_report(y_test, model_pred))


# STEP 6 - MISCLASSIFIED TICKETS

print("\n========== MISCLASSIFIED TICKETS ==========")

results = pd.DataFrame({
    "Ticket": X_test.values,
    "Actual": y_test.values,
    "Predicted": model_pred
})

wrong_predictions = results[
    results["Actual"] != results["Predicted"]
]

for index, row in wrong_predictions.head(3).iterrows():
    print("\nTicket:", row["Ticket"])
    print("Actual:", row["Actual"])
    print("Predicted:", row["Predicted"])

print("\nTotal Misclassified:",
      len(wrong_predictions))


# STEP 7 - KMEANS CLUSTERING

from sklearn.cluster import KMeans

print("\n========== KMEANS CLUSTERING ==========")

# Convert all tickets using the same TF-IDF vectorizer
all_tfidf = vectorizer.transform(df_clean["text"])

# Create 3 clusters without using category labels
kmeans = KMeans(
    n_clusters=3,
    random_state=42,
    n_init=10
)

clusters = kmeans.fit_predict(all_tfidf)

# Store cluster results
cluster_results = pd.DataFrame({
    "Ticket": df_clean["text"].values,
    "Actual Category": df_clean["category"].values,
    "Cluster": clusters
})

print("\nCluster Sizes:")
print(cluster_results["Cluster"].value_counts().sort_index())

# Compare clusters with actual categories
print("\nCluster vs Actual Category:")
print(pd.crosstab(
    cluster_results["Cluster"],
    cluster_results["Actual Category"]
))

print("\nKMeans Clustering Completed!")


# STEP 8 - SAVE AUDIT SUMMARY

summary = pd.DataFrame({
    "Metric": [
        "Total Rows",
        "Missing Values",
        "Duplicate Rows"
    ],
    "Before Cleaning": [
        before_rows,
        before_missing,
        before_duplicates
    ],
    "After Cleaning": [
        after_rows,
        after_missing,
        after_duplicates
    ]
})

summary.to_csv("before_after_summary.csv", index=False)

print("\nAudit summary saved successfully!")
print(summary)
