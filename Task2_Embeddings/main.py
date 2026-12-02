from sentence_transformers import SentenceTransformer
import numpy as np

# 12 FAQ questions from HR, IT, and Payroll
faqs = [
    "How can I apply for leave?",
    "What are the work from home rules?",
    "How many casual leaves are allowed?",
    "How do I contact the HR department?",
    "How can I reset my company login password?",
    "What should I do if I cannot log in?",
    "How do I connect to the company VPN?",
    "Who should I contact for laptop issues?",
    "When is the monthly salary credited?",
    "How can I download my payslip?",
    "How is overtime payment calculated?",
    "What should I do if my salary is incorrect?"
]

# Load embedding model
model = SentenceTransformer("all-MiniLM-L6-v2")

# Convert FAQ questions into embeddings
faq_embeddings = model.encode(faqs)

print("12 FAQ questions created successfully!")
print("Embedding shape:", faq_embeddings.shape)

# Calculate cosine similarity using NumPy
def cosine_similarity(a, b):
    dot_product = np.dot(a, b)

    norm_a = np.linalg.norm(a)
    norm_b = np.linalg.norm(b)

    if norm_a == 0 or norm_b == 0:
        return 0.0

    return dot_product / (norm_a * norm_b)

# Semantic search function
def semantic_search(query, top_k=3):
    query_embedding = model.encode([query])[0]

    scores = []

    for i, faq_embedding in enumerate(faq_embeddings):
        score = cosine_similarity(query_embedding, faq_embedding)
        scores.append((i, score))

    # Sort by similarity score (highest first)
    scores.sort(key=lambda x: x[1], reverse=True)

    results = []

    for index, score in scores[:top_k]:
        results.append((faqs[index], round(float(score), 3)))

    return results

# Keyword search function
def keyword_search(query):
    query_words = set(query.lower().split())

    results = []

    for faq in faqs:
        faq_words = set(faq.lower().split())

        # Find common words
        match_count = len(query_words.intersection(faq_words))

        if match_count > 0:
            results.append((faq, match_count))

    # Sort by matching word count
    results.sort(key=lambda x: x[1], reverse=True)

    return results[:3]

# Test queries
test_queries = [
    "I cannot log in",
    "when is salary credited",
    "work from home rules",
    "I am unable to access the company portal",
    "What date do employees receive their pay?"
]

for query in test_queries:
    print("\n" + "=" * 60)
    print("QUERY:", query)

    print("\nKeyword Search Results:")
    for faq, score in keyword_search(query):
        print("-", faq, "| Matches:", score)

    print("\nSemantic Search Results:")
    for faq, score in semantic_search(query):
        print("-", faq, "| Similarity:", score)