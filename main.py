from langchain_community.document_loaders import PyPDFLoader
from sentence_transformers import SentenceTransformer
from sklearn.metrics.pairwise import cosine_similarity
import numpy as np

# Load PDF
loader = PyPDFLoader("sample.pdf")
documents = loader.load()

# Combine text
full_text = " ".join([doc.page_content for doc in documents])

# Simple manual chunking (no langchain splitter)
chunk_size = 150
texts = [full_text[i:i+chunk_size] for i in range(0, len(full_text), chunk_size)]

# Load embedding model
model = SentenceTransformer('all-MiniLM-L6-v2')

# Convert text to embeddings
doc_embeddings = model.encode(texts)

print("PDF loaded successfully! You can now ask questions.\n")

while True:
    query = input("Ask a question (or type 'exit'): ")

    if query.lower() == "exit":
        break

    query_embedding = model.encode([query])

    similarities = cosine_similarity(query_embedding, doc_embeddings)[0]

    best_match_index = np.argmax(similarities)
    best_score = similarities[best_match_index]

    print("\nSimilarity Score:", best_score)

    if best_score < 0.3:
        print("\nSorry, I could not find a good answer.\n")
    else:
        print("\nAnswer from document:\n")
        print(texts[best_match_index])
        print("\n----------------------\n")