import os
import re
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.metrics.pairwise import cosine_similarity

BASE_PATH = "../knowledge_base"

sentences = []
sources = []

# Load and split documents into sentences
for file in os.listdir(BASE_PATH):
    if file.endswith(".txt"):
        with open(os.path.join(BASE_PATH, file), "r", encoding="utf-8") as f:
            text = f.read()
            for line in re.split(r'\.\s+|\n', text):
                if line.strip():
                    sentences.append(line.strip())
                    sources.append(file)

if len(sentences) == 0:
    print("❌ No documents found")
    exit()

print(f"✅ Knowledge units loaded: {len(sentences)}")

vectorizer = TfidfVectorizer(stop_words="english")
sentence_vectors = vectorizer.fit_transform(sentences)

while True:
    query = input("\nAsk a question (type 'exit' to quit): ")
    if query.lower() == "exit":
        break

    query_vector = vectorizer.transform([query])
    similarity = cosine_similarity(query_vector, sentence_vectors)[0]

    top_indices = similarity.argsort()[-2:][::-1]

    print("\n🧠 Answer:")
    for idx in top_indices:
        print(f"- {sentences[idx]}.")

    print("\n📄 Source Document(s):")
    for idx in set(top_indices):
        print(f"- {sources[idx]}")
