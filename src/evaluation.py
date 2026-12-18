import sys
import os
sys.path.append(os.path.abspath(os.path.join(os.path.dirname(__file__), "..")))

from src.retriever import retrieve_documents

def evaluate(question, filter_dict=None):
    docs = retrieve_documents(question, filter_dict=filter_dict)

    print("=" * 60)
    print("QUESTION:", question)
    print("FILTERS:", filter_dict)
    print("Retrieved Documents:", len(docs))
    print("=" * 60)

    for i, doc in enumerate(docs):
        print(f"\nDocument {i+1}")
        print(doc.page_content[:300])
        print("\nMetadata:", doc.metadata)
        print("-" * 60)

if __name__ == "__main__":
    print("\n--- Standard Retrieval Test ---")
    evaluate("What is a cavity?")
    evaluate("How do braces work?")

    print("\n--- Filtered Retrieval Test (Exact Metadata Match) ---")
    evaluate("What causes bleeding gums?", filter_dict={"category": "Gum Disease", "age": "Adult (18–59 years)"})
    evaluate("How to clean baby teeth?", filter_dict={"category": "Dental Checkups", "age": "Child (0–12 years)"})
