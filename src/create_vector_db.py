import pandas as pd
from langchain_core.documents import Document
from langchain_community.vectorstores import FAISS
from langchain_huggingface import HuggingFaceEmbeddings

df = pd.read_csv("dataset_new.csv")

docs = []

for idx, row in df.iterrows():
    page_content = f"""
    Dental Category: {row['Category']}

    Target Age Group: {row['Age_Group']}

    Patient Question:
    {row['Question']}

    Expert Answer:
    {row['Answer']}
    """.strip()
    
    docs.append(
        Document(
            page_content=page_content.strip(),
            metadata={
                "id": int(idx),
                "question": str(row["Question"]),
                "answer": str(row["Answer"]),
                "category": str(row["Category"]),
                "age": str(row["Age_Group"])
            }
        )
    )

embedding_model = HuggingFaceEmbeddings(
    model_name="sentence-transformers/all-MiniLM-L6-v2",
    encode_kwargs={
        "normalize_embeddings": True
    }
)

vector_db = FAISS.from_documents(
    docs,
    embedding_model
)

vector_db.save_local("vectorstore")

print("=" * 50)
print(f"Vector DB Created Successfully!")
print(f"Total Documents Indexed: {len(docs)}")
print("Embedding Model: sentence-transformers/all-MiniLM-L6-v2")
print("Vector Store: FAISS")
print("=" * 50)