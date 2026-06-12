import os

from langchain_community.document_loaders import PyPDFLoader
from langchain_text_splitters import RecursiveCharacterTextSplitter
from langchain_community.vectorstores import Chroma
from langchain_community.embeddings import HuggingFaceEmbeddings
from langchain_groq import ChatGroq

# ==========================================
# CONFIGURATION
# ==========================================

from dotenv import load_dotenv

load_dotenv()

GROQ_API_KEY = os.getenv("GROQ_API_KEY")

# ==========================================
# LOAD PDF
# ==========================================

print("Loading PDF...")

loader = PyPDFLoader("textbook.pdf")
docs = loader.load()

print(f"Loaded {len(docs)} pages")

# ==========================================
# CHUNKING
# ==========================================

print("Creating chunks...")

splitter = RecursiveCharacterTextSplitter(
    chunk_size=250,
    chunk_overlap=30,
    separators=["\n\n", "\n", ".", "?", "!"]
)

chunks = splitter.split_documents(docs)

print(f"Created {len(chunks)} chunks")

# ==========================================
# EMBEDDINGS
# ==========================================

print("Loading embedding model...")

embedding_model = HuggingFaceEmbeddings(
    model_name="sentence-transformers/all-MiniLM-L6-v2"
)

# ==========================================
# VECTOR DATABASE
# ==========================================

print("Building ChromaDB...")

db = Chroma.from_documents(
    documents=chunks,
    embedding=embedding_model,
    persist_directory="./chroma_db"
)

print("ChromaDB ready!")

# ==========================================
# GROQ LLM
# ==========================================

llm = ChatGroq(
    model="llama-3.3-70b-versatile",
    temperature=0
)

print("Groq model connected!")

# ==========================================
# CHAT LOOP
# ==========================================

print("\n===================================")
print("PDF Q&A BOT READY")
print("Type 'exit' to quit")
print("===================================\n")

while True:

    question = input("Question: ")

    if question.lower() == "exit":
        break

    # Retrieve relevant chunks
    docs_found = db.similarity_search(question, k=3)

    context = "\n\n".join(
        [doc.page_content for doc in docs_found]
    )

    prompt = f"""
You are a PDF question answering assistant.

Use the context below to answer the question.

Context:
{context}

Question:
{question}

Answer:
"""

    response = llm.invoke(prompt)

    print("\nANSWER:\n")
    print(response.content)

    print("\n" + "=" * 60 + "\n")