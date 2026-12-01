from langchain_community.document_loaders import PyPDFLoader
from langchain_text_splitters import RecursiveCharacterTextSplitter
from langchain_chroma import Chroma
from langchain_huggingface import HuggingFaceEmbeddings


# -------------------------
# Embeddings
# -------------------------

embeddings = HuggingFaceEmbeddings(
    model_name="sentence-transformers/all-MiniLM-L6-v2"
)

# Chroma's default (L2) relevance = 1 - distance / sqrt(2). For MiniLM's unit vectors this is
# 1 - sqrt(2) * (1 - cosine), so 0.45 meant "cosine >= ~0.61" (too strict for normal questions)
# while 0.20 means "cosine >= ~0.43". Tune with the [RAG] score log printed in the terminal.
RELEVANCE_THRESHOLD = 0.20


# -------------------------
# Load and Split PDF
# -------------------------

def load_pdf(pdf_path):

    loader = PyPDFLoader(pdf_path)

    documents = loader.load()

    text_splitter = RecursiveCharacterTextSplitter(
        chunk_size=1000,
        chunk_overlap=200
    )

    chunks = text_splitter.split_documents(documents)

    return chunks


# -------------------------
# Create Document Vector Store
# -------------------------

def create_vectorstore(chunks, collection_name="documents"):

    vectorstore = Chroma.from_documents(
        documents=chunks,
        embedding=embeddings,
        collection_name=collection_name,
        persist_directory="./vectorstore/documents"
    )

    return vectorstore


# -------------------------
# Load Existing Vector Store
# -------------------------

def load_vectorstore(collection_name="documents"):

    vectorstore = Chroma(
        collection_name=collection_name,
        persist_directory="./vectorstore/documents",
        embedding_function=embeddings
    )

    return vectorstore


# -------------------------
# Retrieve Relevant Documents
# -------------------------

def retrieve_documents(
    query,
    k=3,
    collection_name="documents",
    score_threshold=RELEVANCE_THRESHOLD
):
    """Return only chunks whose relevance >= score_threshold (None = no filtering)."""

    vectorstore = load_vectorstore(collection_name)

    results = vectorstore.similarity_search_with_relevance_scores(
        query,
        k=k
    )

    # Diagnostic: real score range appears in the terminal running Streamlit
    print(f"[RAG] query={query!r} scores={[round(s, 3) for _, s in results]} threshold={score_threshold}", flush=True)

    if score_threshold is None:
        return [doc for doc, _ in results]

    # Keep only genuinely relevant results
    return [doc for doc, score in results if score >= score_threshold]
