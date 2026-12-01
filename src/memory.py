import json
import re

from langchain_chroma import Chroma
from langchain_huggingface import HuggingFaceEmbeddings
from langchain_ollama import ChatOllama


# -------------------------
# Embeddings
# -------------------------

embeddings = HuggingFaceEmbeddings(
    model_name="sentence-transformers/all-MiniLM-L6-v2"
)


# -------------------------
# Memory Vector Store
# -------------------------

# New collection name: the old "conversation_memory" collection is full of raw questions, so it is
# left untouched on disk and simply no longer used.
vectorstore = Chroma(
    collection_name="user_memory",
    embedding_function=embeddings,
    persist_directory="./vectorstore"
)

# Local model used ONLY to decide whether a message contains a long-term fact (same model as the chat).
extractor = ChatOllama(model="qwen2.5-coder:3b", temperature=0, format="json")

# Two facts with cosine similarity >= this are treated as duplicates (MiniLM vectors are unit length).
DUPLICATE_COSINE = 0.90
MAX_FACTS_PER_MESSAGE = 5

# Cheap pre-filter: a message with no first-person wording cannot contain a personal fact,
# so "What is LSTM?" never even reaches the LLM.
FIRST_PERSON = re.compile(r"\b(i|i'm|i’m|im|i've|i’ve|my|me|mine|myself)\b", re.IGNORECASE)

EXTRACTION_PROMPT = """You extract long-term personal facts about the USER from one chat message.

Save a fact ONLY if the user explicitly states it about themselves AND it will still matter in future conversations: name, education, field of study, skills, preferences, goals, projects, important personal context.
Do NOT save: questions, requests, technical or general-knowledge topics, anything about an uploaded document, temporary or one-off remarks, or anything the user did not say.

Write each fact as a short third-person sentence starting with "User". If there is nothing worth saving, return an empty list.
Reply with JSON only, in this shape: {{"facts": ["..."]}}

MESSAGE:
{message}
"""


# -------------------------
# Helpers
# -------------------------

def _normalize(text):
    return re.sub(r"[^a-z0-9]+", " ", text.lower()).strip()


def _supported_by_message(fact, message):
    """Reject facts the small model invented: most content words must come from the user's message."""
    skip = {"user", "with", "that", "this", "from", "about", "their", "also", "currently"}
    words = [w for w in re.findall(r"[a-z0-9]+", fact.lower()) if len(w) > 3 and w not in skip]
    if not words:
        return False
    message_prefixes = {w[:4] for w in re.findall(r"[a-z0-9]+", message.lower())}
    return sum(w[:4] in message_prefixes for w in words) / len(words) >= 0.5


def _is_duplicate(fact):
    hits = vectorstore.similarity_search_with_score(fact, k=1)
    if not hits:
        return False
    doc, distance = hits[0]
    cosine = 1 - distance / 2  # Chroma returns squared L2; for unit vectors cosine = 1 - d/2
    return cosine >= DUPLICATE_COSINE or _normalize(doc.page_content) == _normalize(fact)


def extract_facts(message):
    """Ask the local model for long-term facts in `message`. Returns [] on anything unexpected."""
    if not FIRST_PERSON.search(message):
        return []
    try:
        raw = extractor.invoke(EXTRACTION_PROMPT.format(message=message)).content
        facts = json.loads(raw).get("facts", [])
    except Exception as error:  # Ollama down, bad JSON, ... -> never break the chat
        print(f"[MEMORY] extraction skipped: {error}", flush=True)
        return []
    if not isinstance(facts, list):
        return []
    return [f.strip() for f in facts if isinstance(f, str) and 8 <= len(f.strip()) <= 200 and _supported_by_message(f, message)]


# -------------------------
# Save Memory
# -------------------------

def save_memory(text):
    """Store only new, long-term facts about the user found in `text`. Returns the facts saved."""
    saved = []
    for fact in extract_facts(text)[:MAX_FACTS_PER_MESSAGE]:
        if _is_duplicate(fact):
            continue
        vectorstore.add_texts([fact])
        saved.append(fact)
    print(f"[MEMORY] message={text!r} saved={saved}", flush=True)
    return saved


# -------------------------
# Search Memory
# -------------------------

def search_memory(query, k=5):

    results = vectorstore.similarity_search(
        query,
        k=k
    )

    return [
        doc.page_content
        for doc in results
    ]
