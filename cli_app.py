from langchain_ollama import ChatOllama
from langchain_core.messages import HumanMessage, AIMessage

from src.memory import save_memory, search_memory
from langchain_chroma import Chroma
from langchain_huggingface import HuggingFaceEmbeddings


# -------------------------
# LLM
# -------------------------

llm = ChatOllama(
    model="qwen2.5-coder:3b",
    temperature=0.3
)


# -------------------------
# Document Vector Store
# -------------------------

embeddings = HuggingFaceEmbeddings(
    model_name="sentence-transformers/all-MiniLM-L6-v2"
)

document_store = Chroma(
    persist_directory="./vectorstore/documents",
    embedding_function=embeddings
)


# -------------------------
# Chat
# -------------------------

chat_history = []

print("AI Assistant is ready!")
print("Ask questions about your documents or chat normally.")
print("Type 'exit' to quit.\n")


while True:

    user_input = input("You: ")

    if user_input.lower() == "exit":
        break


    # -------------------------
    # Retrieve memories
    # -------------------------

    memories = search_memory(user_input)

    memory_context = "\n".join(memories)


    # -------------------------
    # Retrieve document context
    # -------------------------

    documents = document_store.similarity_search(
        user_input,
        k=3
    )

    document_context = "\n\n".join(
        doc.page_content for doc in documents
    )


    # -------------------------
    # Build prompt
    # -------------------------

    prompt = f"""
You are an AI assistant with persistent memory and document knowledge.

RELEVANT MEMORY:
{memory_context}

RELEVANT DOCUMENT CONTEXT:
{document_context}

USER QUESTION:
{user_input}

INSTRUCTIONS:

1. Use relevant memories when answering.
2. Use the document context when the question is related to the document.
3. Do not invent information that is not supported by the provided context.
4. If the document does not contain the answer, say that the answer is not available in the document.
5. Answer clearly and directly.
"""


    # -------------------------
    # Generate response
    # -------------------------

    response = llm.invoke([
        HumanMessage(content=prompt)
    ])


    # -------------------------
    # Save conversation
    # -------------------------

    chat_history.append(
        HumanMessage(content=user_input)
    )

    chat_history.append(
        AIMessage(content=response.content)
    )


    # Save user message as memory
    save_memory(
        f"User fact/conversation: {user_input}"
    )


    print(f"\nAI: {response.content}\n")