import hashlib
import os
import re
from datetime import datetime

import streamlit as st
from langchain_core.messages import HumanMessage
from langchain_ollama import ChatOllama

from src.memory import save_memory, search_memory
from src.rag import create_vectorstore, load_pdf, retrieve_documents


st.set_page_config(page_title="Memory AI", page_icon="🧠", layout="wide", initial_sidebar_state="expanded")

DEFAULTS = {
    "messages": [], "chats": [], "active_chat": None, "panel": None, "pending_prompt": None, "pending_mode": None,
    "document_name": None, "document_collection": None, "document_count": 0,
    "processed_file_hash": None, "temperature": 0.3, "soft_theme": True,
}
for key, value in DEFAULTS.items():
    if key not in st.session_state:
        st.session_state[key] = value


# ---------- UI callbacks (state only, no AI logic) ----------
def reset_chat():
    st.session_state.messages = []
    st.session_state.active_chat = None


def open_chat(index):
    st.session_state.messages = list(st.session_state.chats[index]["messages"])
    st.session_state.active_chat = index


def sync_chat():
    """Keep the sidebar history in step with the live conversation."""
    title = next((m["content"] for m in st.session_state.messages if m["role"] == "user"), "New conversation")
    entry = {"title": title[:60], "messages": list(st.session_state.messages)}
    if st.session_state.active_chat is None:
        st.session_state.chats.append(entry)
        st.session_state.active_chat = len(st.session_state.chats) - 1
    else:
        st.session_state.chats[st.session_state.active_chat] = entry


def toggle_panel(name):
    st.session_state.panel = None if st.session_state.panel == name else name


def toggle_theme():
    st.session_state.soft_theme = not st.session_state.soft_theme


def card_action(prompt, needs_document, mode=None):
    if needs_document and not st.session_state.document_collection:
        st.session_state.panel = "documents"
        st.toast("Upload a PDF in the Documents panel in the sidebar first.", icon="📄")
    else:
        st.session_state.pending_prompt = prompt
        st.session_state.pending_mode = mode


# ---------- Styling (CSS only; every rule is injected as one minified <style> block) ----------
STATIC_CSS = """
@import url('https://fonts.googleapis.com/css2?family=Manrope:wght@400;500;600;700;800&family=Plus+Jakarta+Sans:wght@600;700;800&display=swap');
html, body {background: var(--base);}
[data-testid='stAppViewContainer'], [data-testid='stMain'] {background: transparent;}
.stApp {color: var(--ink); font-family: 'Manrope', ui-sans-serif, system-ui, sans-serif;}
#MainMenu, footer, [data-testid='stAppDeployButton'], [data-testid='stMainMenu'] {display: none;}
[data-testid='stHeader'] {background: transparent;}
[data-testid='stHeader'] *, [data-testid='stSidebarCollapseButton'] *, [data-testid='stExpandSidebarButton'] * {color: var(--ink);}
.block-container {max-width: 1040px; padding: 1rem 2.5rem 7rem;}
.stApp [data-testid='stMarkdownContainer'] {color: var(--ink);}
.stApp [data-testid='stCaptionContainer'], .stApp [data-testid='stCaptionContainer'] * {color: var(--muted);}
.stApp [data-testid='stWidgetLabel'] *, .stApp [data-testid='stSpinner'] *, .stApp [data-testid='stSlider'] * {color: var(--ink);}

/* sidebar */
section[data-testid='stSidebar'] {background: transparent; border: 0;}
section[data-testid='stSidebar'] > div {background: var(--panel); backdrop-filter: blur(26px); -webkit-backdrop-filter: blur(26px); border-right: 1px solid var(--line); box-shadow: 12px 0 44px rgba(83,52,135,.08);}
section[data-testid='stSidebar'] [data-testid='stVerticalBlock'] {gap: .3rem;}
.brand {display: flex; align-items: center; gap: 13px; padding: .3rem .2rem .9rem;}
.brand-mark {width: 50px; height: 50px; display: flex; align-items: center; justify-content: center; border-radius: 15px; background: linear-gradient(135deg,#b685ff,#6732bd 75%); font-size: 1.55rem; box-shadow: 0 10px 22px rgba(101,50,188,.28);}
.brand-name {font-family: 'Plus Jakarta Sans', sans-serif; font-weight: 800; font-size: 1.3rem; letter-spacing: -.6px; color: var(--ink);}
.brand-sub {white-space: nowrap; font-size: .72rem; color: var(--muted); margin-top: 2px;}
.rule {height: 1px; background: var(--line); margin: .6rem 0;}
.side-title {font-family: 'Plus Jakarta Sans', sans-serif; font-weight: 800; font-size: 1rem; color: var(--ink); padding: .9rem .3rem .75rem; line-height: 1.2;}
.empty-chats {color: var(--muted); font-size: .84rem; line-height: 1.5; padding: .2rem .7rem .6rem;}
.profile {display: flex; align-items: center; gap: 11px; padding: .3rem .2rem;}
.avatar {width: 46px; height: 46px; border-radius: 50%; display: flex; align-items: center; justify-content: center; color: #fff; font-size: 1.1rem; background: linear-gradient(135deg,#ba91ff,#6336cb); box-shadow: 0 8px 20px rgba(99,54,203,.25);}
.profile-name {color: var(--ink); font-weight: 800; font-size: .95rem;}
.status {display: inline-flex; gap: 6px; align-items: center; margin-top: 3px; padding: 3px 8px; border-radius: 8px; background: var(--chip); color: var(--muted); font-size: .7rem;}
.status-dot {width: 7px; height: 7px; background: #22c55e; border-radius: 50%;}
section[data-testid='stSidebar'] .stButton > button {width: 100%; justify-content: flex-start; text-align: left; gap: .6rem; background: transparent; border: 0; box-shadow: none; border-radius: 12px; padding: .55rem .7rem; min-height: 0; font-weight: 600; font-size: .9rem; color: var(--ink);}
section[data-testid='stSidebar'] .stButton > button * {color: var(--ink);}
section[data-testid='stSidebar'] .stButton > button > div, section[data-testid='stSidebar'] .stButton > button span[data-has-shortcut] {width: 100%; justify-content: flex-start; text-align: left;}
section[data-testid='stSidebar'] .st-key-new_chat button > div, section[data-testid='stSidebar'] .st-key-new_chat button span[data-has-shortcut] {justify-content: center;}
section[data-testid='stSidebar'] .stButton > button:hover {background: var(--hover);}
section[data-testid='stSidebar'] .st-key-new_chat button {justify-content: center; min-height: 3rem; border-radius: 15px; font-size: 1rem; background: linear-gradient(105deg,#57338b,#37235f) !important; box-shadow: 0 11px 24px rgba(78,44,140,.27);}
section[data-testid='stSidebar'] .st-key-new_chat button * {color: #fff !important;}
section[data-testid='stSidebar'] .st-key-new_chat button:hover {filter: brightness(1.15);}
.st-key-panel {background: var(--panel-solid); border: 1px solid var(--line); border-radius: 16px; padding: .8rem .8rem .5rem;}
.stApp [data-testid='stTextInputRootElement'], .stApp [data-testid='stTextInputRootElement'] > div {background: var(--panel-solid) !important; border-radius: 14px;}
.stApp [data-testid='stTextInputRootElement'] {border: 1px solid var(--line) !important;}
.stApp input {color: var(--ink) !important; -webkit-text-fill-color: var(--ink);}
.stApp input::placeholder {color: var(--muted) !important; -webkit-text-fill-color: var(--muted); opacity: 1;}
.stApp [data-testid='stFileUploaderDropzone'] {background: var(--panel-solid); border: 1px dashed rgba(105,62,192,.4); border-radius: 14px;}
.stApp [data-testid='stFileUploaderDropzone'] *, .stApp [data-testid='stFileUploaderFile'] * {color: var(--ink);}
.stApp [data-testid='stFileUploaderDropzone'] button {background: var(--violet); border: 0;}
.stApp [data-testid='stFileUploaderDropzone'] button * {color: #fff !important;}
.stApp [data-baseweb='slider'] div[role='slider'] {background: var(--violet) !important;}

/* top-right buttons */
.st-key-theme_button, .st-key-library_button {display: flex; justify-content: flex-end;}
.st-key-theme_button button, .st-key-library_button button {width: 44px; height: 44px; min-height: 0; padding: 0; border: 1px solid var(--line); border-radius: 13px; background: var(--panel-solid); box-shadow: none;}
.st-key-theme_button button *, .st-key-library_button button * {color: var(--ink) !important;}
.st-key-theme_button button:hover, .st-key-library_button button:hover {border-color: rgba(109,59,214,.6);}

/* hero */
.hero {text-align: center; max-width: 720px; margin: 1.6rem auto 0;}
.orb {position: relative; width: 92px; height: 92px; margin: 0 auto; border-radius: 50%; background: radial-gradient(circle at 32% 28%,#f6efff 0,#c9a6ff 38%,#8a55e6 100%); box-shadow: 0 18px 40px rgba(124,74,219,.32), inset -8px -10px 20px rgba(80,34,160,.28);}
.orb:after {content: ''; position: absolute; left: -30px; right: -30px; top: 50%; height: 28px; border: 3px solid rgba(190,150,255,.55); border-radius: 50%; transform: translateY(-50%) rotate(-14deg);}
.greeting {color: var(--accent); font-weight: 700; font-size: 1.15rem; margin-top: 1.5rem;}
.stApp .hero h1 {margin: .45rem 0 .6rem; padding: 0; color: var(--ink); font-family: 'Plus Jakarta Sans', sans-serif; font-size: clamp(2.2rem,4vw,3.2rem); line-height: 1.12; letter-spacing: -2px; font-weight: 800;}
.stApp .hero p {max-width: 580px; margin: 0 auto; color: var(--muted); font-size: 1.05rem; line-height: 1.55;}

/* composer */
.st-key-composer {max-width: 780px; margin: 1.5rem auto 0; gap: 0;}
div[data-testid='stChatInput'] {border: 1px solid rgba(143,93,235,.42) !important; border-radius: 20px !important; background: var(--panel-solid) !important; backdrop-filter: blur(18px); box-shadow: 0 14px 34px rgba(94,60,153,.12); overflow: hidden;}
div[data-testid='stChatInput'] > div, div[data-testid='stChatInput'] [data-baseweb] {background: transparent !important; border: 0 !important;}
div[data-testid='stChatInput'] textarea {color: var(--ink) !important; -webkit-text-fill-color: var(--ink); font-family: 'Manrope', sans-serif; font-size: 1.02rem; min-height: 3.4rem; padding: 1rem;}
div[data-testid='stChatInput'] textarea::placeholder {color: var(--muted) !important; -webkit-text-fill-color: var(--muted); opacity: 1;}
div[data-testid='stChatInput'] button {background: #6d3ed1 !important; border-radius: 12px; margin-right: 8px;}
div[data-testid='stChatInput'] button {color: #fff !important;} div[data-testid='stChatInput'] button:disabled {opacity: .55;}
div[data-testid='stBottom'], div[data-testid='stBottom'] > div, [data-testid='stBottomBlockContainer'] {background: transparent !important;}
[data-testid='stBottomBlockContainer'] {max-width: 900px; padding-bottom: 1.4rem;}
.composer-meta {display: flex; justify-content: space-between; align-items: center; gap: .8rem; margin-top: .65rem; color: var(--muted); font-size: .8rem;}
.chip {padding: .3rem .7rem; border: 1px solid var(--line); border-radius: 10px; background: var(--panel-solid); color: var(--ink); font-weight: 600; font-size: .78rem; white-space: nowrap;}

/* action cards: HTML is only the visual, an invisible native button on top performs the action */
.st-key-cards {max-width: 780px; margin: 1.5rem auto 0;}
div[class*='st-key-card_'] {position: relative; gap: 0 !important;}
div[class*='st-key-card_'] .stButton {position: absolute; inset: 0; z-index: 2;}
div[class*='st-key-card_'] .stButton button {width: 100%; height: 100%; opacity: 0; cursor: pointer;}
.feature-card {min-height: 150px; padding: 1rem 1.1rem 1.1rem; border: 1px solid var(--line); border-radius: 18px; background: var(--panel); backdrop-filter: blur(14px); box-shadow: 0 8px 26px rgba(94,60,153,.07); transition: all .18s ease;}
div[class*='st-key-card_']:hover .feature-card {transform: translateY(-2px); border-color: rgba(109,59,214,.45); box-shadow: 0 14px 30px rgba(94,60,153,.14);}
.feature-symbol {width: 40px; height: 40px; border-radius: 12px; display: flex; align-items: center; justify-content: center; background: var(--chip); font-size: 1.15rem; margin-bottom: .7rem;}
.stApp .feature-card h3 {margin: 0 0 .25rem; padding: 0; font-family: 'Plus Jakarta Sans', sans-serif; font-size: 1rem; font-weight: 800; color: var(--ink);}
.stApp .feature-card p {margin: 0; color: var(--muted); font-size: .86rem; line-height: 1.45;}

/* conversation */
.st-key-chat {max-width: 860px; margin: .4rem auto 0;}
div[data-testid='stChatMessage'] {background: transparent; padding: .3rem 0 .8rem; border-radius: 18px;}
div[data-testid='stChatMessage'] * {color: var(--ink);}
div[data-testid='stChatMessage'] [data-testid='stMarkdownContainer'] {line-height: 1.65;}
div[data-testid='stChatMessage']:has([data-testid='stChatMessageAvatarUser']) {background: var(--panel); border: 1px solid var(--line); padding: .8rem 1rem;}
[data-testid='stChatMessageAvatarUser'] {background: linear-gradient(135deg,#ad81f7,#6840c9);}
[data-testid='stChatMessageAvatarAssistant'] {background: linear-gradient(135deg,#eadcff,#9b6bea);}
@media (max-width: 900px) {.block-container {padding-left: 1.2rem; padding-right: 1.2rem;} .stApp .hero h1 {letter-spacing: -1.4px;}}
"""

if st.session_state.soft_theme:
    t = dict(ink="#151326", muted="#746e90", accent="#6532c6", panel="rgba(255,255,255,.60)", solid="rgba(255,255,255,.82)",
             line="rgba(117,83,194,.17)", chip="#ede4ff", hover="rgba(123,80,207,.10)", active="rgba(123,80,207,.17)", base="#faf9fe",
             bg="radial-gradient(circle at 60% 8%,rgba(205,174,255,.42),transparent 38%),radial-gradient(ellipse at 0% 100%,rgba(211,188,255,.5),transparent 40%),radial-gradient(ellipse at 100% 100%,rgba(219,200,255,.45),transparent 36%),linear-gradient(135deg,#f0eaff 0%,#fffafe 42%,#fff 66%,#f1ebff 100%)")
else:
    t = dict(ink="#f4f0ff", muted="#b9b0d4", accent="#c3a3ff", panel="rgba(36,29,58,.72)", solid="rgba(48,40,76,.88)",
             line="rgba(215,196,255,.17)", chip="#3a2e5c", hover="rgba(190,160,255,.12)", active="rgba(190,160,255,.20)", base="#171325",
             bg="radial-gradient(circle at 60% 8%,rgba(120,80,200,.30),transparent 38%),radial-gradient(ellipse at 0% 100%,rgba(100,60,180,.30),transparent 40%),radial-gradient(ellipse at 100% 100%,rgba(110,70,190,.25),transparent 36%),#171325")

dynamic_css = (
    f":root{{--ink:{t['ink']};--muted:{t['muted']};--accent:{t['accent']};--panel:{t['panel']};--panel-solid:{t['solid']};"
    f"--line:{t['line']};--chip:{t['chip']};--hover:{t['hover']};--active:{t['active']};--base:{t['base']};--violet:#6938d3}}"
    f".stApp{{background:{t['bg']}}}"
)
if st.session_state.active_chat is not None:
    dynamic_css += f".st-key-chat_{st.session_state.active_chat} button{{background:var(--active) !important}}"
if st.session_state.panel:
    dynamic_css += f".st-key-nav_{st.session_state.panel} button{{background:var(--active) !important}}"

# Collapse to a single line: no indentation / blank lines, so Markdown can never treat it as a code block.
minified = " ".join(line.strip() for line in STATIC_CSS.splitlines() if line.strip() and not line.strip().startswith("/*"))
st.markdown(f"<style>{minified} {dynamic_css}</style>", unsafe_allow_html=True)

llm = ChatOllama(model="qwen2.5-coder:3b", temperature=st.session_state.temperature)

# ---------- Sidebar ----------
with st.sidebar:
    st.markdown("<div class='brand'><div class='brand-mark'>🧠</div><div><div class='brand-name'>Memory AI</div><div class='brand-sub'>Your personal document assistant</div></div></div>", unsafe_allow_html=True)
    st.button("New chat", icon=":material/add:", key="new_chat", use_container_width=True, on_click=reset_chat)
    search_query = st.text_input("Search chats", placeholder="Search chats...", label_visibility="collapsed")
    st.markdown("<div class='side-title'>Chats</div>", unsafe_allow_html=True)
    visible = [(i, c) for i, c in enumerate(st.session_state.chats) if not search_query or search_query.lower() in c["title"].lower()]
    with st.container(key="chats"):
        if visible:
            for i, chat in reversed(visible[-8:]):
                label = chat["title"] if len(chat["title"]) <= 30 else chat["title"][:29] + "…"
                st.button(label, icon=":material/chat_bubble_outline:", key=f"chat_{i}", use_container_width=True, on_click=open_chat, args=(i,))
        elif search_query:
            st.markdown("<div class='empty-chats'>No chats match your search.</div>", unsafe_allow_html=True)
        else:
            st.markdown("<div class='empty-chats'>No conversations yet. Start a new chat and it will appear here.</div>", unsafe_allow_html=True)

    st.markdown("<div class='rule'></div>", unsafe_allow_html=True)
    doc_label = "Documents  ·  1" if st.session_state.document_name else "Documents"
    st.button(doc_label, icon=":material/description:", key="nav_documents", use_container_width=True, on_click=toggle_panel, args=("documents",))
    st.button("Memory", icon=":material/layers:", key="nav_memory", use_container_width=True, on_click=toggle_panel, args=("memory",))
    st.button("Settings", icon=":material/settings:", key="nav_settings", use_container_width=True, on_click=toggle_panel, args=("settings",))

    panel = st.session_state.panel
    if panel:
        with st.container(key="panel"):
            if panel == "documents":
                uploaded_file = st.file_uploader("Upload a PDF", type=["pdf"], label_visibility="collapsed")
                if uploaded_file is not None:
                    file_bytes = uploaded_file.getvalue()
                    file_hash = hashlib.md5(file_bytes).hexdigest()
                    if st.session_state.processed_file_hash != file_hash:
                        os.makedirs("data/uploads", exist_ok=True)
                        pdf_path = os.path.join("data/uploads", uploaded_file.name)
                        with open(pdf_path, "wb") as file:
                            file.write(file_bytes)
                        with st.spinner("Preparing your document..."):
                            chunks = load_pdf(pdf_path)
                            collection_name = f"uploaded_{file_hash[:10]}"
                            create_vectorstore(chunks, collection_name=collection_name)
                        st.session_state.document_name = uploaded_file.name
                        st.session_state.document_collection = collection_name
                        st.session_state.document_count = len(chunks)
                        st.session_state.processed_file_hash = file_hash
                        st.success("Document ready for chat.")
                if st.session_state.document_name:
                    st.caption(f"📄 {st.session_state.document_name} · {st.session_state.document_count} chunks indexed")
                else:
                    st.caption("No document uploaded yet.")
            elif panel == "memory":
                memory_query = st.text_input("Search your memory", placeholder="e.g. my favourite subject")
                if memory_query:
                    found = search_memory(memory_query)
                    if found:
                        for item in found:
                            st.caption(f"• {item}")
                    else:
                        st.caption("No matching memories.")
            else:
                st.session_state.temperature = st.slider("Response temperature", 0.0, 1.0, st.session_state.temperature, 0.1)
                st.caption("Local model: Qwen 2.5 Coder 3B via Ollama")

    st.markdown("<div class='rule' style='margin-top:1.2rem'></div><div class='profile'><div class='avatar'>P</div><div><div class='profile-name'>Priyanka</div><div class='status'><span class='status-dot'></span>Local AI · Ollama</div></div></div>", unsafe_allow_html=True)

# ---------- Top bar ----------
_, top_theme, top_library = st.columns([14, 1, 1], gap="small")
with top_theme:
    st.button("", icon=":material/dark_mode:" if st.session_state.soft_theme else ":material/light_mode:", key="theme_button", on_click=toggle_theme, help="Change appearance")
with top_library:
    st.button("", icon=":material/menu_book:", key="library_button", on_click=toggle_panel, args=("documents",), help="Open documents")

# ---------- Main area ----------
user_input = None
if st.session_state.messages:
    with st.container(key="chat"):
        for message in st.session_state.messages:
            with st.chat_message(message["role"]):
                st.markdown(message["content"])
    user_input = st.chat_input("Ask anything...")
else:
    hour = datetime.now().hour
    greeting = "Good morning" if hour < 12 else "Good afternoon" if hour < 17 else "Good evening"
    st.markdown(f"<div class='hero'><div class='orb'></div><div class='greeting'>{greeting}, Priyanka 👋</div><h1>How can I help you today?</h1><p>Ask questions about your documents, get summaries, or continue a conversation with memory.</p></div>", unsafe_allow_html=True)
    with st.container(key="composer"):
        user_input = st.chat_input("Ask anything...")
        doc_hint = f"📄 {st.session_state.document_name}" if st.session_state.document_name else "No document attached"
        st.markdown(f"<div class='composer-meta'><span>{doc_hint}</span><span class='chip'>Qwen 2.5 (Local)</span></div>", unsafe_allow_html=True)
    with st.container(key="cards"):
        cols = st.columns(3, gap="medium")
        cards = [
            ("card_docs", "📄", "Chat with Documents", "Ask questions and get answers from your PDFs.",
             "Give me a short overview of the uploaded document and its main topics.", True, "broad"),
            ("card_memory", "🧠", "Use My Memory", "Get personalized answers based on what you've shared.",
             "What do you remember about me?", False, "memory"),
            ("card_summary", "✨", "Summarize & Explain", "Turn long content into clear summaries and explanations.",
             "Summarize the uploaded document in clear bullet points.", True, "broad"),
        ]
        for col, (key, icon, title, desc, prompt, needs_doc, mode) in zip(cols, cards):
            with col, st.container(key=key):
                st.markdown(f"<div class='feature-card'><div class='feature-symbol'>{icon}</div><h3>{title}</h3><p>{desc}</p></div>", unsafe_allow_html=True)
                st.button(title, key=f"btn_{key}", on_click=card_action, args=(prompt, needs_doc, mode))

input_mode = None
if not user_input and st.session_state.pending_prompt:
    user_input = st.session_state.pending_prompt
    input_mode = st.session_state.pending_mode
    st.session_state.pending_prompt = st.session_state.pending_mode = None

# ---------- Chat flow ----------
NOT_IN_DOCUMENT = "The answer is not available in the uploaded document."
# The user is explicitly pointing at the PDF ("according to this document", "in the pdf", ...)
DOC_REF = re.compile(r"\b(the|this|that|my|attached|uploaded)\s+(uploaded\s+|attached\s+)?(document|pdf|file|paper|question bank)\b", re.IGNORECASE)

if user_input:
    st.session_state.messages.append({"role": "user", "content": user_input})
    doc_loaded = bool(st.session_state.document_collection)
    broad = input_mode == "broad"  # overview/summary cards: whole-document prompts skip the score filter
    # Routing: explicit document questions use ONLY the PDF; everything else may use memory and the PDF.
    doc_only = doc_loaded and (broad or (input_mode is None and bool(DOC_REF.search(user_input))))
    documents, sources = [], []
    if doc_loaded and input_mode != "memory":
        documents = retrieve_documents(user_input, k=5 if broad else 3, collection_name=st.session_state.document_collection,
                                       **({"score_threshold": None} if broad else {}))
        for document in documents:
            source = document.metadata.get("source", "Unknown")
            page = document.metadata.get("page")
            sources.append(f"{os.path.basename(source)} — Page {page + 1}" if page is not None else os.path.basename(source))
    document_context = "\n\n".join(document.page_content for document in documents)

    if doc_only and not documents:
        answer = NOT_IN_DOCUMENT  # code-level guard: explicit document question, no evidence -> the LLM is never called
    else:
        memory_context = "" if doc_only else "\n".join(search_memory(user_input))
        if doc_only:
            prompt = f"""You are a document question-answering assistant. Answer ONLY from the DOCUMENT EXCERPTS below.

RULES:
- Use only facts explicitly stated in the excerpts. Never use outside or general knowledge, even if you know the answer.
- If the excerpts do not explicitly contain the answer, reply with exactly: {NOT_IN_DOCUMENT}
- Do not guess and do not mention these rules.

DOCUMENT EXCERPTS:
{document_context}

QUESTION:
{user_input}
"""
        elif documents:
            prompt = f"""You are Memory AI, a helpful local AI assistant with two sources of context.

USER MEMORY (facts the user told you about themselves):
{memory_context}

DOCUMENT EXCERPTS (from the uploaded PDF):
{document_context}

QUESTION:
{user_input}

RULES:
- For questions about the user themselves, answer from USER MEMORY.
- For questions about topics in the document, answer only from DOCUMENT EXCERPTS and do not use outside knowledge.
- If the question needs both, combine them.
- If the excerpts do not contain what a document question asks, reply with exactly: {NOT_IN_DOCUMENT}
- Do not invent facts and do not mention these rules.
"""
        else:
            prompt = f"""You are Memory AI, a helpful local AI assistant.

RELEVANT MEMORY:
{memory_context}

USER QUESTION:
{user_input}

INSTRUCTIONS:
- Use relevant memory when it helps answer the question.
- Do not invent facts.
- Give a clear, natural answer.
"""
        with st.spinner("Thinking..."):
            response = llm.invoke([HumanMessage(content=prompt)])
            answer = response.content
        if NOT_IN_DOCUMENT.lower().rstrip(".") in answer.lower() and (doc_only or len(answer) < 2 * len(NOT_IN_DOCUMENT)):
            answer, sources = NOT_IN_DOCUMENT, []  # model refused: no sources to show
    st.session_state.messages.append({"role": "assistant", "content": answer})
    if input_mode is None:  # the action cards send canned prompts, never personal facts
        with st.spinner("Updating memory..."):
            save_memory(user_input)  # keeps only new long-term facts about the user (see src/memory.py)
    if sources:
        st.session_state.messages.append({"role": "assistant", "content": "**Sources**\n" + "\n".join(f"- 📄 {source}" for source in sources)})
    sync_chat()
    st.rerun()
