"""
Streamlit Web UI for the Debales AI Chatbot.
Beautiful chat interface with source indicators and message history.
"""

import streamlit as st
import time
from config import validate_config
from knowledge_base import get_vectorstore
from graph import run_agent


# --- Page Configuration ---

st.set_page_config(
    page_title="Debales AI Assistant",
    page_icon="🤖",
    layout="centered",
    initial_sidebar_state="expanded",
)

# --- Custom CSS ---

st.markdown("""
<style>
    @import url('https://fonts.googleapis.com/css2?family=Inter:wght@300;400;500;600;700&display=swap');

    /* Global Styles */
    .stApp {
        font-family: 'Inter', sans-serif;
    }

    /* Header */
    .main-header {
        text-align: center;
        padding: 1.5rem 0 1rem;
        background: linear-gradient(135deg, #667eea 0%, #764ba2 100%);
        border-radius: 16px;
        margin-bottom: 1.5rem;
        color: white;
        box-shadow: 0 8px 32px rgba(102, 126, 234, 0.3);
    }

    .main-header h1 {
        font-size: 2rem;
        font-weight: 700;
        margin: 0;
        color: white;
    }

    .main-header p {
        font-size: 0.95rem;
        opacity: 0.9;
        margin-top: 0.3rem;
    }

    /* Chat Messages */
    .user-message {
        background: linear-gradient(135deg, #667eea 0%, #764ba2 100%);
        color: white;
        padding: 1rem 1.2rem;
        border-radius: 18px 18px 4px 18px;
        margin: 0.5rem 0;
        max-width: 85%;
        margin-left: auto;
        font-size: 0.95rem;
        box-shadow: 0 2px 12px rgba(102, 126, 234, 0.25);
    }

    .assistant-message {
        background: #f8f9fc;
        color: #1a1a2e;
        padding: 1rem 1.2rem;
        border-radius: 18px 18px 18px 4px;
        margin: 0.5rem 0;
        max-width: 85%;
        font-size: 0.95rem;
        border: 1px solid #e8ecf4;
        box-shadow: 0 1px 6px rgba(0,0,0,0.06);
    }

    /* Route Badge */
    .route-badge {
        display: inline-block;
        padding: 0.25rem 0.75rem;
        border-radius: 20px;
        font-size: 0.75rem;
        font-weight: 600;
        text-transform: uppercase;
        letter-spacing: 0.5px;
        margin-top: 0.5rem;
    }

    .route-debales {
        background: linear-gradient(135deg, #a8edea 0%, #fed6e3 100%);
        color: #2d3748;
    }

    .route-external {
        background: linear-gradient(135deg, #ffecd2 0%, #fcb69f 100%);
        color: #2d3748;
    }

    .route-mixed {
        background: linear-gradient(135deg, #c3cfe2 0%, #f5f7fa 100%);
        color: #2d3748;
    }

    /* Sidebar */
    .sidebar-info {
        background: #f8f9fc;
        padding: 1rem;
        border-radius: 12px;
        border: 1px solid #e8ecf4;
        margin-bottom: 1rem;
    }

    /* Example prompts */
    .example-prompt {
        background: white;
        padding: 0.6rem 1rem;
        border-radius: 10px;
        border: 1px solid #e8ecf4;
        margin: 0.3rem 0;
        cursor: pointer;
        transition: all 0.2s ease;
        font-size: 0.85rem;
    }

    .example-prompt:hover {
        border-color: #667eea;
        box-shadow: 0 2px 8px rgba(102, 126, 234, 0.15);
    }

    /* Hide Streamlit branding */
    #MainMenu {visibility: hidden;}
    footer {visibility: hidden;}
    header {visibility: hidden;}
</style>
""", unsafe_allow_html=True)


# --- Initialize Session State ---

if "messages" not in st.session_state:
    st.session_state.messages = []

if "initialized" not in st.session_state:
    st.session_state.initialized = False


# --- Initialize the System ---

@st.cache_resource
def initialize_system():
    """Initialize the knowledge base and validate config."""
    validate_config()
    vectorstore = get_vectorstore()
    return vectorstore


# --- Sidebar ---

with st.sidebar:
    st.markdown("### ⚙️ About")
    st.markdown("""
    <div class="sidebar-info">
        <strong>Debales AI Assistant</strong> is an intelligent chatbot built with LangGraph 
        that uses RAG and SERP API to answer questions.
    </div>
    """, unsafe_allow_html=True)

    st.markdown("### 🔀 How Routing Works")
    st.markdown("""
    | Query Type | Tool Used |
    |---|---|
    | 🏢 About Debales AI | RAG Knowledge Base |
    | 🌍 General Questions | SERP API (Google) |
    | 🔄 Mixed/Comparison | Both RAG + SERP |
    """)

    st.markdown("### 💡 Try These Prompts")

    example_prompts = [
        "What does Debales AI do?",
        "What AI agents does Debales offer?",
        "How does Debales AI help freight brokers?",
        "What is the capital of Japan?",
        "Compare Debales AI with other logistics AI tools",
    ]

    for prompt in example_prompts:
        if st.button(f"→ {prompt}", key=f"btn_{prompt}", use_container_width=True):
            st.session_state.pending_prompt = prompt

    st.markdown("---")
    if st.button("🗑️ Clear Chat History", use_container_width=True):
        st.session_state.messages = []
        st.rerun()

    st.markdown("---")
    st.markdown("""
    <div style="text-align: center; opacity: 0.5; font-size: 0.8rem;">
        Built with LangGraph + RAG + SERP API<br>
        Debales AI Intern Assignment
    </div>
    """, unsafe_allow_html=True)


# --- Main Content ---

# Header
st.markdown("""
<div class="main-header">
    <h1>🤖 Debales AI Assistant</h1>
    <p>Ask me anything about Debales AI or any topic!</p>
</div>
""", unsafe_allow_html=True)

# Initialize system
try:
    with st.spinner("🔄 Initializing knowledge base..."):
        initialize_system()
    if not st.session_state.initialized:
        st.session_state.initialized = True
except Exception as e:
    st.error(f"❌ Initialization Error: {e}")
    st.info("Please make sure your `.env` file has valid API keys. See `.env.example` for reference.")
    st.stop()

# Display chat history
for msg in st.session_state.messages:
    if msg["role"] == "user":
        with st.chat_message("user", avatar="🧑"):
            st.markdown(msg["content"])
    else:
        with st.chat_message("assistant", avatar="🤖"):
            st.markdown(msg["content"])
            if msg.get("route"):
                route = msg["route"]
                route_class = f"route-{route}"
                sources = ", ".join(msg.get("sources_used", []))
                st.markdown(
                    f'<span class="route-badge {route_class}">🔀 {route}</span> '
                    f'<span style="font-size: 0.8rem; color: #888;">Sources: {sources}</span>',
                    unsafe_allow_html=True,
                )


# --- Handle Input ---

# Check for pending prompt from sidebar
if "pending_prompt" in st.session_state:
    prompt = st.session_state.pending_prompt
    del st.session_state.pending_prompt
else:
    prompt = st.chat_input("Ask me anything about Debales AI...")

if prompt:
    # Add user message
    st.session_state.messages.append({"role": "user", "content": prompt})
    with st.chat_message("user", avatar="🧑"):
        st.markdown(prompt)

    # Generate response
    with st.chat_message("assistant", avatar="🤖"):
        with st.spinner("🔍 Thinking..."):
            try:
                result = run_agent(prompt)

                # Display response
                st.markdown(result["response"])

                # Display route badge
                route = result["route"]
                route_class = f"route-{route}"
                sources = ", ".join(result.get("sources_used", []))
                st.markdown(
                    f'<span class="route-badge {route_class}">🔀 {route}</span> '
                    f'<span style="font-size: 0.8rem; color: #888;">Sources: {sources}</span>',
                    unsafe_allow_html=True,
                )

                # Save to history
                st.session_state.messages.append({
                    "role": "assistant",
                    "content": result["response"],
                    "route": result["route"],
                    "sources_used": result["sources_used"],
                })

            except Exception as e:
                error_msg = f"❌ Error: {str(e)}"
                st.error(error_msg)
                st.session_state.messages.append({
                    "role": "assistant",
                    "content": error_msg,
                })
