import os       ## environment variables handle karne ke liye
import tempfile  ## temporary files banane ke liye
import streamlit as st    ## UI banane ke liye 
from dotenv import load_dotenv   # .env files se api key load karne ke liye
from langchain_community.document_loaders import PyPDFLoader  ## PDF ko load karke text mein convert karta hai
from langchain.text_splitter import RecursiveCharacterTextSplitter  ## text ko chunks mein todta hai
from langchain.embeddings import HuggingFaceEmbeddings
from langchain.vectorstores import FAISS  
from langchain_community.tools import DuckDuckGoSearchRun, WikipediaQueryRun
from langchain_community.utilities import WikipediaAPIWrapper
from langchain.agents import initialize_agent, Tool, AgentType
from langchain.memory import ConversationBufferMemory
from langchain_groq import ChatGroq  
from langchain_community.chat_message_histories import ChatMessageHistory

## Streamlit page settings
load_dotenv()
st.set_page_config(page_title="📄 RAG + Tools Chatbot", layout="wide")
st.title("📄 RAG + Tools Chatbot")

## Sidebar config
st.sidebar.header("Configuration")
api_key = st.sidebar.text_input("Enter Your API key", type="password")
hf_token = st.sidebar.text_input("HF_TOKEN (Optional)", type="password")

## HuggingFace token ko environment variable mein store karna
if hf_token:
    os.environ["HF_TOKEN"] = hf_token
else:
    os.environ["HF_TOKEN"] = os.getenv("HF_TOKEN", "")

## Agar API key na ho to warning show karna
if not api_key:
    st.sidebar.warning("Enter Groq API key to continue")

## Embeddings helper
@st.cache_resource
def get_embeddings():
    return HuggingFaceEmbeddings(
        model_name="sentence-transformers/all-MiniLM-L6-v2",
        model_kwargs={"device": "cpu"}
    )

## Documents ko embeddings mein convert karke FAISS vector store banata hai
def create_vectorstore_from_docs(docs):
    emb = get_embeddings()
    return FAISS.from_documents(docs, emb)   

## Global retriever variable
retriever = None

## PDF Retriever tool function
def pdf_retriever_tool(query: str):
    global retriever
    if retriever is None:
        return "Please upload a PDF first."
    search_query = query if query.strip() else "main points of document"
    docs = retriever.get_relevant_documents(search_query)
    if not docs:
        return "No relevant content found in uploaded PDFs."
    return "\n".join([d.page_content for d in docs])


## PDF Summarizer tool function
def summarize_document():
    global retriever
    if retriever is None:
        return "Please upload a document first so I can summarize it for you."
    docs = retriever.get_relevant_documents("summary")
    text = "\n".join([d.page_content for d in docs])
    summary_prompt = f"Summarize the following text:\n{text}"
    return llm.predict(summary_prompt) if llm else "LLM not initialized."   ## ye line kahan add krni ha

## Safe calculator tool
def safe_calculator(expr: str):
    allowed = "0123456789+-*/(). %"
    if any(c not in allowed for c in expr):
        return "Expression contains invalid characters."
    try:
        result = eval(expr, {"__builtins__": None}, {})
        return result
    except Exception as e:
        return f"CALCULATOR ERROR: {e}"

## LLM and Agent initialization
if api_key:
    llm = ChatGroq(groq_api_key=api_key, model_name="gemma2-9b-it", temperature=0)  ## smaller model to avoid 503
else:
    llm = None

## Tools setup
search_tool = DuckDuckGoSearchRun()
search_tool_wrapper = Tool(
    name="Web Search",
    func=search_tool.run,
    description="Use for real-time web search..."
)

wiki_api_wrapper = WikipediaAPIWrapper()
wiki_wrapper = WikipediaQueryRun(api_wrapper=wiki_api_wrapper)
wiki_tool = Tool(
    name="Wikipedia",
    func=wiki_wrapper.run,
    description="Use to fetch factual information..."
)

pdf_tool = Tool(
    name="PDF Retriever",
    func=pdf_retriever_tool,
    description="Search and retrieve information from uploaded PDFs."
)

tools = [search_tool_wrapper, wiki_tool, pdf_tool]

tools.append(
    Tool(
        name="PDF Summarizer",
        func=lambda _: summarize_document(),
        description="Summarizes the entire uploaded PDF(s)."
    )
)

## Session-wise chat history dict
if "chathistory" not in st.session_state:
    st.session_state.chathistory = {}

## Function to get session history
def get_history(session_id: str):
    if session_id not in st.session_state.chathistory:
        st.session_state.chathistory[session_id] = ChatMessageHistory()
    return st.session_state.chathistory[session_id]

## Function to build agent with tools, LLM, and memory
def build_agent(session_id: str):
    if llm is None:
        return None
    memory = ConversationBufferMemory(
        memory_key="chat_history", 
        return_messages=True, 
        chat_memory=get_history(session_id)
    )
    agent = initialize_agent(
        tools,
        llm,
        agent_type=AgentType.CONVERSATIONAL_REACT_DESCRIPTION,
        memory=memory,
        verbose=True,
        handle_parsing_errors=True
    )
    return agent

## PDF upload at top of the page
st.subheader("Upload PDF(s) first")
uploaded_files = st.file_uploader("Upload PDF(s)", type=["pdf"], accept_multiple_files=True)
all_docs = []

## Chat session ID and input
st.subheader("Chat")
col1, col2 = st.columns([3,1])
with col2:
    session_id = st.text_input("Session_ID", value="default_session")
with col1:
    user_input = st.chat_input("Ask anything about uploaded PDFs or general knowledge...")

## If PDF uploaded, create retriever + rebuild agent
if uploaded_files:
    with st.spinner("Loading PDFs and splitting into chunks..."):
        for pdf in uploaded_files:
            with tempfile.NamedTemporaryFile(delete=False, suffix=".pdf") as tmp:
                tmp.write(pdf.getvalue())
                tmp_path = tmp.name
            loader = PyPDFLoader(tmp_path)
            docs = loader.load()
            all_docs.extend(docs)

    ## Text splitting into chunks
    text_splitter = RecursiveCharacterTextSplitter(
        chunk_size=1000,
        chunk_overlap=150
    )
    splits = text_splitter.split_documents(all_docs)

    ## Vector store creation
    vectorstore = create_vectorstore_from_docs(splits)
    retriever = vectorstore.as_retriever(search_kwargs={"k": 4})

    ## Clear cached agent and rebuild after PDF upload
    
    agent = build_agent(session_id)

## Initial agent build for general queries
agent = build_agent(session_id) if api_key else None

## Agent run with user input
if user_input:
    if agent is None:
        st.error("Agent could not be created...")
    else:
        history = get_history(session_id)
        history.add_user_message(user_input)
        system_instruction = """
You are a helpful assistant with access to the following tools:
- PDF Retriever: Use this to search uploaded PDF content and answer from it.
- Web Search: For real-time internet queries.
- Wikipedia: For factual encyclopedia-like answers.

When a question is related to the uploaded PDFs, ALWAYS use PDF Retriever first, pass the user question to it, then summarize the returned chunks.
"""
        prompt_for_agent = f"System: {system_instruction}\nUser: {user_input}"
        with st.spinner("Agent reasoning and tool usage..."):
            try:
                agent_response = agent.run(prompt_for_agent)
            except Exception as e:
                agent_response = f"Agent error: {e}"
        history.add_ai_message(agent_response)
        st.chat_message("user").write(user_input)
        st.chat_message("assistant").write(agent_response)

## History viewer
with st.expander("Full chat history (session)"):
    sid = st.text_input("Inspect session ID", value=session_id)
    h = get_history(sid)
    for msg in h.messages:
        role = getattr(msg, "role", msg.type)
        st.write(f"{role.title()}: {msg.content}")

## Tool sandbox
with st.expander("Tool sandbox (direct tool calls)"):
    sample_q = st.text_input("Direct tool query", value="Eiffel Tower location")
    tool_choice = st.selectbox("Tool", options=[t.name for t in tools])
    if st.button("Run Tool"):
        for t in tools:
            if t.name == tool_choice:
                try:
                    out = t.func(sample_q)
                except Exception as e:
                    out = f"Tool call error: {e}"
                st.code(out)
