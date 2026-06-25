import streamlit as st
from PyPDF2 import PdfReader
from langchain.chains.question_answering import load_qa_chain
from langchain.text_splitter import RecursiveCharacterTextSplitter
from langchain_openai import OpenAIEmbeddings, ChatOpenAI
from langchain_community.vectorstores import FAISS

# -------------------------------
# 🔑 API Key (Insert yours here)
# -------------------------------
OpenAI_API_KEY = "YOUR_API_KEY_HERE"

# -------------------------------
# 🏷️ App Title
# -------------------------------
st.header("📄 PagePal - Your Study Assistant")

# Sidebar: PDF Upload
with st.sidebar:
    st.title("NoteBot")
    file = st.file_uploader("Upload notes PDF and start asking questions", type="pdf")

# -------------------------------
# 🎨 Styling
# -------------------------------
st.markdown(
    """
    <style>
    .stTextInput>div>div>input {
        text-align: center;
        border-radius: 10px;
        font-size: 16px;
        padding: 10px;
    }
    .suggestion-box {
        border: 1px solid #ccc;
        border-radius: 8px;
        background: #fff;
        width: 50%;
        margin: auto;
        padding: 8px;
    }
    .suggestion-box p {
        margin: 5px 0;
        font-size: 14px;
        color: #444;
    }
    </style>
    """,
    unsafe_allow_html=True
)

# -------------------------------
# 💬 Query Box (Always visible)
# -------------------------------
col1, col2, col3 = st.columns([1, 2, 1])
with col2:
    user_query = st.text_input("Type your query here", "", label_visibility="collapsed")

# Show suggestions if query is empty
if user_query == "":
    st.markdown(
        """
        <div class="suggestion-box">
            <p>➤ What is LangChain?</p>
            <p>➤ Challenges in LLM.. give me an example</p>
            <p>➤ Explain RAG in simple terms</p>
        </div>
        """,
        unsafe_allow_html=True
    )

# -------------------------------
# 📑 Handle PDF Upload
# -------------------------------
if file is not None:
    my_pdf = PdfReader(file)
    text = " "
    for page in my_pdf.pages:
        text += page.extract_text()

    st.write("✅ PDF uploaded successfully!")
    st.write(text[:500] + "...")  # Preview first 500 chars

    # Split into chunks
    splitter = RecursiveCharacterTextSplitter(
        separators=["\n"],
        chunk_size=800,
        chunk_overlap=100,
        length_function=len
    )
    chunks = splitter.split_text(text)

    # Create embeddings & FAISS
    embeddings = OpenAIEmbeddings(api_key=OpenAI_API_KEY)
    vector_store = FAISS.from_texts(chunks, embeddings)

    # -------------------------------
    # 🤖 QA: Run only if query exists
    # -------------------------------
    if user_query:
        matching_chunks = vector_store.similarity_search(user_query, k=3)

        llm = ChatOpenAI(
            api_key=OpenAI_API_KEY,
            max_tokens=300,
            temperature=0,
            model="gpt-3.5-turbo"
        )

        chain = load_qa_chain(llm, chain_type="stuff")
        output = chain.invoke({"question": user_query, "input_documents": matching_chunks})

        st.subheader("Answer")
        st.write(output["output_text"] if "output_text" in output else output)
