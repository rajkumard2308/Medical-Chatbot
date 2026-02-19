import os
import streamlit as st
from dotenv import load_dotenv

from langchain_huggingface import HuggingFaceEmbeddings
from langchain_community.vectorstores import FAISS
from langchain_core.prompts import PromptTemplate
from langchain_groq import ChatGroq
from langchain.chains import create_retrieval_chain
from langchain.chains.combine_documents import create_stuff_documents_chain

# Load environment variables
load_dotenv()

DB_FAISS_PATH = "vectorstore/db_faiss"

# -----------------------------
# Custom Medical Prompt
# -----------------------------
CUSTOM_PROMPT_TEMPLATE = """
You are a helpful and knowledgeable medical assistant.

Use ONLY the information provided in the context below to answer the user's question.

If the answer is not present in the context, say:
"I’m sorry, I don’t have enough information to answer that."

Context:
{context}

Question:
{input}

Answer:
"""

# -----------------------------
# Load Vectorstore (Cached)
# -----------------------------
@st.cache_resource
def load_vectorstore():
    embeddings = HuggingFaceEmbeddings(
        model_name="sentence-transformers/all-MiniLM-L6-v2"
    )

    db = FAISS.load_local(
        DB_FAISS_PATH,
        embeddings,
        allow_dangerous_deserialization=True
    )

    return db


# -----------------------------
# Build RAG Chain (Cached)
# -----------------------------
@st.cache_resource
def build_rag_chain():

    GROQ_API_KEY = os.environ.get("GROQ_API_KEY")

    llm = ChatGroq(
        model_name="llama-3.1-8b-instant",
        temperature=0.3,
        groq_api_key=GROQ_API_KEY,
    )

    prompt_template = PromptTemplate(
        template=CUSTOM_PROMPT_TEMPLATE,
        input_variables=["context", "input"]
    )

    vectorstore = load_vectorstore()
    retriever = vectorstore.as_retriever(search_kwargs={"k": 3})

    document_chain = create_stuff_documents_chain(llm, prompt_template)
    rag_chain = create_retrieval_chain(retriever, document_chain)

    return rag_chain


# -----------------------------
# Streamlit App
# -----------------------------
def main():
    st.set_page_config(page_title="Medical RAG Chatbot", layout="wide")
    st.title("🩺 AI Medical Assistant")

    st.info("⚠️ This chatbot provides informational answers only. It does not provide medical prescriptions.")

    if "messages" not in st.session_state:
        st.session_state.messages = []

    # Display previous chat
    for message in st.session_state.messages:
        with st.chat_message(message["role"]):
            st.markdown(message["content"])

    user_query = st.chat_input("Ask your medical question here...")

    if user_query:
        # Show user message
        with st.chat_message("user"):
            st.markdown(user_query)

        st.session_state.messages.append(
            {"role": "user", "content": user_query}
        )

        try:
            rag_chain = build_rag_chain()

            with st.spinner("Thinking..."):
                response = rag_chain.invoke({"input": user_query})

            answer = response["answer"]

            # Show assistant response
            with st.chat_message("assistant"):
                st.markdown(answer)

            st.session_state.messages.append(
                {"role": "assistant", "content": answer}
            )

            # Show Sources
            if "context" in response:
                with st.expander("📚 Source Information"):
                    for i, doc in enumerate(response["context"]):
                        st.markdown(
                            f"**Source {i+1}:** {doc.metadata}"
                        )
                        st.write(doc.page_content[:300] + "...")

        except Exception as e:
            st.error(f"Error: {str(e)}")


if __name__ == "__main__":
    main()
