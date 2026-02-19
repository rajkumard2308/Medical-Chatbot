from langchain_groq import ChatGroq
from langchain_core.prompts import PromptTemplate
from langchain.chains import create_retrieval_chain
from langchain.chains.combine_documents import create_stuff_documents_chain
from langchain_huggingface import HuggingFaceEmbeddings
from langchain_community.vectorstores import FAISS
import os
from dotenv import load_dotenv

load_dotenv()

# Step 1: Setup LLM (Groq)
llm = ChatGroq(
    groq_api_key=os.environ["GROQ_API_KEY"],
    model_name="llama-3.1-8b-instant",
    temperature=0.5
)

# Step 2: Custom Prompt

CUSTOM_PROMPT_TEMPLATE = """
You are a helpful and knowledgeable medical assistant.

Use ONLY the information provided in the context below to answer the user's question.

If the answer is not present in the context, say:
"I’m sorry, I don’t have enough information to answer that."

Do NOT make up information.
Do NOT provide medical prescriptions.
Keep the answer clear, structured, and easy to understand.

Context:
{context}

Question:
{input}

Answer:
"""

prompt = PromptTemplate(
    template=CUSTOM_PROMPT_TEMPLATE,
    input_variables=["context", "input"]
)

# Load vector database
DB_FAISS_PATH = "vectorstore/db_faiss"

embedding_model = HuggingFaceEmbeddings(
    model_name="sentence-transformers/all-MiniLM-L6-v2"
)

db = FAISS.load_local(
    DB_FAISS_PATH,
    embedding_model,
    allow_dangerous_deserialization=True
)

# Create QA Chain
document_chain = create_stuff_documents_chain(llm, prompt)
retriever = db.as_retriever(search_kwargs={"k": 3})
qa_chain = create_retrieval_chain(retriever, document_chain)

# Invoke
user_query = input("Write Query Here : ")
response = qa_chain.invoke({"input": user_query})

print("\nAnswer:\n")
print("Resullt: ", response["answer"])
print("\nSource Information: ")
for doc in response["context"]:
    print(f"- {doc.metadata} -> {doc.page_content[:200]}...")
