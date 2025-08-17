from fastapi import FastAPI
from dotenv import load_dotenv
import os
import cohere
from pydantic import BaseModel

# LangChain + Cohere + Chroma
from langchain_cohere import CohereEmbeddings, ChatCohere
from langchain_community.vectorstores import Chroma
from langchain.text_splitter import RecursiveCharacterTextSplitter
from langchain_community.document_loaders import PyPDFLoader
from langchain.chains import RetrievalQA

load_dotenv()

app = FastAPI()

COHERE_API_KEY = os.getenv("COHERE_API_KEY")
co = cohere.Client(COHERE_API_KEY)

embeddings = CohereEmbeddings(
    model="embed-english-light-v3.0", cohere_api_key=COHERE_API_KEY
)

docs = []
topics_folder = "Topics"
for file in os.listdir(topics_folder):
    if file.endswith(".pdf"):
        loader = PyPDFLoader(os.path.join(topics_folder, file))
        docs.extend(loader.load())

splitter = RecursiveCharacterTextSplitter(chunk_size=500, chunk_overlap=100)
split_docs = splitter.split_documents(docs)

vectorstore = Chroma.from_documents(
    split_docs, embeddings, persist_directory="./chroma_db"
)

llm = ChatCohere(model="command-r-plus", cohere_api_key=COHERE_API_KEY)
qa_chain = RetrievalQA.from_chain_type(
    llm=llm, retriever=vectorstore.as_retriever(), return_source_documents=True
)


conversation_history = {}


class Query(BaseModel):
    userid: str
    message: str


@app.post("/chat/")
def chat(query: Query):
    if query.userid not in conversation_history:
        conversation_history[query.userid] = []

    result = qa_chain(query.message)
    conversation_history[query.userid].append(
        {"role": "USER", "message": query.message}
    )
    conversation_history[query.userid].append(
        {"role": "CHATBOT", "message": result["result"]}
    )
    sources = [
        doc.metadata.get("source", "Unknown") for doc in result["source_documents"]
    ]
    return {
        "user": query.userid,
        "reply": result["result"],
        "sources": sources,
        "history": conversation_history[query.userid],
    }


if __name__ == "__main__":
    test = co.chat(model="command-r-plus", message="")
    print(test.text)
