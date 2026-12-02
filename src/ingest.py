from langchain_community.document_loaders import PyMuPDFLoader
from langchain_text_splitters import RecursiveCharacterTextSplitter
from langchain_openai import OpenAIEmbeddings
from langchain_chroma import Chroma

def load_pdf(file_path: str):

    loader = PyMuPDFLoader(file_path)

    documents = loader.load()

    return documents

def split_documents(documents):

    splitter = RecursiveCharacterTextSplitter(
        chunk_size = 500,
        chunk_overlap=100,
        separators=["\n\n", "\n", " ", ""]
    )

    chunks = splitter.split_documents(documents)

    return chunks

def generate_embeddings(chunks):
    embeddings_model = OpenAIEmbeddings(
        model="text-embedding-3-small"
    )

    vectors = embeddings_model.embed_documents(
        [chunk.page_content for chunk in chunks]
    )

    return vectors

def store_in_chroma(chunks):

    embeddings = OpenAIEmbeddings(
        model="text-embedding-3-small"
    )

    vector_store = Chroma.from_documents(
        documents=chunks,
        embedding=embeddings,
        collection_name="document_qa",
        persist_directory="./chroma_db"
    )

def load_vector_store():

    embeddings = OpenAIEmbeddings(
        model="text-embedding-3-small"
    )

    vector_store = Chroma(
        collection_name="document_qa",
        embedding_function=embeddings,
        persist_directory="./chroma_db"
    )

    return vector_store


import os

def process_uploaded_pdf(file_path):

    documents = load_pdf(file_path)

    print("Total pages:", len(documents))

    chunks = split_documents(documents)

    print("Total chunks:", len(chunks))

    vector_store = store_in_chroma(chunks)

    print("PDF successfully processed!")

    return vector_store


if __name__ == "__main__":

    file_path = "data/Nimbus_Labs_Handbook_TextOnly.pdf"

    documents = load_pdf(file_path)

    print("Total pages:", len(documents))

    chunks = split_documents(documents)

    print("Total chunks:", len(chunks))

    vector_store = store_in_chroma(chunks)

    print("Documents successfully stored in ChromaDB!")
