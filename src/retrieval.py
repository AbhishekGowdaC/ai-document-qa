
from langchain_chroma import Chroma
from langchain_openai import OpenAIEmbeddings, ChatOpenAI

from langchain_core.prompts import ChatPromptTemplate
from langchain_core.output_parsers import StrOutputParser
from langchain_core.runnables import RunnableLambda


def create_retriever():

    embeddings = OpenAIEmbeddings(
        model="text-embedding-3-small"
    )

    vector_store = Chroma(
        collection_name="document_qa",
        embedding_function=embeddings,
        persist_directory="./chroma_db"
    )

    retriever = vector_store.as_retriever(
        search_type="similarity",
        search_kwargs={"k": 3}
    )

    return retriever


def format_docs(docs):

    return "\n\n".join(
        doc.page_content for doc in docs
    )


# Extract source filename and page number
def format_sources(docs):

    sources = []
    seen = set()

    for doc in docs:

        source = doc.metadata.get(
            "source", "Unknown source"
        )

        page = doc.metadata.get("page")

        # Convert zero-based page index to page number
        if isinstance(page, int):
            page = page + 1

        key = (source, page)

        if key not in seen:

            seen.add(key)

            sources.append({
                "source": source,
                "page": page
            })

    return sources


def create_rag_chain():

    retriever = create_retriever()

    model = ChatOpenAI(
        model="gpt-4.1-mini",
        temperature=0
    )

    prompt = ChatPromptTemplate.from_template("""
    Answer the question using only the provided context.

    If the answer is not available in the context,
    say: I don't know based on the uploaded document.

    Context:
    {context}

    Question:
    {question}

    Answer:
    """)

    # Retrieve documents and preserve their metadata
    def retrieve_and_prepare(question):

        docs = retriever.invoke(question)

        return {
            "question": question,
            "context": format_docs(docs),
            "source_documents": docs
        }

    # Generate answer and return source information
    rag_chain = (
        RunnableLambda(retrieve_and_prepare)
        | {
            "answer": (
                RunnableLambda(
                    lambda x: {
                        "question": x["question"],
                        "context": x["context"]
                    }
                )
                | prompt
                | model
                | StrOutputParser()
            ),

            "sources": RunnableLambda(
                lambda x: format_sources(
                    x["source_documents"]
                )
            )
        }
    )

    return rag_chain


if __name__ == "__main__":

    rag_chain = create_rag_chain()

    question = "What is leave policy?"

    result = rag_chain.invoke(question)

    print("\nQuestion:", question)

    print("\nAnswer:")
    print(result["answer"])

    print("\nSources:")

    for source in result["sources"]:

        print(
            f"- {source['source']} "
            f"(Page {source['page']})"
        )
