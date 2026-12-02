
import streamlit as st
import os

from src.ingest import process_uploaded_pdf
from src.retrieval import create_rag_chain

st.set_page_config(
    page_title="AI Document Q&A",
    page_icon="📄",
    layout="wide"
)

st.title("📄 AI Document Q&A Chatbot")

st.write(
    "Upload your PDF and ask questions about its content."
)


# Initialize session state
if "messages" not in st.session_state:
    st.session_state.messages = []

if "document_uploaded" not in st.session_state:
    st.session_state.document_uploaded = False


# PDF upload
uploaded_file = st.file_uploader(
    "Upload your PDF",
    type=["pdf"]
)


if uploaded_file is not None:

    if st.button("Process PDF"):

        os.makedirs("data", exist_ok=True)

        file_path = os.path.join(
            "data",
            uploaded_file.name
        )

        with open(file_path, "wb") as file:
            file.write(uploaded_file.getbuffer())

        with st.spinner("Processing PDF..."):

            process_uploaded_pdf(file_path)

        st.session_state.document_uploaded = True

        st.success("PDF processed successfully!")


# Chat interface
st.divider()

st.subheader("Ask Questions")


# Display previous messages
for message in st.session_state.messages:

    with st.chat_message(message["role"]):

        st.markdown(message["content"])


# Question input
question = st.chat_input(
    "Ask something about your document..."
)


if question:

    if not st.session_state.document_uploaded:

        st.warning("Please upload and process a PDF first.")

    else:

        st.session_state.messages.append({
            "role": "user",
            "content": question
        })

        with st.chat_message("user"):
            st.markdown(question)

        with st.chat_message("assistant"):

            with st.spinner("Thinking..."):

                rag_chain = create_rag_chain()

                result = rag_chain.invoke(question)

                answer = result["answer"]

                st.markdown(answer)

                st.markdown("### Sources")

                for source in result["sources"]:

                    st.write(
                        f"- {source['source']} "
                        f"(Page {source['page']})"
                    )

        st.session_state.messages.append({
            "role": "assistant",
            "content": answer
        })
