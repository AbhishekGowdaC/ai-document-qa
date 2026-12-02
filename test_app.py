import streamlit as st

st.set_page_config(page_title="Streamlit Test")

st.title("Hello! Streamlit is working.")
st.write("My AI Document Q&A application is under development.")

name = st.text_input("Enter your name")

if name:
    st.success(f"Welcome, {name}!")