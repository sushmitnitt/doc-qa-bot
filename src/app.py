import streamlit as st
from answer import answer

st.title("Document QA Bot")
q = st.text_input("Ask a question about your documents")
if q:
    with st.spinner("Thinking..."):
        text, hits = answer(q)
    st.write(text)
    st.subheader("Sources")
    for h in hits:
        with st.expander(f"{h['file']}, page {h['page']}"):
            st.write(h["text"])