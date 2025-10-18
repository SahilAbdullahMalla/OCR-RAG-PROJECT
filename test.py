import streamlit as st
from PIL import Image
from transformers import LayoutLMv3Processor, LayoutLMv3ForTokenClassification
from langchain.chains import RetrievalQA
from langchain_community.vectorstores import Chroma
from langchain_community.embeddings import HuggingFaceEmbeddings
from langchain_community.llms import HuggingFacePipeline
from transformers import AutoModelForCausalLM, AutoTokenizer, pipeline
from dotenv import load_dotenv
import os
import torch
import pytesseract

# -----------------------
# Set Tesseract path (Windows)
# -----------------------
pytesseract.pytesseract.tesseract_cmd = r"C:\Program Files\Tesseract-OCR\tesseract.exe"

# Load environment variables
load_dotenv()
hf_token = os.getenv("HUGGINGFACEHUB_ACCESS_TOKEN")
if not hf_token:
    raise ValueError("HUGGINGFACEHUB_ACCESS_TOKEN not found in .env file")

# -----------------------
# LayoutLMv3 for OCR
# -----------------------
processor = LayoutLMv3Processor.from_pretrained(
    "microsoft/layoutlmv3-base", token=hf_token
)
model = LayoutLMv3ForTokenClassification.from_pretrained(
    "microsoft/layoutlmv3-base", token=hf_token
)

# -----------------------
# Embeddings + Vector DB
# -----------------------
embedding_model = HuggingFaceEmbeddings(model_name="sentence-transformers/all-MiniLM-L6-v2")
vector_db = Chroma(persist_directory='chroma_db', embedding_function=embedding_model)

# -----------------------
# CPU-compatible LLM
# -----------------------
model_name = "TinyLlama/TinyLlama-1.1B-Chat-v1.0"
tokenizer = AutoTokenizer.from_pretrained(model_name, token=hf_token)
hf_model = AutoModelForCausalLM.from_pretrained(
    model_name,
    device_map="cpu",
    torch_dtype=torch.float32,
    token=hf_token
)
pipe = pipeline(
    "text-generation",
    model=hf_model,
    tokenizer=tokenizer,
    max_length=1024,
    temperature=0.7
)
llm = HuggingFacePipeline(pipeline=pipe)

# -----------------------
# Streamlit UI
# -----------------------
st.title("Free Vision RAG: OCR + Fast LLM")

uploaded_file = st.file_uploader('Upload scanned image', type=['png','jpg','jpeg'])
question = st.text_input("Ask a question about the document")

if uploaded_file:
    image = Image.open(uploaded_file).convert("RGB")
    st.image(image, caption="Uploaded Image", use_column_width=True)

    # -----------------------
    # OCR / LayoutLMv3
    # -----------------------
    encoding = processor(image, return_tensors='pt')
    outputs = model(**encoding)

    # Extract text using pytesseract (reliable on Windows)
    extracted_text = pytesseract.image_to_string(image)

    st.subheader("Extracted Text:")
    st.write(extracted_text)

    # -----------------------
    # Store in Vector DB
    # -----------------------
    vector_db.add_texts([extracted_text])

    # -----------------------
    # Setup Retriever & QA
    # -----------------------
    retriever = vector_db.as_retriever()
    qa_chain = RetrievalQA.from_chain_type(
        llm=llm,
        retriever=retriever,
        chain_type='stuff'
    )

    if question.strip():
        with st.spinner("Generating answer..."):
            answer = qa_chain.run(question)
            st.subheader("Answer")
            st.write(answer)