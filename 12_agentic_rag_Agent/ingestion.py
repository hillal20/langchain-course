import os

# Set these BEFORE importing loaders that read them
os.environ["USER_AGENT"] = "Mozilla/5.0"
os.environ["UNSTRUCTURED_DISABLE_NOTICE"] = "1"

from dotenv import load_dotenv
from langchain_text_splitters import RecursiveCharacterTextSplitter
from langchain_community.document_loaders import WebBaseLoader
from langchain_chroma import Chroma
from langchain_openai import OpenAIEmbeddings
from langchain_unstructured import UnstructuredLoader

load_dotenv()

urls = [
    "https://lilianweng.github.io/posts/2023-06-23-agent/",
    "https://lilianweng.github.io/posts/2023-03-15-prompt-engineering/",
    "https://lilianweng.github.io/posts/2023-10-25-adv-attack-llm/",
]

# Flatten the list of lists into a single list of Document objects
docs_list = [
    doc
    for url in urls
    for doc in UnstructuredLoader(
        web_url=url,
        chunking_strategy="basic",
        max_characters=1000000,
    ).load()
]
docs_length = len(docs_list)

print(f"+++++++  Total documents loaded: {docs_length} ++++++++")


text_splitter = RecursiveCharacterTextSplitter.from_tiktoken_encoder(
    chunk_size=250, chunk_overlap=0
)
doc_splits = text_splitter.split_documents(docs_list)

chuncks_lenght = len(doc_splits)
print(chuncks_lenght)


# =======================================================================
# the code below has to run one time only to create the chroma vector db 
# ======================================================================
# vectorstore = Chroma.from_documents(
#     documents=doc_splits,
#     collection_name="rag-chroma",
#     embedding=OpenAIEmbeddings(),
#     persist_directory="./.chroma",
# )

retriever = Chroma(
    collection_name="rag-chroma",
    persist_directory="./.chroma",
    embedding_function=OpenAIEmbeddings(),
).as_retriever()