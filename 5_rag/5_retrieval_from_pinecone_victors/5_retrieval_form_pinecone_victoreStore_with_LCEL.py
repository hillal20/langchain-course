import os
from langchain_core.output_parsers import StrOutputParser
from langchain_core.runnables import RunnablePassthrough
from operator import itemgetter
from dotenv import load_dotenv
from langchain_core.prompts import ChatPromptTemplate
from langchain_core.messages import HumanMessage
from langchain_openai import ChatOpenAI, OpenAIEmbeddings
from langchain_pinecone import PineconeVectorStore
from pinecone import Pinecone, ServerlessSpec

load_dotenv()

print("Initializing components...")

# 1. Initialize the Pinecone Client , the cloud victor db provider
pc = Pinecone(api_key=os.environ["PINECONE_API_KEY"])
# the unique name for the data that we want to save and index in the vdb
index_name = os.environ["INDEX_NAME"]


# 4. Initialize the LangChain VectorStore
index = pc.Index(index_name)
# declaring how big we need to save the chunks
embeddings = OpenAIEmbeddings(model="text-embedding-3-small")
# getting the store ready to recieve the data
vector_store = PineconeVectorStore(index=index, embedding=embeddings)
# getting the store retriever ready to serve data with 3 levels deep
vector_store_retriever = vector_store.as_retriever(search_kwargs={"k": 3})


llm = ChatOpenAI(model="gpt-5", temperature=0)

# the llm will revive this
prompt_template = ChatPromptTemplate.from_template(
    """Answer the question based only on the following context:

{context}

Question: {question}

Provide a detailed answer:"""
)


# helper function to stringify the documents
def format_docs(docs):
    """Format retrieved documents into a single string."""
    return "\n\n".join(doc.page_content for doc in docs)


# ====================================================================
# IMPLEMENTATION 2: With LCEL (LangChain Expression Language) - BETTER APPROACH
# ====================================================================
def create_retrieval_chain_with_lcel():
    """
    Create a retrieval chain using LCEL (LangChain Expression Language).
    Returns a chain that can be invoked with {"question": "..."}

    Advantages over non-LCEL approach:
    - Declarative and composable: Easy to chain operations with pipe operator (|)
    - Built-in streaming: chain.stream() works out of the box
    - Built-in async: chain.ainvoke() and chain.astream() available
    - Batch processing: chain.batch() for multiple inputs
    - Type safety: Better integration with LangChain's type system
    - Less code: More concise and readable
    - Reusable: Chain can be saved, shared, and composed with other chains
    - Better debugging: LangChain provides better observability tools
    """

    # getting the data from the victor db
    retrieval_data_from_vectoreDB = RunnablePassthrough.assign(
        context=itemgetter("question") | vector_store_retriever | format_docs
    )

    # asking the llm to anwer us based on  the db and form the native data in the llm
    retrieval_chain = (
        retrieval_data_from_vectoreDB | prompt_template | llm | StrOutputParser()
    )
    return retrieval_chain


if __name__ == "__main__":
    print("Retrieving...")

# Query
query = "What is Pinecone in machine learning?"

# ====================================================================
# Option 2: Use implementation WITH LCEL (Better Approach)
# ====================================================================
print("\n" + "=" * 70)
print("IMPLEMENTATION 2: With LCEL - Better Approach")
print("=" * 70)
print("Why LCEL is better:")
print("- More concise and declarative")
print("- Built-in streaming: chain.stream()")
print("- Built-in async: chain.ainvoke()")
print("- Easy to compose with other chains")
print("- Better for production use")
print("=" * 70)

chain_with_lcel = create_retrieval_chain_with_lcel()
result_with_lcel = chain_with_lcel.invoke({"question": query})

print("\n+++++ Answer: +++++++++")
print(result_with_lcel)
