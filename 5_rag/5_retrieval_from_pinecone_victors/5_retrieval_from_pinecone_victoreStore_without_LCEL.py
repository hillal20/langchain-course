import os

from dotenv import load_dotenv
from langchain_core.prompts import ChatPromptTemplate
from langchain_core.messages import HumanMessage
from langchain_openai import ChatOpenAI, OpenAIEmbeddings
from langchain_pinecone import PineconeVectorStore
from pinecone import Pinecone, ServerlessSpec

load_dotenv()

print("Initializing components...")

# 1. Initialize the Pinecone Client
pc = Pinecone(api_key=os.environ["PINECONE_API_KEY"])
index_name = os.environ["INDEX_NAME"]


# 4. Initialize the LangChain VectorStore
index = pc.Index(index_name)
embeddings = OpenAIEmbeddings(model="text-embedding-3-small")
vector_store = PineconeVectorStore(index=index, embedding=embeddings)
vector_store_retriever = vector_store.as_retriever(search_kwargs={"k": 3})

llm = ChatOpenAI(model="gpt-5", temperature=0)

prompt_template = ChatPromptTemplate.from_template(
    """Answer the question based only on the following context:

{context}

Question: {question}

Provide a detailed answer:"""
)


def format_docs(docs):
    """Format retrieved documents into a single string."""
    return "\n\n".join(doc.page_content for doc in docs)


# =============================================================================================================================================
# lcel: means langchain expression language , so this function is not using langchain expression language,  it is a simple function approach
# =============================================================================================================================================
def retrieval_chain_without_lcel(query: str):
    """
    Simple retrieval chain without LCEL.
    Manually retrieves documents, formats them, and generates a response.

    Limitations:
    - Manual step-by-step execution
    - No built-in streaming support
    - No async support without additional code
    - Harder to compose with other chains
    - More verbose and error-prone
    """

    # Retrieve relevant documents
    docs = vector_store_retriever.invoke(query)

    context = format_docs(docs=docs)

    #  Format the prompt with context and question
    messages = prompt_template.format_messages(context=context, question=query)

    # Invoke LLM with the formatted messages
    response = llm.invoke(messages)

    # Return the content
    return response.content


if __name__ == "__main__":
    print("Retrieving...")

    # Query
    query = "What is Pinecone in machine learning?"

    # ====================================================================
    # Option 0: Raw invocation without RAG
    # ====================================================================
    print("\n" + "=" * 70)
    print("IMPLEMENTATION 0: Raw LLM Invocation (No RAG)")
    print("=" * 70)
    result_raw = llm.invoke([HumanMessage(content=query)])
    print("\nAnswer:")
    print(result_raw.content)

    # ====================================================================
    # Option 1: Use implementation WITHOUT LCEL
    # ====================================================================
    print("\n" + "=" * 70)
    print("IMPLEMENTATION 1: Without LCEL")
    print("=" * 70)
    result_without_lcel = retrieval_chain_without_lcel(query)
    print("\nAnswer:")
    print(result_without_lcel)
