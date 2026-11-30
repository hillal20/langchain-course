from pinecone import Pinecone, ServerlessSpec
from langchain_pinecone import PineconeVectorStore
from langchain_openai import OpenAIEmbeddings
import os
import asyncio
from dotenv import load_dotenv

# Load environment variables
load_dotenv()


async def main():
    print("Hello from documentation-helper!")

    # 1. Initialize the raw Pinecone client (for admin tasks like creating indexes)
    pc = Pinecone(api_key=os.environ["PINECONE_API_KEY"])
    index_name = "langchain-docs"

    # 2. Create the index if it doesn't exist
    if not pc.has_index(index_name):
        print(f"Creating index '{index_name}'...")
        pc.create_index(
            name=index_name,
            dimension=1536,
            metric="cosine",
            spec=ServerlessSpec(cloud="aws", region="us-east-1"),
        )
    else:
        print(f"Index '{index_name}' already exists.")

    # 3. Describe the index to verify it worked
    print("\nIndex description:")
    index_description = pc.describe_index(index_name)
    print(index_description)

    # 4. Initialize the LangChain VectorStore to perform the search
    print("\nInitializing LangChain VectorStore for search...")
    embeddings = OpenAIEmbeddings(model="text-embedding-3-small")
    vector_store = PineconeVectorStore(index_name=index_name, embedding=embeddings)

    # 5. Make a small test search
    print("\nSearching...")
    search_result = vector_store.similarity_search("what does the agent loop do?")[0]
    print("====> Search result:\n", search_result)


if __name__ == "__main__":
    # main() is async, so we must run it with asyncio.run()
    asyncio.run(main())