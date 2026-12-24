

import os
from dotenv import load_dotenv
from langchain_google_genai import GoogleGenerativeAIEmbeddings
from langchain_chroma import Chroma
from document_loader import load_document
from langchain_text_splitters import RecursiveCharacterTextSplitter

load_dotenv()

api_key = os.getenv("GEMINI_API_KEY")
MODEL = "gemini-embedding-001"

if not api_key:
    raise ValueError("Cannot get the API key. Check the .env file.")

embeddings = GoogleGenerativeAIEmbeddings(
    api_key=api_key,
    model=MODEL
)


def create_vector_store():
    # Load documents
    pdf_documents = load_document(
        "documents/company_policy.pdf",
        user_id="user_a"
    )

    txt_documents = load_document(
        "documents/employee_faq.txt",
        user_id="user_b"
    )

    all_documents = pdf_documents + txt_documents

    # Split documents
    text_splitter = RecursiveCharacterTextSplitter(
        chunk_size=200,
        chunk_overlap=30
    )

    chunks = text_splitter.split_documents(all_documents)

    print("Total documents:", len(all_documents))
    print("Total chunks:", len(chunks))

    # Create and store embeddings
    vector_store = Chroma.from_documents(
        documents=chunks,
        embedding=embeddings,
        collection_name="ai_knowledge_assistant_users",
        persist_directory="vector_store"
    )

    print("Total vectors stored:", vector_store._collection.count())

    return vector_store


def load_vector_store():
    vector_store = Chroma(
        collection_name="ai_knowledge_assistant_users",
        embedding_function=embeddings,
        persist_directory="vector_store"
    )

    return vector_store

if __name__ == "__main__":

    # Delete only the new user-specific collection
    vector_store = load_vector_store()
    vector_store.delete_collection()

    print("Old user-specific collection deleted.")

    # Recreate it with the 9 correctly tagged chunks
    vector_store = create_vector_store()

    print(
        "Final vector count:",
        vector_store._collection.count()
    )
# if __name__ == "__main__":

#     vector_store = create_vector_store()

#     print(
#         "Total vectors stored:",
#         vector_store._collection.count()
#     )

#     # results = vector_store.similarity_search_with_score(
#     # query="How many days can employees work from home?",
#     # k=3
# # )



#     # for doc, score in results:
#     #     print("Content:", doc.page_content)
#     #     print("Distance:", score)
    # threshold = 0.60
    # for doc, score  in results:
    #     print("\nRetrieved Answer Context:", doc.page_content)
    #     print("Source:", doc.metadata["source"])
    #     print("Page:", doc.metadata["page"])
    #     print("Score:",score)
        
# import os
# from dotenv import load_dotenv
# from langchain_google_genai import GoogleGenerativeAIEmbeddings
# from langchain_chroma import Chroma
# from document_loader import load_document
# from langchain_text_splitters import RecursiveCharacterTextSplitter
# load_dotenv()

# api_key = os.getenv("GEMINI_API_KEY")
# MODEL="gemini-embedding-001"

# if not api_key:
#     raise ValueError("Cannot get the api key check env file")

# embeddings=GoogleGenerativeAIEmbeddings(api_key=api_key,model=MODEL)

# pdf_documents=load_document('documents/company_policy.pdf')
# txt_documents=load_document('documents/employee_faq.txt')
# all_documents=pdf_documents + txt_documents

# text_splitter=RecursiveCharacterTextSplitter(chunk_size=200, chunk_overlap=30)

# chunks=text_splitter.split_documents(all_documents)

# print("Total documents:", len(all_documents))
# print("Total chunks:", len(chunks))

# # vector_store=Chroma.from_documents(
# #     documents=chunks,
# #     embedding=embeddings,
# #     collection_name="ai_knowledge_assistant",
# #     persist_directory="vector_store"
# # )
# def load_vector_store():
#     vector_store = Chroma(
#         collection_name="ai_knowledge_assistant",
#         embedding_function=embeddings,
#         persist_directory="vector_store")
#     return vector_store

# vector_store=load_vector_store()

# #   to avoid add embeddings every time the script run"""
# print("Total vectors stored:", vector_store._collection.count())
# results=vector_store.similarity_search(query="How many days can employees work from home?",k=3)
# # print(results)


# for doc in results:
#     print("Retrieved Answer Context:",doc.page_content)
#     print("source:", doc.metadata["source"])
#     print("page:",doc.metadata["page"])
    