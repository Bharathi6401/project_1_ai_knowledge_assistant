
import os

from dotenv import load_dotenv
from langchain_groq import ChatGroq
from langchain_core.prompts import ChatPromptTemplate
from langchain_core.runnables import (
    RunnablePassthrough,
    RunnableParallel,
    RunnableLambda
)

from vector_store import load_vector_store


load_dotenv()

SIMILARITY_THRESHOLD = 0.70

FALLBACK_MESSAGE = (
    "I don't have enough relevant information "
    "in the provided documents to answer this question."
)


def retrieve_relevant_documents(query,user_id):
    vector_store = load_vector_store()

    results = vector_store.similarity_search_with_score(
        query=query,
        k=3,
        filter={"user_id":user_id}
    )

    relevant_docs = []

    for doc, score in results:
        if score <= SIMILARITY_THRESHOLD:
            relevant_docs.append(doc)

    return relevant_docs


def create_prompt():
    prompt = ChatPromptTemplate.from_template(
        """
        You are an AI knowledge assistant.

        Answer the question using only the provided context.
        If the answer is unavailable, say:
        I don't have enough information in the provided documents.

        Context:
        {context}

        Question:
        {question}
        """
    )

    return prompt


def create_llm():
    api_key = os.getenv("GROQ_API_KEY")

    if not api_key:
        raise ValueError("GROQ_API_KEY is missing from the .env file")

    llm = ChatGroq(
        model="openai/gpt-oss-20b",
        api_key=api_key,
        temperature=0
    )

    return llm


def format_documents(documents):
    return "\n\n".join(
        doc.page_content for doc in documents
    )


def generate_answer(data):
    if not data["context"]:
        return FALLBACK_MESSAGE

    prompt = create_prompt()
    llm = create_llm()

    chain = prompt | llm

    response = chain.invoke({
        "context": format_documents(data["context"]),
        "question": data["question"]
    })

    return response.content
def create_rag_chain():

    parallel_chain = RunnableParallel(
        {
            "context": RunnableLambda(
                lambda data: retrieve_relevant_documents(
                    data["question"],
                    data["user_id"]
                )
            ),
            "question": lambda data: data["question"]
        }
    )

    rag_chain = (
        parallel_chain
        | RunnablePassthrough.assign(
            answer=RunnableLambda(generate_answer)
        )
    )

    return rag_chain

# def create_rag_chain():

#     parallel_chain = RunnableParallel(
#         {
#             "context": RunnableLambda(
#                 retrieve_relevant_documents
#             ),
#             "question": RunnablePassthrough()
#         }
#     )

#     rag_chain = (
#         parallel_chain
#         | RunnablePassthrough.assign(
#             answer=RunnableLambda(generate_answer)
#         )
#     )

#     return rag_chain


if __name__ == "__main__":

    rag_chain = create_rag_chain()

    question = "Who is the CEO of Google?"

    result = rag_chain.invoke(question)

    print("\nAI Answer:")
    print(result["answer"])

    unique_sources = set()

    for doc in result["context"]:
        source = doc.metadata["source"]
        page = doc.metadata.get("page")

        unique_sources.add((source, page))

    if unique_sources:
        print("\nSources:")

        for source, page in sorted(unique_sources):
            print("Source:", source)

            if page is not None:
                print("Page:", page + 1)
    else:
        print("\nNo relevant sources found.")

# from vector_store import load_vector_store
# from langchain_core.prompts import ChatPromptTemplate
# import os
# from dotenv import load_dotenv
# from langchain_groq import ChatGroq
# from langchain_core.runnables import RunnablePassthrough, RunnableParallel
# SIMILARITY_THRESHOLD = 0.70
# load_dotenv()


# def retrieve_relevant_documents(query):
#     vector_store=load_vector_store()
#     results = vector_store.similarity_search_with_score(
#         query=query,
#         k=3
#     )
#     relevant_docs = []
#     for doc,score in results:
#         if score <= SIMILARITY_THRESHOLD:
#             relevant_docs.append(doc)
#     return relevant_docs


# if __name__ == "__main__":
#     docs = retrieve_relevant_documents(
#     "How many days can employees work from home?"
#     )

#     print("Relevant documents:", len(docs))

# def create_retriever():
#     vector_store=load_vector_store()
#     retriever = vector_store.as_retriever(
#     search_kwargs={"k": 3})

#     return retriever

# def create_prompt():
#     prompt = ChatPromptTemplate.from_template(
#     """
#     You are an AI knowledge assistant.

#     Answer the question using only the provided context.
#     If the answer is not available in the context, say:
#     I don't have enough information in the provided documents.

#     Context:
#     {context}

#     Question:
#     {question}
#     """)
#     return prompt

# def create_llm():
#     api_key=os.getenv("GROQ_API_KEY")
#     if not api_key:
#         raise ValueError ("Check api ket existed or not in env file")
#     llm=ChatGroq(model="openai/gpt-oss-20b",api_key=api_key,
#                  temperature=0)

#     return llm

# # def create_rag_chain():
# #     retriever = create_retriever()
# #     prompt = create_prompt()
# #     llm = create_llm()

# #     chain = (
# #         {
# #             "context": retriever,
# #             "question": RunnablePassthrough()
# #         }
# #         | prompt
# #         | llm
# #     )

# #     return chain


# # if __name__ == "__main__":

# #     rag_chain = create_rag_chain()

# #     response = rag_chain.invoke(
# #         "What is the maternity leave policy?"
# #     )

# #     print("AI Answer:", response.content)
# # if __name__ == "__main__":

# #     retriever = create_retriever()

# #     parallel_chain = RunnableParallel(
# #         {
# #             "context": retriever,
# #             "question": RunnablePassthrough()
# #         }
# #     )

# #     result = parallel_chain.invoke(
# #         "How many days can employees work from home?"
# #     )

# #     print("Original Question:", result["question"])

# #     print("\nRetrieved Documents:")

# #     for doc in result["context"]:
# #         print("Content:", doc.page_content)
# #         print("Source:", doc.metadata["source"])
# #         print("Page:", doc.metadata["page"])
# def create_rag_chain():

#     retriever = create_retriever()
#     prompt = create_prompt()
#     llm = create_llm()

#     parallel_chain = RunnableParallel(
#         {
#             "context": retriever,
#             "question": RunnablePassthrough()
#         }
#     )

#     rag_chain = (
#         parallel_chain
#         | RunnablePassthrough.assign(
#             answer=prompt | llm
#         )
#     )

#     return rag_chain

# if __name__ == "__main__":

#     rag_chain = create_rag_chain()

#     result = rag_chain.invoke(
#         "How many days can employees work from home?"
#     )

#     print("\nAI Answer:")
#     print(result["answer"].content)


#     unique_sources = set()

#     for doc in result["context"]:
#         source = doc.metadata["source"]
#         page = doc.metadata["page"]

#         unique_sources.add((source, page))
#     print("\nSources:")

#     for source, page in unique_sources:
#         print("Source:", source)
#         print("Page:", page+1)