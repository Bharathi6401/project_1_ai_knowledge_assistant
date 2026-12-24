
from pathlib import Path
from pypdf import PdfReader
from langchain_core.documents import Document
from langchain_text_splitters import RecursiveCharacterTextSplitter


def load_document(file_path,user_id):
    file_path = Path(file_path)

    documents = []

    if file_path.suffix.lower() == ".pdf":
        reader = PdfReader(file_path)

        for page_number, page in enumerate(reader.pages):
            text = page.extract_text() or ""

            documents.append(
                Document(
                    page_content=text,
                    metadata={
                        "source": str(file_path),
                        "page": page_number,
                        "user_id":user_id
                    }
                )
            )

    elif file_path.suffix.lower() == ".txt":
        text = file_path.read_text(encoding="utf-8")

        documents.append(
            Document(
                page_content=text,
                metadata={
                    "source": str(file_path),
                    "user_id":user_id
                }
            )
        )

    else:
        raise ValueError("Unsupported file format")

    return documents

if __name__ == "__main__":

    pdf_documents = load_document(
        "documents/company_policy.pdf",
        user_id="user_a"
    )

    txt_documents = load_document(
        "documents/employee_faq.txt",
        user_id="user_b"
    )
    all_documents = pdf_documents + txt_documents
    text_splitter=RecursiveCharacterTextSplitter(chunk_size=200,chunk_overlap=30)
    chunks=text_splitter.split_documents(all_documents)

    print("Total documents loaded:", len(all_documents))
    print("Toal chunks:",len(chunks))

    for index, chunk in enumerate(chunks):
        chunk.metadata["chunk_index"] = index

        print(f"\n--- Chunk {index + 1} ---")
        print("Content:", chunk.page_content)
        print("Length:", len(chunk.page_content))
        print("Chunk ID:", index)
        print("Source:", chunk.metadata["source"])
        print("Metadata:", chunk.metadata)
# from pathlib import Path
# from pypdf import PdfReader
# from langchain_core.documents import Document

# file_path = Path("documents/company_policy.pdf")

# reader = PdfReader(file_path)

# documents = []

# for page_number, page in enumerate(reader.pages):
#     text = page.extract_text() or ""

#     document = Document(
#         page_content=text,
#         metadata={
#             "source": str(file_path),
#             "page": page_number,
#             "page_label": str(page_number + 1),
#             "total_pages": len(reader.pages)
#         }
#     )

#     documents.append(document)

# print(f"Total documents loaded: {len(documents)}")

# for document in documents:
#     print("\nPage:", document.metadata["page_label"])
#     print("Content:", document.page_content)
#     print("Metadata:", document.metadata)



# from langchain_community.document_loaders import PyPDFLoader
# file_path='documents/company_policy.pdf'
# loader=PyPDFLoader(file_path)
# documents=loader.load()
# print(documents)