from langchain_community.document_loaders import PyPDFLoader
file_path='documents/company_policy.pdf'
loader=PyPDFLoader(file_path)
documents=loader.load()
print(documents)