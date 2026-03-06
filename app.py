import os
from dotenv import load_dotenv
from langchain_community.document_loaders import PyPDFLoader, DirectoryLoader
from langchain_text_splitters import RecursiveCharacterTextSplitter
from langchain_chroma import Chroma
from langchain_core.prompts import ChatPromptTemplate
from langchain_google_genai import ChatGoogleGenerativeAI,GoogleGenerativeAIEmbeddings


load_dotenv()

def resume_run_rag():
    print("1..loading files")
    loader= DirectoryLoader('data', glob="*.pdf", loader_cls=PyPDFLoader)
    docs=loader.load()

    if not docs:
        print("There are no docs in the path")
        return
    print("2...Splitting into chunks")

    text_splitter= RecursiveCharacterTextSplitter(chunk_size=1000,chunk_overlap=500)
    chunks=text_splitter.split_documents(docs)

    print(f"3...Creating Db from {len(chunks)} chunks" )

    embeddings=GoogleGenerativeAIEmbeddings(model="models/gemini-embedding-001")
    vector_db=Chroma.from_documents(
        documents=chunks,
        embedding=embeddings,
        persist_directory="chroma_db"
    )

    print("4...Asking the AI")
    query="From the resume, what role suits to apply for job in specific like java developer or .net develoepr or full stack developer"

    relevant_docs= vector_db.similarity_search(query,k=2)
    context= "\n\n".join([ d.page_content for d in relevant_docs ])

    # Create the prompt using the core template
    prompt = ChatPromptTemplate.from_template("""
    Answer the question based ONLY on the following context:
    {context}
    
    Question: {question}
    """)

    llm=ChatGoogleGenerativeAI(model="gemini-2.5-flash")
    chain=  prompt| llm
    response= chain.invoke({"context": context, "question": query})

    print(response.content)


if __name__== "__main__":
    resume_run_rag()