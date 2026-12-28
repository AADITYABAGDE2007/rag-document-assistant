import os
import supadata
from langchain_openai import ChatOpenAI
from langchain_huggingface import HuggingFaceEmbeddings
from langchain_text_splitters import RecursiveCharacterTextSplitter
from langchain_core.prompts import PromptTemplate
from langchain_community.vectorstores import FAISS
from langchain_core.runnables import (RunnableParallel, RunnableLambda, RunnablePassthrough)
from langchain_core.output_parsers import StrOutputParser
from dotenv import load_dotenv

load_dotenv()

# 1. indexing

video_id = "Gfr50f6ZBvo"

try:
    client = supadata.Supadata(
    api_key=os.getenv("SUPADATA_API_KEY")
    )

    transcript = client.transcript(
        url=f"https://www.youtube.com/watch?v={video_id}"
    )

except Exception:
    print("No captions available for this video.")
    raise SystemExit


transcript_text = " ".join(chunk.text for chunk in transcript.content)

splitter = RecursiveCharacterTextSplitter(chunk_size=1000, chunk_overlap=200)

chunks = splitter.create_documents([transcript_text])

embeddings = HuggingFaceEmbeddings(model_name="sentence-transformers/all-MiniLM-L6-v2")

vector_store = FAISS.from_documents(chunks, embeddings)


# 2. Retriever

retriever = vector_store.as_retriever(search_type="similarity",search_kwargs={"k": 4})

llm = ChatOpenAI(model="gpt-6-luna")

prompt = PromptTemplate(
    template="""
    You are a helpful assistant.
    Answer ONLY from the provided transcript context.
    If the context is insufficient, just say you don't know.
    Context:{context}
    Question: {question}
    """,
    input_variables=["context", "question"]
)

# 3. augmentation

def format_docs(retrieved_docs):
  context_text = "\n\n".join(doc.page_content for doc in retrieved_docs)
  return context_text


parallel_chain = RunnableParallel({
    'context': retriever | RunnableLambda(format_docs),
    'question': RunnablePassthrough()
})

parallel_chain.invoke('who is Demis')

parser = StrOutputParser()

main_chain = parallel_chain | prompt | llm | parser

main_chain.invoke('Can you summarize the video')
