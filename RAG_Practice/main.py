import os
import datetime
from dotenv import load_dotenv

# 1. Load Environment Variables
load_dotenv()

from langchain_google_genai import ChatGoogleGenerativeAI
from langchain_huggingface import HuggingFaceEmbeddings
from langchain_community.document_loaders import PyPDFLoader
from langchain_text_splitters import RecursiveCharacterTextSplitter
from langchain_chroma import Chroma
from langchain_core.prompts import ChatPromptTemplate
from langchain_core.runnables import RunnablePassthrough
from langchain_core.output_parsers import StrOutputParser

# --- CONFIGURATION ---
DOC_PATH = "pdfs/spring-2024-off-campus-schedule.pdf"
# Set your default location here (or change it while chatting)
DEFAULT_LOCATION = "Hunter Hall" 

# --- STEP 1: LOAD & SPLIT DATA ---
# (We use the same loading logic as before)
print(f"Loading {DOC_PATH}...")
loader = PyPDFLoader(DOC_PATH)
docs = loader.load()

text_splitter = RecursiveCharacterTextSplitter(chunk_size=1500, chunk_overlap=300)
splits = text_splitter.split_documents(docs)

# --- STEP 2: INDEXING ---
print("Generating embeddings locally...")
embeddings = HuggingFaceEmbeddings(model_name="all-MiniLM-L6-v2")
vectorstore = Chroma.from_documents(documents=splits, embedding=embeddings)
retriever = vectorstore.as_retriever()

# --- STEP 3: CONTEXT-AWARE PROMPT ---
template = """
You are a helpful UHCL Shuttle Assistant. 
Use the following pieces of retrieved context to answer the question.

CONTEXT VARIABLES:
- Current Time: {current_time}
- User's Current Location: {user_location}

INSTRUCTIONS:
1. Look at the schedule in the context below.
2. Find the rows/columns relevant to the '{user_location}'.
3. Compare the scheduled times against the 'Current Time'.
4. Identify the *next* available shuttle time that is strictly *after* the current time.
5. If no more shuttles are running today, say so.

CONTEXT:
{context}

USER QUESTION: {question}

ANSWER:
"""

prompt = ChatPromptTemplate.from_template(template)
llm = ChatGoogleGenerativeAI(model="gemini-3-flash-preview", temperature=0)

def format_docs(docs):
    return "\n\n".join(doc.page_content for doc in docs)

# --- CORRECTED CHAIN DEFINITION ---
rag_chain = (
    RunnablePassthrough.assign(
        # CHANGED: .get_relevant_documents(...) -> .invoke(...)
        context=(lambda x: format_docs(retriever.invoke(x["question"])))
    )
    | prompt
    | llm
    | StrOutputParser()
)
# --- STEP 4: INTERACTIVE LOOP WITH TIME ---
print(f"\n✅ Shuttle AI Ready! (Default Location: {DEFAULT_LOCATION})")
print("Type 'loc: [New Location]' to change location. Type 'exit' to quit.\n")

# Store location in a variable so you can change it during the chat
current_user_location = DEFAULT_LOCATION

while True:
    query = input(f"({current_user_location}) Your Question: ")
    
    if query.lower() in ["exit", "quit", "q"]:
        break
    
    # Feature: Allow user to change location on the fly
    if query.lower().startswith("loc:"):
        current_user_location = query.split(":")[1].strip()
        print(f"📍 Location updated to: {current_user_location}")
        continue

    # Get dynamic time for every single question
    now = datetime.datetime.now()
    current_time_str = now.strftime("%I:%M %p") # e.g., "11:45 AM"
    
    # Print context for debugging (optional)
    # print(f"[System] Context - Time: {current_time_str} | Loc: {current_user_location}")

    try:
        # We pass a dictionary with all 3 variables the prompt needs
        response = rag_chain.invoke({
            "question": query,
            "current_time": current_time_str,
            "user_location": current_user_location
        })
        print(f"🤖 Answer: {response}")
    except Exception as e:
        print(f"❌ Error: {e}")