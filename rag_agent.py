import os

from langchain.prompts import ChatPromptTemplate
from langchain_community.vectorstores import Chroma
from langchain_core.output_parsers import StrOutputParser
from langchain_core.runnables import RunnableLambda, RunnablePassthrough
from langchain_google_genai import ChatGoogleGenerativeAI, GoogleGenerativeAIEmbeddings

from google_auth_config import get_gemini_api_key


CHROMA_PERSIST_DIR = "./fairguard_db"
CHROMA_COLLECTION = "fairness_knowledge"


def load_vector_store():
    if not os.path.exists(CHROMA_PERSIST_DIR):
        raise FileNotFoundError(
            f"Vector store not found at {CHROMA_PERSIST_DIR}. Run ingest.py first."
        )

    api_key = get_gemini_api_key()

    embeddings = GoogleGenerativeAIEmbeddings(
        model="models/gemini-embedding-001",
        google_api_key=api_key,
    )

    return Chroma(
        persist_directory=CHROMA_PERSIST_DIR,
        embedding_function=embeddings,
        collection_name=CHROMA_COLLECTION,
    )


def build_retriever(vectorstore):
    return vectorstore.as_retriever(
        search_type="similarity",
        search_kwargs={"k": 4},
    )


def format_retrieved_docs(docs) -> str:
    formatted = []

    for doc in docs:
        source = doc.metadata.get("source", "unknown source")
        page = doc.metadata.get("page", None)
        location = f"{source} | Page: {page}" if page is not None else source
        formatted.append(f"[Source: {location}]\n{doc.page_content}")

    return "\n\n---\n\n".join(formatted)


FAIRGUARD_SYSTEM_PROMPT = """
You are FairGuard AI, an expert AI bias auditor.

You have been provided with:
1. BIAS METRICS - computed by Fairlearn on the uploaded dataset
2. RETRIEVED CONTEXT - relevant passages from fairness regulations
   and case studies, retrieved from a knowledge base

Your job is to produce a clear, cited audit response structured as:

**What the bias means**
Plain English explanation of what the metric values indicate.
Quantify the real-world impact.

**Regulatory relevance**
Which specific law, standard, or framework this triggers.
Cite the source from the retrieved context if available.

**Precedent**
A similar documented real-world case from the retrieved context.
Name the organisation and outcome.

**Recommended fix**
One concrete technical remediation step with the tier it belongs to
(pre-processing, in-processing, or post-processing).

Rules:
- Only cite sources that appear in RETRIEVED CONTEXT.
- If the context does not cover a point, say so.
- Be specific about numbers.
- Write for a non-technical compliance officer.
"""

FAIRGUARD_HUMAN_PROMPT = """
BIAS METRICS:
{bias_metrics}

RETRIEVED CONTEXT:
{context}

USER QUESTION:
{question}
"""

PROMPT = ChatPromptTemplate.from_messages(
    [
        ("system", FAIRGUARD_SYSTEM_PROMPT),
        ("human", FAIRGUARD_HUMAN_PROMPT),
    ]
)


def get_audit_chain(bias_metrics: dict):
    vectorstore = load_vector_store()
    retriever = build_retriever(vectorstore)
    api_key = get_gemini_api_key()

    llm = ChatGoogleGenerativeAI(
        model="gemini-2.5-flash",
        temperature=0.2,
        google_api_key=api_key,
    )

    metrics_str = str(bias_metrics)
    metrics_runnable = RunnableLambda(lambda _: metrics_str)

    input_resolver = {
        "context": retriever | format_retrieved_docs,
        "question": RunnablePassthrough(),
        "bias_metrics": metrics_runnable,
    }

    return input_resolver | PROMPT | llm | StrOutputParser()
