"""
chain.py — Build the RAG chain using LangChain LCEL (pipe syntax).
Uses Google Gemini as the LLM backend.
"""

from __future__ import annotations

from typing import List, Tuple

from langchain_core.documents import Document
from langchain_core.messages import AIMessage, HumanMessage
from langchain_core.output_parsers import StrOutputParser
from langchain_core.prompts import ChatPromptTemplate, MessagesPlaceholder
from langchain_google_genai import ChatGoogleGenerativeAI

from config import LLM_MODEL, LLM_TEMPERATURE, MEMORY_WINDOW_SIZE, SYSTEM_PROMPT
from rag.retriever import format_context, retrieve_chunks


def _build_prompt() -> ChatPromptTemplate:
    """Construct the chat prompt template."""
    return ChatPromptTemplate.from_messages(
        [
            ("system", SYSTEM_PROMPT + "\n\nContext:\n{context}"),
            MessagesPlaceholder(variable_name="chat_history"),
            ("human", "{question}"),
        ]
    )


def _trim_history(
    history: List[Tuple[str, str]],
    window: int = MEMORY_WINDOW_SIZE,
) -> list:
    """Convert the last *window* turns into LangChain message objects."""
    trimmed = history[-window:]
    messages = []
    for human, ai in trimmed:
        messages.append(HumanMessage(content=human))
        messages.append(AIMessage(content=ai))
    return messages


def get_rag_response(
    question: str,
    chat_history: List[Tuple[str, str]],
    api_key: str,
) -> Tuple[str, List[Document]]:
    """
    End-to-end RAG call:
      1. Retrieve relevant chunks
      2. Format context
      3. Build LCEL chain and invoke
      4. Return (answer, source_documents)
    """
    # 1 — Retrieve
    source_docs = retrieve_chunks(question, api_key)

    # 2 — Format context
    context_str = format_context(source_docs)

    # 3 — Build LCEL chain
    prompt = _build_prompt()
    llm = ChatGoogleGenerativeAI(
        model=LLM_MODEL,
        temperature=LLM_TEMPERATURE,
        google_api_key=api_key,
    )
    chain = prompt | llm | StrOutputParser()

    # 4 — Invoke
    answer = chain.invoke(
        {
            "context": context_str,
            "chat_history": _trim_history(chat_history),
            "question": question,
        }
    )

    return answer, source_docs
