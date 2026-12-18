import os
from dotenv import load_dotenv
from langchain_google_genai import ChatGoogleGenerativeAI
import logging
from src.prompts import PROMPT
from src.retriever import retrieve_documents

load_dotenv()
logging.basicConfig(
    level=logging.ERROR,
    format="%(asctime)s - %(levelname)s - %(message)s"
)

llm = ChatGoogleGenerativeAI(
    model="gemini-3.5-flash-lite",
    google_api_key=os.getenv("GOOGLE_API_KEY"),
    temperature=0.3,
)


# Generate Answer
def generate_answer(question: str, docs, chat_history: list = None):
    if not docs:
        return "I couldn't find enough information in my dental knowledge base."

    context = "\n\n------------------\n\n".join(
        doc.page_content.strip()
        for doc in docs[:4]
        if doc.page_content.strip()
    )

    if not context:
        return "I couldn't find relevant information in my dental knowledge base."

    formatted_question = question
    if chat_history:
        history_summary = []
        for msg in chat_history[-3:]:  # include last 3 turns
            q = msg.get("question", "")
            a = msg.get("answer", "")
            if isinstance(a, dict):
                a = a.get("recommendation") or str(a)
            if q or a:
                history_summary.append(f"User: {q}\nAssistant: {a}")
        if history_summary:
            formatted_question = f"Previous Conversation Context:\n" + "\n".join(history_summary) + f"\n\nCurrent User Question:\n{question}"

    prompt = PROMPT.format(
        context=context,
        question=formatted_question,
    )
   
    try:
        response = llm.invoke(prompt)

        content = response.content

        if isinstance(content, list):
            answer = ""
            for block in content:
                if isinstance(block, dict):
                    if block.get("type") == "text":
                        answer += block.get("text", "")
                else:
                    answer += getattr(block, "text", "")
        else:
            answer = str(content)

        return answer.strip() if answer else "I couldn't generate a response."

    except Exception:
        logging.exception("Error generating answer")
        return "Sorry, I couldn't generate an answer right now."


# Main Function
def get_answer(question: str, filter_dict: dict = None, chat_history: list = None):
    docs = retrieve_documents(question, filter_dict=filter_dict)
    answer = generate_answer(question, docs, chat_history=chat_history)
    return {
        "answer": answer,
        "docs": docs
    }
