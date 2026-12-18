import os
import json
import re
from typing import Optional, Dict, Any, List
from google import genai
from dotenv import load_dotenv
from src.rag_chain import (
    get_answer,
    retrieve_documents,
    generate_answer
)
from src.image_processor import analyze_dental_image

load_dotenv()

client = genai.Client(
    api_key=os.getenv("GOOGLE_API_KEY")
)


class AgenticMultimodalRAG:
    """
    Agentic Multimodal Dental AI

    Modes
    -----
    - text_rag
    - image_analysis
    - multimodal
    - clarify

    Returns a consistent dictionary for every request.
    """

    # -------------------------------------------------------
    # ROUTER
    # -------------------------------------------------------

    def _decide_route(self, query: str, has_image: bool) -> Dict[str, str]:

        prompt = f"""
You are a routing agent for a Dental AI Assistant.

Choose ONLY ONE route.

Options:
- text_rag
- image_analysis
- multimodal
- clarify

Rules:
- Text only -> text_rag
- Image only -> image_analysis
- Text + Image -> multimodal
- Unclear -> clarify

Return ONLY valid JSON.

{{
    "route":"",
    "reason":""
}}

User Query:
{query}

Has Image:
{has_image}
"""

        try:

            response = client.models.generate_content(
                model="gemini-3.5-flash-lite",
                contents=prompt
            )

            text = response.text.strip() if response.text else ""
            json_match = re.search(r'\{.*\}', text, re.DOTALL)
            if json_match:
                text = json_match.group(0)

            return json.loads(text)

        except Exception as e:

            return {
                "route": "text_rag",
                "reason": f"Router fallback ({str(e)})"
            }

    # -------------------------------------------------------
    # TEXT RAG
    # -------------------------------------------------------

    def _text_rag(
        self,
        query: str,
        filter_dict: Optional[Dict[str, Any]] = None,
        chat_history: Optional[List[Dict[str, Any]]] = None
    ) -> Dict[str, Any]:

        rag = get_answer(
            question=query,
            filter_dict=filter_dict,
            chat_history=chat_history
        )

        return {
            "answer": rag.get("answer", ""),
            "docs": rag.get("docs", [])
        }

    # -------------------------------------------------------
    # IMAGE ANALYSIS
    # -------------------------------------------------------

    def _image_only(self, image_path: str):

        return analyze_dental_image(image_path)

    # -------------------------------------------------------
    # MULTIMODAL
    # -------------------------------------------------------

    def _multimodal(
        self,
        query: str,
        image_path: str,
        filter_dict: Optional[Dict[str, Any]] = None,
        chat_history: Optional[List[Dict[str, Any]]] = None
    ):
        docs = retrieve_documents(query, filter_dict=filter_dict)
        context = "\n".join(
            doc.page_content
            for doc in docs
        ) if docs else "No relevant dental context found."

        vision = analyze_dental_image(image_path)

        fusion_prompt = f"""
You are an experienced Dental AI Assistant.

Use BOTH:

1. Retrieved Dental Knowledge
2. Vision Analysis

Do NOT provide a definitive diagnosis.

Always use wording such as:
- may indicate
- possible
- could suggest

User Question:
{query}

Retrieved Context:
{context}

Vision Analysis:
{json.dumps(vision, indent=2)}

Provide:

1. Observations
2. Possible Conditions
3. Recommendations
"""
        answer = generate_answer(fusion_prompt, docs, chat_history=chat_history)

        return {
            "answer": answer,
            "docs": docs,
            "vision": vision
        }

    # -------------------------------------------------------
    # MAIN
    # -------------------------------------------------------

    def run(
        self,
        query: Optional[str] = None,
        image_path: Optional[str] = None,
        filter_dict: Optional[Dict[str, Any]] = None,
        chat_history: Optional[List[Dict[str, Any]]] = None
    ) -> Dict[str, Any]:

        query = query or ""

        if not query and not image_path:

            return {
                "mode": "error",
                "result": "Please enter a question or upload an image."
            }

        try:

            decision = self._decide_route(
                query=query,
                has_image=bool(image_path)
            )

            route = decision.get("route", "text_rag")

            print("\n========== ROUTER ==========")
            print(decision)
            print("============================\n")

            # -----------------------
            # TEXT
            # -----------------------

            if route == "text_rag":

                rag = self._text_rag(
                    query=query,
                    filter_dict=filter_dict,
                    chat_history=chat_history
                )

                return {
                    "mode": "text_rag",
                    "decision": decision,
                    "result": rag["answer"],
                    "docs": rag["docs"]
                }

            # -----------------------
            # IMAGE
            # -----------------------

            if route == "image_analysis":

                if not image_path:

                    return {
                        "mode": "error",
                        "result": "Image required but not provided."
                    }

                report = self._image_only(image_path)

                return {
                    "mode": "image_analysis",
                    "decision": decision,
                    "result": report
                }

            # -----------------------
            # MULTIMODAL
            # -----------------------

            if route == "multimodal":

                if not image_path:

                    return {
                        "mode": "error",
                        "result": "Image required for multimodal mode."
                    }

                multi = self._multimodal(
                    query=query,
                    image_path=image_path,
                    filter_dict=filter_dict,
                    chat_history=chat_history
                )

                return {
                    "mode": "multimodal",
                    "decision": decision,
                    "result": multi["answer"],
                    "docs": multi["docs"],
                    "vision": multi["vision"]
                }

            # -----------------------
            # CLARIFY
            # -----------------------

            if route == "clarify":

                return {
                    "mode": "clarify",
                    "decision": decision,
                    "result": (
                        "Please provide a little more detail "
                        "or upload a dental image for analysis."
                    )
                }

            # -----------------------
            # FALLBACK
            # -----------------------

            rag = self._text_rag(
                query=query,
                filter_dict=filter_dict,
                chat_history=chat_history
            )

            return {
                "mode": "fallback",
                "decision": decision,
                "result": rag["answer"],
                "docs": rag["docs"]
            }

        except Exception as e:

            return {
                "mode": "error",
                "result": f"Unexpected Error: {str(e)}"
            }
