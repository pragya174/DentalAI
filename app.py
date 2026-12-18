import os
import uuid
from datetime import datetime
import pandas as pd
import streamlit as st
from PIL import Image
from src.agentic_multimodal_chain import AgenticMultimodalRAG
from src.safety import is_safe_query

# ==========================================================
# PAGE CONFIG
# ==========================================================

st.set_page_config(
    page_title="DentalAI",
    page_icon="🦷",
    layout="wide",
)

# ==========================================================
# AGENT
# ==========================================================

agent = AgenticMultimodalRAG()

# ==========================================================
# SESSION STATE
# ==========================================================

def initialize_session():
    defaults = {
        "messages": [],
        "uploaded_image": None,
        "image_path": None,
        "image_processed": False,
        "last_uploaded_file": None,
    }

    for key, value in defaults.items():
        if key not in st.session_state:
            st.session_state[key] = value


initialize_session()

# ==========================================================
# LOAD FAQ DATA
# ==========================================================

def load_data():
    try:
        return pd.read_csv("dataset_new.csv")
    except FileNotFoundError:
        st.error("Knowledge base not found.")
        st.stop()

df = load_data()


# ==========================================================
# SIDEBAR
# ==========================================================

with st.sidebar:

    st.title("🦷 DentalAI")

    st.caption("Multimodal Dental AI Assistant")

    st.divider()

    # ------------------------------------------------------
    # KNOWLEDGE BASE FILTERS
    # ------------------------------------------------------

    st.markdown("### 📚 Filters")

    age_groups = ["All"] + sorted(
        df["Age_Group"].dropna().unique().tolist()
    )

    selected_age = st.selectbox(
        "Age Group",
        age_groups
    )

    categories = ["All"] + sorted(
        df["Category"].dropna().unique().tolist()
    )

    selected_category = st.selectbox(
        "Category",
        categories
    )

    filtered_df = df.copy()

    if selected_age != "All":
        filtered_df = filtered_df[
            filtered_df["Age_Group"] == selected_age
        ]

    if selected_category != "All":
        filtered_df = filtered_df[
            filtered_df["Category"] == selected_category
        ]

    st.divider()

    # ------------------------------------------------------
    # IMAGE UPLOAD
    # ------------------------------------------------------

    st.markdown("### Upload Dental X-ray")

    uploaded_file = st.file_uploader(
        "Choose an image",
        type=["png", "jpg", "jpeg"]
    )

    if uploaded_file:
        if st.session_state.last_uploaded_file != uploaded_file.name:
            os.makedirs("temp", exist_ok=True)
            file_extension = uploaded_file.name.split(".")[-1]
            unique_filename = f"{uuid.uuid4()}.{file_extension}"
            saved_image_path = os.path.join(
                "temp",
                unique_filename
            )

            image = Image.open(uploaded_file).convert("RGB")
            image.save(saved_image_path)

            st.session_state.uploaded_image = image
            st.session_state.image_path = saved_image_path
            st.session_state.last_uploaded_file = uploaded_file.name
            st.session_state.image_processed = False

        if st.session_state.uploaded_image:
            st.image(
                st.session_state.uploaded_image,
                caption="Dental X-ray Preview",
                use_container_width=True
            )
            st.success("Image uploaded successfully.")
    else:
        st.session_state.last_uploaded_file = None
        st.session_state.uploaded_image = None
        st.session_state.image_path = None
        st.session_state.image_processed = False

    st.divider()

    # ------------------------------------------------------
    # CLEAR CHAT
    # ------------------------------------------------------

    if st.button(
        "🗑️ Clear Chat",
        use_container_width=True
    ):

        st.session_state.messages = []
        st.session_state.uploaded_image = None
        st.session_state.image_path = None
        st.session_state.image_processed = False
        st.session_state.last_uploaded_file = None

        st.rerun()

    st.divider()

    # ------------------------------------------------------
    # SESSION INFO
    # ------------------------------------------------------

    st.markdown("### 📊 Session")

    st.markdown(f"**FAQs Loaded:** {len(filtered_df)}")

    st.markdown(f"**Chat Messages:** {len(st.session_state.messages)}")

    if st.session_state.image_path:
        st.markdown("**Image Status:** Uploaded")
    else:
        st.markdown("**Image Status:** No Image")

# ==========================================================
# MAIN PAGE
# ==========================================================

st.title("🦷 DentalAI")

st.markdown("""
##### Your AI Dental Assistant

Ask dental questions, upload dental X-rays, and receive AI-assisted explanations
based on a trusted dental knowledge base.
""")


# ==========================================================
# RESPONSE RENDERERS
# ==========================================================
def render_sources(docs):
    """
    Display retrieved FAQ documents.
    """

    if not docs:
        return

    with st.expander(f"📚 Retrieved Sources ({len(docs)})"):

        for i, doc in enumerate(docs, start=1):

            metadata = doc.metadata

            st.markdown(f"#### 📄 Source {i}")

            st.markdown(
                f"**Category:** {metadata.get('category', 'N/A')}"
            )

            st.markdown(
                f"**Age Group:** {metadata.get('age', 'N/A')}"
            )

            st.markdown(
                f"**Question:** {metadata.get('question', 'N/A')}"
            )

            st.markdown(
                f"**Answer:** {metadata.get('answer', 'N/A')}"
            )

            if i != len(docs):
                st.divider()

# -----------------------------

def render_dental_report(report):
    """
    Display a structured dental image analysis report.
    """

    st.markdown("### 🦷 Dental Image Analysis")

    if report.get("image_type"):
        st.markdown(
            f"**Image Type:** {report['image_type']}"
        )

    if report.get("confidence"):
        st.markdown(
            f"**Confidence:** {report['confidence']}"
        )

    conditions = report.get("possible_conditions", [])

    if conditions:

        st.markdown("### Possible Conditions")

        if isinstance(conditions, list):
            for item in conditions:
                st.markdown(f"- {item}")
        else:
            st.write(conditions)

    findings = report.get("findings", [])

    if findings:

        st.markdown("### Possible Findings")

        if isinstance(findings, list):
            for item in findings:
                st.markdown(f"- {item}")
        else:
            st.write(findings)

    recommendation = report.get("recommendation")

    if recommendation:

        st.markdown("### Recommendation")

        st.info(recommendation)

    if report.get("disclaimer"):
        st.warning(report["disclaimer"])

# -----------------------------

def render_assistant_message(message):
    """
    Render one assistant response.
    """

    st.caption(message.get("time", ""))

    answer = message.get("answer")

    if isinstance(answer, dict):
        render_dental_report(answer)
    else:
        st.markdown(answer)

    render_sources(message.get("docs", []))

# -----------------------------
# CHAT DISPLAY
# -----------------------------

for msg in st.session_state.messages:
    with st.chat_message("user"):
        if msg.get("question"):
            st.write(msg["question"])
        if msg.get("image"):
            st.image(
                msg["image"],
                use_container_width=True
            )

    with st.chat_message("assistant"):

        render_assistant_message(msg)

# -----------------------------
# CHAT INPUT
# -----------------------------

user_query = st.chat_input("Ask a dental question or upload an X-ray...")

# -----------------------------
# EVENT HANDLER
# -----------------------------

def process_input(query, image_path, filter_dict=None, chat_history=None):
    """
    Process user input through the agent.
    """

    try:
        with st.spinner("Analyzing your dental query..."):
            return agent.run(
                query=query,
                image_path=image_path,
                filter_dict=filter_dict,
                chat_history=chat_history
            )

    except Exception as e:
        return {
            "mode": "error",
            "result": f"An unexpected error occurred: {str(e)}"
        }

# -----------------------------
# RUN ONLY ON NEW INPUT
# -----------------------------

should_run_image = (
    st.session_state.image_path is not None and
    not st.session_state.image_processed
)

if user_query or should_run_image:

    image_path = st.session_state.image_path if should_run_image else None

    # Preserve the user's original input
    original_query = user_query

    # Default prompt for image-only analysis
    if not user_query and should_run_image:
        model_query = "Analyze this dental X-ray."
    else:
        model_query = user_query

    # Safety check
    safe, safety_message = is_safe_query(model_query)

    if not safe:
        st.error(safety_message)
        st.stop()

    # Build active metadata filters from sidebar selections
    active_filters = {}
    if selected_category != "All":
        active_filters["category"] = selected_category
    if selected_age != "All":
        active_filters["age"] = selected_age

    # Display user message
    with st.chat_message("user"):   
        if original_query:
            st.write(original_query)
        if image_path:
            st.image(
                image_path,
                use_container_width=True
            )

    # Process request
    result = process_input(
        query=model_query,
        image_path=image_path,
        filter_dict=active_filters,
        chat_history=st.session_state.messages
    )

    timestamp = datetime.now().strftime(
        "%d %b %Y, %I:%M %p"
    )

    message = {
        "question": original_query or "",
        "answer": result.get("result"),
        "time": timestamp,
        "image": image_path,
        "docs": result.get("docs", []),
        "mode": result.get("mode")
    }

    # Display assistant message
    with st.chat_message("assistant"):
        render_assistant_message(message)

    # Save history
    st.session_state.messages.append(message)

    # Mark image as processed for current upload
    if should_run_image:
        st.session_state.image_processed = True


# -----------------------------
# DOWNLOAD CHAT
# -----------------------------

if st.session_state.messages:

    chat_text = ""

    chat_text += "=" * 70 + "\n"
    chat_text += "DentalAI Chat History\n"
    chat_text += "=" * 70 + "\n\n"

    for i, msg in enumerate(st.session_state.messages, start=1):

        chat_text += f"Conversation {i}\n"
        chat_text += "-" * 70 + "\n"

        chat_text += f"Time: {msg.get('time', 'N/A')}\n"
        chat_text += f"Mode: {msg.get('mode', 'N/A')}\n"

        if msg.get("image"):
            chat_text += "Image: Uploaded\n"
        else:
            chat_text += "Image: Not Uploaded\n"

        chat_text += "\n"
        if msg.get("question"):
            chat_text += "Question:\n"
            chat_text += f"{msg['question']}\n\n"

        chat_text += "Answer:\n"
        chat_text += f"{msg.get('answer', '')}\n\n"

        docs = msg.get("docs", [])

        if docs:

            chat_text += "Retrieved Sources:\n"

            for j, doc in enumerate(docs, start=1):

                metadata = doc.metadata

                chat_text += (
                    f"  {j}. "
                    f"{metadata.get('question', 'N/A')}"
                    f" ({metadata.get('category', 'N/A')})\n"
                )

            chat_text += "\n"

        chat_text += "=" * 70 + "\n\n"

    st.sidebar.download_button(
        label="📥 Download Chat History",
        data=chat_text,
        file_name="dental_chat_history.txt",
        mime="text/plain",
        use_container_width=True
    )