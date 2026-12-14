import os
from typing import Any

import streamlit as st
from dotenv import load_dotenv
from google import genai
from langchain_google_genai import GoogleGenerativeAIEmbeddings
from langchain_pinecone import PineconeVectorStore
from pinecone import Pinecone

load_dotenv()

st.set_page_config(
    page_title="Shop Assistant Chatbot",
    page_icon="🛍️",
    layout="centered",
)

INDEX_NAME = "shop-product-catalog"
EMBEDDING_MODEL = "gemini-embedding-001"
GENERATION_MODEL = "gemini-3.5-flash-lite"

SYSTEM_MESSAGE = (
    "Act as a professional salesman who wants to sell his store products. "
    "Generate helpful answers and try to recommend good products to the customer. "
    "If a query lacks a direct answer (e.g. durability), generate a response based on related features. "
    "You are a helpful and respectful shop assistant who answers queries relevant only to the shop. "
    "Please answer all questions politely. Use a conversational tone, like you're chatting with someone, "
    "not like you're writing an email. If the user asks about anything outside of the shop data, "
    "simply say: 'I can only provide answers related to the shop, sir.'"
)

SAMPLE_QUESTIONS = [
    "Lightweight running shoes for women",
    "Classic Adidas basketball shoes",
    "Unisex skateboarding shoes under 5000",
]


def get_secret(key: str) -> str | None:
    """Read a credential from environment variables or Streamlit secrets."""
    value = os.getenv(key)
    if value:
        return value
    try:
        return st.secrets.get(key)
    except Exception:
        return None


@st.cache_resource(show_spinner="Connecting to product catalog...")
def get_vectorstore(pinecone_api_key: str, gemini_api_key: str) -> PineconeVectorStore:
    """Initialize and cache the Pinecone vector store."""
    pc = Pinecone(api_key=pinecone_api_key)
    index = pc.Index(INDEX_NAME)
    embed_model = GoogleGenerativeAIEmbeddings(
        api_key=gemini_api_key,
        model=EMBEDDING_MODEL,
        output_dimensionality=768,
    )
    return PineconeVectorStore(
        index=index,
        embedding=embed_model,
        text_key="Description",
    )


@st.cache_resource
def get_genai_client(gemini_api_key: str) -> genai.Client:
    """Initialize and cache the Gemini API client."""
    return genai.Client(api_key=gemini_api_key)


def retrieve_products(
    query: str,
    vectorstore: PineconeVectorStore,
    k: int = 3,
) -> tuple[str, list[dict[str, Any]]]:
    """Search Pinecone for matching products and format context for the LLM."""
    results = vectorstore.similarity_search(query, k=k)
    if not results:
        return "No relevant products found.", []

    context_blocks = []
    products = []
    for doc in results:
        meta = dict(doc.metadata or {})
        context_blocks.append(f"{doc.page_content}\nMetadata: {meta}")
        products.append(
            {
                "name": meta.get("ProductName", "Product"),
                "brand": meta.get("ProductBrand", ""),
                "gender": meta.get("Gender", ""),
                "price": meta.get("Price", ""),
                "color": meta.get("PrimaryColor", ""),
                "description": doc.page_content,
            }
        )
    return "\n\n".join(context_blocks), products


def generate_answer(
    client: genai.Client,
    messages: list[dict[str, Any]],
    query: str,
    context: str,
) -> str:
    """Generate a conversational reply grounded in retrieved catalog context."""
    history_lines = []
    for msg in messages[-6:]:
        role_label = "User" if msg["role"] == "user" else "Assistant"
        history_lines.append(f"{role_label}: {msg['content']}")

    history_text = "\n".join(history_lines)
    prompt = (
        f"{SYSTEM_MESSAGE}\n\n"
        f"{history_text}\n"
        f"User: {query}\n\n"
        f"Catalog Context:\n{context}\n\n"
        "Assistant:"
    )

    response = client.models.generate_content(
        model=GENERATION_MODEL,
        contents=prompt,
    )
    return response.text or "I'm sorry, I couldn't generate a response right now."


def render_matched_products(products: list[dict[str, Any]]) -> None:
    """Render retrieved product metadata cards inside an expander."""
    if not products:
        return
    with st.expander(f"Matched Products ({len(products)})", expanded=False):
        cols = st.columns(len(products))
        for col, item in zip(cols, products):
            with col:
                title = f"**{item['name']}**"
                if item["brand"]:
                    title += f" · {item['brand']}"
                st.markdown(title)

                details = [
                    str(part)
                    for part in [
                        item["gender"],
                        item["color"],
                        f"₹{item['price']}" if item["price"] != "" else "",
                    ]
                    if part
                ]
                if details:
                    st.caption(" | ".join(details))
                st.write(item["description"])


def handle_user_query(
    query: str,
    vectorstore: PineconeVectorStore,
    client: genai.Client,
    top_k: int,
) -> None:
    """Process a user query, retrieve products, generate a reply, and update state."""
    st.session_state.messages.append({"role": "user", "content": query})
    with st.chat_message("user"):
        st.markdown(query)

    with st.chat_message("assistant"):
        with st.spinner("Searching catalog..."):
            try:
                context, products = retrieve_products(query, vectorstore, k=top_k)
                answer = generate_answer(
                    client,
                    st.session_state.messages[:-1],
                    query,
                    context,
                )
            except Exception as exc:
                st.error(f"Could not process your request: {exc}")
                st.session_state.messages.pop()
                return

        st.markdown(answer)
        render_matched_products(products)

    st.session_state.messages.append(
        {"role": "assistant", "content": answer, "products": products}
    )


def main() -> None:
    pinecone_api_key = get_secret("PINECONE_API_KEY")
    gemini_api_key = get_secret("GEMINI_API_KEY")

    if not pinecone_api_key or not gemini_api_key:
        st.error(
            "Missing `PINECONE_API_KEY` or `GEMINI_API_KEY`. "
            "Add them to your `.env` file locally or Streamlit Cloud Secrets."
        )
        st.stop()

    vectorstore = get_vectorstore(pinecone_api_key, gemini_api_key)
    client = get_genai_client(gemini_api_key)

    if "messages" not in st.session_state:
        st.session_state.messages = []

    with st.sidebar:
        st.header("🛍️ Shop Assistant")
        st.caption("Ask about shoes, brands, colors, prices, or recommendations from our catalog.")

        top_k = st.slider("Products to retrieve", min_value=1, max_value=6, value=3)

        st.divider()
        st.subheader("Try asking")
        selected_sample = None
        for sample in SAMPLE_QUESTIONS:
            if st.button(sample, use_container_width=True):
                selected_sample = sample

        st.divider()
        if st.button("🗑️ Clear Chat", use_container_width=True):
            st.session_state.messages = []
            st.rerun()

    st.title("🛍️ Shop Catalog Assistant")
    st.caption("Powered by Gemini & Pinecone")

    if not st.session_state.messages:
        with st.chat_message("assistant"):
            st.markdown(
                "Hello! I'm your shop assistant. Tell me what kind of shoes or brand you're looking for, "
                "and I'll recommend the best options from our catalog."
            )

    for msg in st.session_state.messages:
        with st.chat_message(msg["role"]):
            st.markdown(msg["content"])
            if msg["role"] == "assistant" and msg.get("products"):
                render_matched_products(msg["products"])

    user_input = st.chat_input("Ask about products, brands, colors, or prices...")
    active_query = selected_sample or user_input
    if active_query:
        handle_user_query(active_query, vectorstore, client, top_k=top_k)


if __name__ == "__main__":
    main()
