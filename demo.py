import streamlit as st
import re
import pickle
import time
import faiss
import numpy as np
from langchain.text_splitter import RecursiveCharacterTextSplitter
from langchain.schema import Document
from sklearn.cluster import KMeans
from sentence_transformers import SentenceTransformer
from langchain_groq import ChatGroq
from ddgs import DDGS  # use ddgs instead of duckduckgo_search
import dotenv
import requests
from PIL import Image
from io import BytesIO
from google.cloud import videointelligence
import os

dotenv.load_dotenv()

# Initialize LLM and embedding model
llm = ChatGroq(
    model="llama-3.1-8b-instant",
    temperature=0,
    max_tokens=700,
    timeout=None,
    max_retries=2
)
embedding_model = SentenceTransformer("all-MiniLM-L6-v2")

# --- Initialize session state ---
if "explanation" not in st.session_state:
    st.session_state.explanation = None
if "labeled_chunks" not in st.session_state:
    st.session_state.labeled_chunks = None
if "cluster_topic_titles" not in st.session_state:
    st.session_state.cluster_topic_titles = None
if "selected_label" not in st.session_state:
    st.session_state.selected_label = None
if "image_labels" not in st.session_state:
    st.session_state.image_labels = None

# --- Functions ---
def search_web(query, max_results=3):
    web_info = []
    with DDGS() as ddgs:
        results = ddgs.text(query, max_results=max_results)
        for result in results:
            title = result.get("title")
            snippet = result.get("body")
            link = result.get("href")
            web_info.append(f"Title: {title}\nSnippet: {snippet}\nURL: {link}\n")
    return "\n\n".join(web_info)

def search_web_image_safe(query, max_results=1, retries=3, delay=2):
    attempt = 0
    while attempt < retries:
        try:
            with DDGS() as ddgs:
                results = ddgs.images(query, max_results=max_results)
                for result in results:
                    return result.get("image")
            return None
        except Exception as e:
            if "Ratelimit" in str(e) or "403" in str(e):
                print(f"Rate limit hit. Retrying in {delay} seconds...")
                time.sleep(delay)
                attempt += 1
            else:
                print("Image search failed:", e)
                return None
    print("Failed to fetch image after retries.")
    return None

def generate_explanation(query):
    web_results = search_web(query, max_results=3)
    prompt_template = f"""
You are an expert explaining topics based on available web information.

Topic: {query}

Here are some web sources related to this topic:
{web_results}

Explain this topic clearly, summarize the key points, and reference the sources provided.
"""
    explanation = llm.invoke(prompt_template).content.strip()
    return explanation

def create_faiss_index(text):
    text_splitter = RecursiveCharacterTextSplitter(chunk_size=400, chunk_overlap=50)
    chunks = text_splitter.split_text(text)
    all_chunks = [Document(page_content=chunk, metadata={"chunk_id": i}) for i, chunk in enumerate(chunks)]
    raw_chunks = [c.page_content for c in all_chunks]

    embeddings = embedding_model.encode(raw_chunks)
    num_clusters = min(4, len(raw_chunks))
    kmeans = KMeans(n_clusters=num_clusters, random_state=42)
    labels = kmeans.fit_predict(embeddings)

    cluster_topic_titles = {}
    for cluster_id in set(labels):
        rep_idx = list(labels).index(cluster_id)
        rep_chunk = raw_chunks[rep_idx]
        prompt = f"Give a very short and clear title for the following topic content.\nOnly return the title, nothing else.\n\n{rep_chunk}"
        raw_title = llm.invoke(prompt).content.strip()
        clean_title = re.sub(r'^["“”‘’\'*]*|["“”‘’\'*.:]*$', '', raw_title)
        clean_title = re.sub(r'^(Topic Title|Title)\s*[:\-]\s*', '', clean_title, flags=re.IGNORECASE)
        cluster_topic_titles[cluster_id] = clean_title

    labeled_chunks = []
    for i, chunk_text in enumerate(raw_chunks):
        chunk_meta = {
            "chunk_id": all_chunks[i].metadata["chunk_id"],
            "cluster_id": int(labels[i]),
            "topic": cluster_topic_titles[labels[i]]
        }
        labeled_chunks.append({
            "text": chunk_text,
            "embedding": embeddings[i],
            "metadata": chunk_meta
        })

    dim = embeddings.shape[1]
    index = faiss.IndexFlatL2(dim)
    index.add(np.array(embeddings))

    return index, labeled_chunks, cluster_topic_titles

def analyze_image_labels(image: Image.Image):
    """Run Google Video Intelligence API label detection for a single image."""
    client = videointelligence.VideoIntelligenceServiceClient()
    # Convert image to bytes
    buf = BytesIO()
    image.save(buf, format="PNG")
    content = buf.getvalue()

    # Treat image as a "video" of 1 frame
    operation = client.annotate_video(
        request={
            "features": [videointelligence.Feature.LABEL_DETECTION],
            "input_content": content,
            "video_context": {
                "label_detection_config": {"label_detection_mode": videointelligence.LabelDetectionMode.SHOT_MODE}
            }
        }
    )
    result = operation.result(timeout=60)
    labels = []
    if result.annotation_results:
        frame_labels = result.annotation_results[0].segment_label_annotations
        for label in frame_labels:
            labels.append(label.entity.description)
    return labels

def generate_summary_with_labels(topic_name, labels, labeled_chunks):
    """Feed labels + chunks to Groq LLM to summarize."""
    chunks_text = "\n".join([c["text"] for c in labeled_chunks if c["metadata"]["topic"] == topic_name])
    prompt = f"""
You are an expert AI assistant.

Topic: {topic_name}
Detected Labels from Image: {', '.join(labels)}

Here are the text chunks related to this topic:
{chunks_text}

Please summarize the topic clearly, connecting the image labels with the chunks.
"""
    summary = llm.invoke(prompt).content.strip()
    return summary

# --- Streamlit App ---
st.title("🧠 Crust AI Topic Explorer with Image Analysis")

query = st.text_input("Enter a topic:", "quantum computing")

if st.button("Search & Analyze"):
    with st.spinner("Generating explanation..."):
        explanation = generate_explanation(query)
        st.session_state.explanation = explanation

    with st.spinner("Creating FAISS index & clustering..."):
        index, labeled_chunks, cluster_topic_titles = create_faiss_index(explanation)
        st.session_state.index = index
        st.session_state.labeled_chunks = labeled_chunks
        st.session_state.cluster_topic_titles = cluster_topic_titles

# Display explanation
if st.session_state.explanation:
    st.subheader("📝 Explanation")
    st.write(st.session_state.explanation)

# Display cluster buttons
if st.session_state.cluster_topic_titles and st.session_state.selected_label is None:
    st.subheader("📌 Subtopics / Labels")
    for cluster_id, topic_name in st.session_state.cluster_topic_titles.items():
        if st.button(topic_name):
            st.session_state.selected_label = cluster_id

# Display selected label page
if st.session_state.selected_label is not None:
    cluster_id = st.session_state.selected_label
    topic_name = st.session_state.cluster_topic_titles[cluster_id]

    st.subheader(f"### {topic_name}")

    # Fetch & display image
    img_url = search_web_image_safe(topic_name)
    if img_url:
        try:
            response = requests.get(img_url)
            img = Image.open(BytesIO(response.content))
            st.image(img, caption=topic_name, use_container_width=True)
            # Analyze image labels
            st.session_state.image_labels = analyze_image_labels(img)
        except Exception as e:
            st.write("Failed to download or process image.", e)
            st.session_state.image_labels = []
    else:
        st.write("No image found.")
        st.session_state.image_labels = []

    # Generate summary with image labels + chunks
    if st.session_state.image_labels:
        st.subheader("🖼 Image Labels Detected")
        st.write(", ".join(st.session_state.image_labels))
        with st.spinner("Generating summary connecting labels and text chunks..."):
            summary = generate_summary_with_labels(topic_name, st.session_state.image_labels, st.session_state.labeled_chunks)
            st.subheader("📌 Summary")
            st.write(summary)

    # Display all chunks
    st.write("#### Chunks / Subtopic Details")
    for chunk in st.session_state.labeled_chunks:
        if chunk["metadata"]["cluster_id"] == cluster_id:
            st.write("-", chunk["text"])

    # Back button
    if st.button("⬅ Back"):
        st.session_state.selected_label = None
        st.session_state.image_labels = None
