import streamlit as st
import pickle
from PIL import Image
import tempfile
import pandas as pd
import os

from utils.preprocessing import preprocess_image
from utils.feature_extractor import extract_features
from utils.similarity_search import (
    build_faiss_index,
    search_similar_images
)

# ---------------- PAGE CONFIG ---------------- #

st.set_page_config(
    page_title="AI Fashion Recommendation System",
    page_icon="🛍️",
    layout="wide"
)

# ---------------- TITLE ---------------- #

st.title("🛍️ AI Fashion Recommendation System")

st.markdown("""
Upload a fashion image and get visually similar apparel recommendations
using Deep Learning + FAISS Similarity Search.
""")

# ---------------- LOAD DATA ---------------- #

@st.cache_resource
def load_resources():

    embeddings = pickle.load(
        open("embeddings/embeddings.pkl", "rb")
    )

    image_paths = pickle.load(
        open("embeddings/image_paths.pkl", "rb")
    )

    index = build_faiss_index(embeddings)

    return embeddings, image_paths, index


embeddings, image_paths, index = load_resources()

# ---------------- LOAD METADATA ---------------- #

# Create sample metadata automatically if not exists
metadata_file = "metadata.csv"

if not os.path.exists(metadata_file):

    data = []

    for path in image_paths:

        filename = os.path.basename(path)

        # Dummy category detection
        if "boys" in path.lower():
            gender = "Boys"
        else:
            gender = "Girls"

        category = "Apparel"

        product_name = filename.split(".")[0]

        price = 499

        data.append([
            filename,
            product_name,
            category,
            gender,
            price
        ])

    metadata_df = pd.DataFrame(
        data,
        columns=[
            "filename",
            "product_name",
            "category",
            "gender",
            "price"
        ]
    )

    metadata_df.to_csv(metadata_file, index=False)

# Load metadata
metadata_df = pd.read_csv(metadata_file)

# ---------------- SIDEBAR ---------------- #

st.sidebar.title("📌 Project Information")

st.sidebar.write("### Model")
st.sidebar.write("ResNet50")

st.sidebar.write("### Similarity Search")
st.sidebar.write("FAISS")

st.sidebar.write("### Dataset Size")
st.sidebar.write(f"{len(image_paths)} Images")

st.sidebar.write("### Features")
st.sidebar.write("""
✅ Image Upload  
✅ Similar Product Search  
✅ Product Information  
✅ Duplicate Removal  
✅ Recommendation History  
✅ Buy/View Buttons  
""")

# ---------------- SESSION HISTORY ---------------- #

if "history" not in st.session_state:
    st.session_state.history = []

# ---------------- TOP K ---------------- #

top_k = st.sidebar.slider(
    "Number of Recommendations",
    min_value=1,
    max_value=10,
    value=5
)

# ---------------- CATEGORY FILTER ---------------- #

gender_filter = st.sidebar.selectbox(
    "Filter by Gender",
    ["All", "Boys", "Girls"]
)

# ---------------- SEARCH HISTORY ---------------- #

st.sidebar.subheader("🕘 Recommendation History")

if len(st.session_state.history) == 0:
    st.sidebar.write("No searches yet.")
else:
    for item in st.session_state.history[-5:]:
        st.sidebar.write(f"• {item}")

# ---------------- FILE UPLOAD ---------------- #

uploaded_file = st.file_uploader(
    "📤 Upload Fashion Image",
    type=["jpg", "jpeg", "png"]
)

# ---------------- MAIN LOGIC ---------------- #

if uploaded_file is not None:

    # Convert image to RGB
    image = Image.open(uploaded_file).convert("RGB")

    # Add to history
    st.session_state.history.append(uploaded_file.name)

    # Layout
    col1, col2 = st.columns([1, 2])

    # Display uploaded image
    with col1:

        st.subheader("Uploaded Image")

        st.image(
            image,
            use_container_width=True
        )

    # Save temporary image
    with tempfile.NamedTemporaryFile(
        delete=False,
        suffix=".jpg"
    ) as temp_file:

        image.save(temp_file.name)

        temp_path = temp_file.name

    # Search button
    if st.button("🔍 Find Similar Products"):

        with st.spinner("Finding similar products..."):

            # Preprocess image
            processed_img = preprocess_image(temp_path)

            # Extract features
            query_embedding = extract_features(processed_img)

            # Search similar images
            distances, indices = search_similar_images(
                index,
                query_embedding,
                top_k=top_k * 3
            )

        st.success("Similar products found successfully!")

        # ---------------- DISPLAY RESULTS ---------------- #

        st.subheader("🛒 Similar Products")

        cols = st.columns(top_k)

        shown_images = set()

        count = 0

        for i, idx in enumerate(indices[0]):

            similar_image = image_paths[idx]

            filename = os.path.basename(similar_image)

            # Remove duplicates
            if filename in shown_images:
                continue

            shown_images.add(filename)

            # Get metadata
            product_row = metadata_df[
                metadata_df["filename"] == filename
            ]

            if len(product_row) == 0:
                continue

            product_info = product_row.iloc[0]

            # Gender filtering
            if gender_filter != "All":

                if product_info["gender"] != gender_filter:
                    continue

            # Open image
            img = Image.open(similar_image)

            # Similarity score
            similarity_score = round(
                100 / (1 + distances[0][i]),
                2
            )

            with cols[count]:

                st.image(
                    img,
                    use_container_width=True
                )

                st.markdown(f"""
                ### {product_info['product_name']}

                **Category:** {product_info['category']}  
                **Gender:** {product_info['gender']}  
                **Price:** ₹{product_info['price']}  
                **Similarity:** {similarity_score}%
                """)

            count += 1

            if count >= top_k:
                break

# ---------------- FOOTER ---------------- #

st.markdown("---")

st.markdown("""
## 📖 About This Project

This project is an AI-powered fashion recommendation system that uses:

- Deep Learning (ResNet50)
- Computer Vision
- Embedding-Based Retrieval
- FAISS Vector Similarity Search
- Streamlit Web Application

to recommend visually similar apparel products.

Inspired by Amazon-style image recommendation systems.
""")