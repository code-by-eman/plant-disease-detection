import os
import streamlit as st
import torch
from PIL import Image
from transformers import AutoImageProcessor, ViTForImageClassification
from google import genai

st.set_page_config(page_title="AI Plant Doctor", page_icon="🌿")
st.title("🌿 AI Plant Doctor")
st.caption("Plant Disease Detection and Intelligent Care Assistant")
st.write("Upload a plant leaf image to receive a model prediction and an AI-generated explanation.")

MODEL_REPO = os.getenv("MODEL_REPO", "YOUR_HF_USERNAME/plant-disease-vit")
GEMINI_MODEL = os.getenv("GEMINI_MODEL", "gemini-2.5-flash")

@st.cache_resource
def load_model(repo):
    processor = AutoImageProcessor.from_pretrained(repo)
    model = ViTForImageClassification.from_pretrained(repo)
    model.eval()
    return processor, model

if MODEL_REPO.startswith("YOUR_"):
    st.warning("Set MODEL_REPO to your uploaded Hugging Face model repository before deployment.")
    st.stop()

uploaded = st.file_uploader("Upload a leaf image", type=["jpg", "jpeg", "png"])
if uploaded:
    image = Image.open(uploaded).convert("RGB")
    st.image(image, caption="Uploaded leaf image", use_container_width=True)
    try:
        with st.spinner("Analyzing image..."):
            processor, model = load_model(MODEL_REPO)
            inputs = processor(images=image, return_tensors="pt")
            with torch.no_grad():
                probs = torch.softmax(model(**inputs).logits, dim=1)[0]
            values, indices = torch.topk(probs, k=min(3, len(probs)))
            pred_id = int(indices[0])
            label = model.config.id2label.get(pred_id, str(pred_id))
            confidence = float(values[0])

        st.subheader("Prediction")
        st.success(label.replace("___", " — ").replace("_", " "))
        st.metric("Model confidence", f"{confidence:.1%}")
        st.write("Top predictions")
        for score, idx in zip(values.tolist(), indices.tolist()):
            name = model.config.id2label.get(int(idx), str(idx))
            st.write(f"- {name.replace('___', ' — ').replace('_', ' ')}: {score:.1%}")

        st.caption("Confidence is the model's estimated probability, not a guarantee of diagnosis.")
        if confidence < 0.60:
            st.warning("The model is uncertain. Try a clearer image and seek expert confirmation.")

        st.subheader("AI explanation")
        api_key = st.secrets.get("GEMINI_API_KEY", os.getenv("GEMINI_API_KEY", ""))
        if not api_key:
            st.info("Add GEMINI_API_KEY in Streamlit App Secrets to enable explanations.")
        else:
            prompt = f"""
A separate image classifier predicted {label} with confidence {confidence:.1%}.
Explain this predicted condition in simple language. Include common symptoms,
possible causes, general prevention and care suggestions, and when to consult
an agricultural expert. Do not claim that you independently diagnosed the image.
Do not invent chemical dosages or guarantee a cure. Mention that the prediction may be wrong.
"""
            with st.spinner("Generating explanation..."):
                client = genai.Client(api_key=api_key)
                answer = client.models.generate_content(model=GEMINI_MODEL, contents=prompt)
            st.markdown(answer.text)
    except Exception as e:
        st.error(f"Could not complete the request: {e}")

st.divider()
st.caption("Educational prototype. Image-based predictions may be incorrect and should be confirmed by an agricultural expert.")
