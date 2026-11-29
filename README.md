# 🌿 AI Plant Doctor — Plant Disease Detection

[![Open In Colab](https://colab.research.google.com/assets/colab-badge.svg)](https://colab.research.google.com/github/code-by-eman/plant-disease-detection/blob/main/Plant_Disease_Detection_Eman_Fatima.ipynb)

**Student:** Eman Fatima | **Registration:** FA24-BSE-131  
**Course:** Machine Learning Fundamentals (AIC354)  
**University:** COMSATS University Islamabad, Lahore Campus  
**Instructor:** Dr. Rao Muhammad Adeel Nawab

---

## Overview

A two-model system for leaf-image based plant disease classification:

| Component | Description |
|-----------|-------------|
| **Fine-tuned ViT** | `google/vit-base-patch16-224` fine-tuned on PlantVillage (3 epochs, AdamW lr=2e-5) |
| **HOG + Linear SVM** | Histogram of Oriented Gradients features with a LinearSVC baseline |
| **Streamlit app** | Uploads the ViT to Hugging Face Hub; Gemini LLM explains the prediction |

The LLM explains the classifier's output — it does not independently diagnose the leaf image.

---

## Repository Structure

```
plant-disease-detection/
├── Plant_Disease_Detection_Eman_Fatima.ipynb   # Colab training notebook
├── app.py                                       # Streamlit web application
├── requirements.txt                             # Streamlit app dependencies
└── README.md
```

---

## Dataset

[PlantVillage](https://www.kaggle.com/datasets/emmarex/plantdisease) via Kaggle — 54 305 labelled leaf images across 38 disease/healthy classes.  
Download is handled automatically by the notebook. Never commit the dataset or `kaggle.json` to this repository.

---

## Quickstart — Training (Google Colab)

1. Click **Open in Colab** above (GPU runtime recommended).  
2. Obtain a [Kaggle API token](https://www.kaggle.com/settings) (`kaggle.json`) and upload it when the notebook prompts you.  
3. Run all cells in order. The notebook will:
   - Download and split the PlantVillage dataset (70 / 15 / 15 %).
   - Fine-tune ViT for 3 epochs, saving the best checkpoint.
   - Train a HOG + Linear SVM baseline for comparison.
   - Plot accuracy/loss curves, a confusion matrix, and a model comparison bar chart.
   - Archive the trained ViT to `/content/plant_disease_vit.zip`.

**Optional — upload to Hugging Face Hub:**  
Add `HF_TOKEN` to Colab Secrets (do not paste it into code), then uncomment section 13 of the notebook and replace `YOUR_USERNAME` with your Hugging Face username.

**Optional — test Gemini explanation in Colab:**  
Add `GEMINI_API_KEY` to Colab Secrets and uncomment section 14.

---

## Streamlit Web App

### Prerequisites

- Python 3.10+
- A trained ViT model uploaded to a Hugging Face model repository.

### Local setup

```bash
pip install -r requirements.txt
export MODEL_REPO="your-hf-username/plant-disease-vit"
export GEMINI_API_KEY="your-gemini-key"   # optional
streamlit run app.py
```

### Streamlit Community Cloud deployment

1. Fork this repository.
2. Create a new app on [share.streamlit.io](https://share.streamlit.io) pointing at `app.py`.
3. In **App Settings → Secrets** add:
   ```toml
   GEMINI_API_KEY = "your-private-key"
   ```
4. Set the `MODEL_REPO` environment variable to `your-hf-username/plant-disease-vit`.

---

## Security notes

- Never commit `kaggle.json`, API keys, or Hugging Face tokens to this repository.
- Store secrets in Colab Secrets (key icon in the left sidebar) or Streamlit App Secrets, never in code.

---

## Limitations

- PlantVillage images have controlled, uniform backgrounds; real-field performance may differ.
- Confidence score is the model's estimated probability, not a clinical guarantee.
- The Gemini explanation is generated from the classifier's label — it does not independently analyse the image.
- Seek confirmation from an agricultural expert for any actionable decision.
