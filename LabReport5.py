# Step 2: Import required libraries
import streamlit as st
import torch
import torch.nn.functional as F
from torchvision import models
from PIL import Image
import pandas as pd

# Step 1: Configure Streamlit page title and layout
st.set_page_config(
    page_title="CPU Image Classifier (ResNet-18)",
    page_icon="🖼️",
    layout="centered",
)

st.title("CPU-Based Image Classification Web App")
st.write(
    "Classify images into 1,000 ImageNet categories using a pretrained "
    "**PyTorch ResNet-18** model running on **CPU**."
)

# Step 3: Configure the application to run only on CPU
device = torch.device("cpu")
st.caption(f"Active inference device: **{device.type.upper()}**")


# Step 4 & Step 5: Load pre-trained ResNet-18 in eval mode and get recommended transforms
@st.cache_resource
def load_model_and_transforms():
    weights = models.ResNet18_Weights.DEFAULT
    model = models.resnet18(weights=weights)
    model.to(device)
    model.eval()  # Set model to evaluation mode
    preprocess = weights.transforms()  # Recommended preprocessing for ResNet-18
    labels = weights.meta["categories"]  # Built-in 1,000 ImageNet class names
    return model, preprocess, labels


model, preprocess, labels = load_model_and_transforms()

# Step 6: User interface to upload an image file (JPG/PNG)
uploaded_file = st.file_uploader(
    "Upload an image (JPG, JPEG, or PNG)",
    type=["jpg", "jpeg", "png"],
)

if uploaded_file is not None:
    # Open and display the uploaded image
    image = Image.open(uploaded_file).convert("RGB")
    st.image(image, caption="Uploaded Image", use_container_width=True)

    # Step 7: Convert image to tensor and perform inference without gradient computation
    input_tensor = preprocess(image)
    input_batch = input_tensor.unsqueeze(0).to(device)  # Shape: [1, 3, 224, 224]

    with torch.no_grad():
        outputs = model(input_batch)
        # Step 8: Apply softmax to obtain class probabilities
        probabilities = F.softmax(outputs[0], dim=0)

    # Extract top-5 predicted classes and their probabilities
    top5_prob, top5_catid = torch.topk(probabilities, 5)

    results_df = pd.DataFrame(
        {
            "Class": [labels[idx] for idx in top5_catid.tolist()],
            "Probability": [float(p) for p in top5_prob.tolist()],
        }
    )

    # Display top-5 predictions
    st.subheader("Top-5 Predicted Classes")
    for _, row in results_df.iterrows():
        st.write(f"**{row['Class']}** — {row['Probability']:.4f} ({row['Probability'] * 100:.2f}%)")

    st.dataframe(results_df, hide_index=True, use_container_width=True)

    # Step 9: Visualize prediction probabilities using a bar chart
    st.subheader("Prediction Probabilities")
    st.bar_chart(results_df.set_index("Class")["Probability"])
else:
    st.info("Please upload a JPG or PNG image to run classification.")