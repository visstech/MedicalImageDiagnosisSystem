import streamlit as st
import torch
import torch.nn.functional as F
import numpy as np
from PIL import Image
import torchvision.transforms as transforms
import cv2
import io
from datetime import datetime

import sys
import os

BASE_DIR = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.append(BASE_DIR)

from model.model import PneumoniaEfficientNet


from reportlab.pdfgen import canvas
 


# =====================================================
# 1. PAGE CONFIG
# =====================================================

st.set_page_config(
    page_title="AI Medical Diagnosis System",
    page_icon="🫁",
    layout="centered"
)

st.title("🫁 AI Medical Diagnosis System")
st.markdown("Upload Chest X-Ray image to detect **NORMAL vs PNEUMONIA**")


# =====================================================
# 2. DEVICE & MODEL LOAD
# =====================================================

device = torch.device("cuda" if torch.cuda.is_available() else "cpu")

model = PneumoniaEfficientNet().to(device)
model.load_state_dict(torch.load("C://ML//MLProject//MedicalImageDiagnosisSystem//models//best_model.pth", map_location=device))
model.eval()

classes = ["NORMAL", "PNEUMONIA"]


# =====================================================
# 3. IMAGE TRANSFORM
# =====================================================

transform = transforms.Compose([
    transforms.Resize((224, 224)),
    transforms.ToTensor(),
    transforms.Normalize([0.5, 0.5, 0.5],
                         [0.5, 0.5, 0.5])
])


# =====================================================
# 4. PREDICTION FUNCTION
# =====================================================

def predict(image):

    image_tensor = transform(image).unsqueeze(0).to(device)

    with torch.no_grad():
        outputs = model(image_tensor)
        probabilities = F.softmax(outputs, dim=1)

    confidence, predicted = torch.max(probabilities, 1)

    return predicted.item(), confidence.item(), probabilities.cpu().numpy(), image_tensor


# =====================================================
# 5. GRAD-CAM FUNCTION
# =====================================================

def generate_gradcam(model, image_tensor, class_idx):

    gradients = []
    activations = []

    def backward_hook(module, grad_input, grad_output):
        gradients.append(grad_output[0])

    def forward_hook(module, input, output):
        activations.append(output)

    target_layer = model.features[-3]  # last conv layer

    target_layer.register_forward_hook(forward_hook)
    target_layer.register_backward_hook(backward_hook)

    output = model(image_tensor)

    model.zero_grad()
    class_score = output[0][class_idx]
    class_score.backward()

    grads = gradients[0].detach().cpu().numpy()[0]
    acts = activations[0].detach().cpu().numpy()[0]

    weights = np.mean(grads, axis=(1, 2))

    cam = np.zeros(acts.shape[1:], dtype=np.float32)

    for i, w in enumerate(weights):
        cam += w * acts[i]

    cam = np.maximum(cam, 0)
    cam = cv2.resize(cam, (224, 224))
    cam = cam - np.min(cam)
    cam = cam / np.max(cam)

    return cam


# =====================================================
# 6. OVERLAY GRADCAM
# =====================================================

def show_gradcam(image, cam):

    image = np.array(image.resize((224, 224)))

    heatmap = cv2.applyColorMap(
        np.uint8(255 * cam),
        cv2.COLORMAP_JET
    )

    heatmap = cv2.cvtColor(heatmap, cv2.COLOR_BGR2RGB)

    overlay = heatmap * 0.4 + image * 0.6

    return overlay.astype(np.uint8)


# =====================================================
# 7. PDF REPORT
# =====================================================

def generate_pdf(prediction, confidence):

    buffer = io.BytesIO()
    pdf = canvas.Canvas(buffer)

    pdf.setFont("Helvetica-Bold", 16)
    pdf.drawString(100, 800, "AI Medical Diagnosis Report")

    pdf.setFont("Helvetica", 12)
    pdf.drawString(100, 760, f"Prediction: {prediction}")
    pdf.drawString(100, 740, f"Confidence: {confidence*100:.2f}%")
    pdf.drawString(100, 720, f"Date: {datetime.now()}")

    pdf.drawString(100, 680, "Disclaimer:")
    pdf.drawString(100, 660, "This AI system is for educational purposes only.")

    pdf.save()

    buffer.seek(0)

    return buffer


# =====================================================
# 8. UI - FILE UPLOAD
# =====================================================

uploaded_file = st.file_uploader(
    "Upload Chest X-Ray Image",
    type=["jpg", "jpeg", "png"]
)


# =====================================================
# 9. MAIN LOGIC
# =====================================================

if uploaded_file:

    image = Image.open(uploaded_file).convert("RGB")

    st.image(image, caption="Uploaded X-Ray", use_container_width=True)

    if st.button("🔍 Predict Disease"):

        label, confidence, probs, image_tensor = predict(image)

        result = classes[label]

        st.success(f"Prediction: {result}")
        st.info(f"Confidence: {confidence*100:.2f}%")

        # -------------------------
        # PROBABILITIES
        # -------------------------
        st.subheader("📊 Class Probabilities")

        for i, c in enumerate(classes):
            st.write(f"{c}: {probs[0][i]*100:.2f}%")
            st.progress(float(probs[0][i]))


        # -------------------------
        # GRAD-CAM
        # -------------------------
        st.subheader("🔥 Grad-CAM Explanation")

        cam = generate_gradcam(model, image_tensor, label)

        overlay = show_gradcam(image, cam)

        st.image(overlay, caption="Model Attention Map", use_container_width=True)


        # -------------------------
        # PDF DOWNLOAD
        # -------------------------
        pdf_buffer = generate_pdf(result, confidence)

        st.download_button(
            label="📄 Download Medical Report",
            data=pdf_buffer,
            file_name="medical_report.pdf",
            mime="application/pdf"
        )


# =====================================================
# 10. DISCLAIMER
# =====================================================

st.markdown("---")
st.warning(
    "⚠️ This is an AI-based educational project. "
    "Do NOT use it for real medical diagnosis."
)