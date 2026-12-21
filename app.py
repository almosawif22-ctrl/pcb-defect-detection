import time
import cv2
import numpy as np
import pandas as pd
import streamlit as st
from PIL import Image
from ultralytics import YOLO

# Page Configuration
st.set_page_config(
    page_title="PCB Defect Detection System",
    page_icon="🔍",
    layout="wide",
    initial_sidebar_state="expanded"
)

# Custom CSS for a cleaner, professional dark-blue engineering theme
st.markdown("""
    <style>
    .main-header {
        font-size: 2.2rem;
        font-weight: 700;
        color: #1E88E5;
        margin-bottom: 0.2rem;
    }
    .sub-header {
        font-size: 1.05rem;
        color: #90A4AE;
        margin-bottom: 1.5rem;
    }
    .stMetric {
        background-color: #1A1F2B;
        padding: 15px;
        border-radius: 10px;
        border-left: 4px solid #1E88E5;
    }
    </style>
""", unsafe_allow_html=True)

# Header
st.markdown('<div class="main-header">🔍 Automated PCB Defect Detection System</div>', unsafe_allow_html=True)
st.markdown('<div class="sub-header">Dual-Path Inspection Pipeline: YOLOv8 Deep Learning & OpenCV Classical Image Processing</div>', unsafe_allow_html=True)

# Load YOLOv8 Model (Cached)
@st.cache_resource
def load_model():
    return YOLO("best.pt")

model = load_model()

# Sidebar Controls
st.sidebar.header("⚙️ System Configuration")

st.sidebar.subheader("1. YOLOv8 Parameters")
conf_threshold = st.sidebar.slider("Confidence Threshold", 0.10, 1.00, 0.25, 0.05)

st.sidebar.subheader("2. Course Spatial Filters")
kernel_size = st.sidebar.slider("Filter Kernel Size (Gaussian / Median)", 1, 15, 5, step=2)
sobel_ksize = st.sidebar.slider("Sobel Derivative Kernel Size", 1, 7, 3, step=2)

st.sidebar.markdown("---")
st.sidebar.info(
    "**Model Info:** YOLOv8s\n\n"
    "**Classes (6):** missing_hole, mouse_bite, open_circuit, short, spur, spurious_copper\n\n"
    "**Validation mAP50:** ~98.9%"
)

# File Uploader
uploaded_file = st.file_uploader("Upload a PCB Image (JPG, JPEG, PNG)", type=["jpg", "jpeg", "png"])

if uploaded_file is not None:
    image = Image.open(uploaded_file).convert("RGB")
    if image.width > 800:
        ratio = 800 / image.width
        image = image.resize((800, int(image.height * ratio)))
    img_np = np.array(image)

    # Run Inference & Measure Time
    start_time = time.time()
    results = model.predict(source=img_np, conf=conf_threshold, imgsz=640, verbose=False)
    inference_time_ms = (time.time() - start_time) * 1000
    res = results[0]
    boxes = res.boxes

    # Top KPI Metrics Row
    m1, m2, m3, m4 = st.columns(4)
    status = "PASS ✅" if len(boxes) == 0 else "FAIL ❌"
    m1.metric("Inspection Status", status)
    m2.metric("Defects Detected", f"{len(boxes)}")
    m3.metric("Inference Time", f"{inference_time_ms:.1f} ms")
    m4.metric("Image Resolution", f"{img_np.shape[1]} × {img_np.shape[0]}")

    st.markdown("---")

    # Navigation Tabs
    tab1, tab2, tab3 = st.tabs([
        "🤖 Defect Detection (YOLOv8)",
        "🧪 Image Processing Pipeline (OpenCV)",
        "📊 Analytics & Report"
    ])

    # ---------------- TAB 1: YOLOv8 DETECTION ----------------
    with tab1:
        plotted_bgr = res.plot()
        plotted_rgb = cv2.cvtColor(plotted_bgr, cv2.COLOR_BGR2RGB)

        col1, col2 = st.columns(2)
        with col1:
            st.subheader("Original PCB Image")
            st.image(image, width="stretch")
        with col2:
            st.subheader("Detection Output (YOLOv8)")
            st.image(plotted_rgb, width="stretch")

        # Download Button for Annotated Image
        _, encoded_img = cv2.imencode(".jpg", plotted_bgr)
        st.download_button(
            label="📥 Download Annotated Result (JPG)",
            data=encoded_img.tobytes(),
            file_name="pcb_detection_result.jpg",
            mime="image/jpeg"
        )

    # ---------------- TAB 2: OPENCV PIPELINE ----------------
with tab2:
    st.subheader("Classical Spatial Filtering Pipeline (Course Curriculum)")
    
    # تحويل الصورة للرمادي أولاً لتطبيق الفلاتر المكانية
    gray = cv2.cvtColor(img_np, cv2.COLOR_RGB2GRAY)
    
    # 1. Gaussian Filter (Linear Smoothing)
    gaussian_out = cv2.GaussianBlur(gray, (kernel_size, kernel_size), 0)
    
    # 2. Median Filter (Non-Linear Noise Removal)
    median_out = cv2.medianBlur(gray, kernel_size)
    
    # 3. Sobel Filter (1st-Order Derivative Edge Detection)
    sobel_x = cv2.Sobel(gaussian_out, cv2.CV_64F, 1, 0, ksize=sobel_ksize)
    sobel_y = cv2.Sobel(gaussian_out, cv2.CV_64F, 0, 1, ksize=sobel_ksize)
    sobel_out = cv2.convertScaleAbs(cv2.magnitude(sobel_x, sobel_y))
    
    # 4. Laplacian Filter (2nd-Order Derivative Sharpening/Edges)
    laplacian_raw = cv2.Laplacian(gaussian_out, cv2.CV_64F, ksize=3)
    laplacian_out = cv2.convertScaleAbs(laplacian_raw)
 c1, c2 = st.columns(2)
        with c1:
            st.image(gaussian_out, caption=f"1. Gaussian Filter (Kernel={kernel_size}x{kernel_size})", use_container_width=True)
            st.image(sobel_out, caption=f"3. Sobel Filter (1st Derivative, k={sobel_ksize})", use_container_width=True)
        with c2:
            st.image(median_out, caption=f"2. Median Filter (Non-Linear, Kernel={kernel_size}x{kernel_size})", use_container_width=True)
            st.image(laplacian_out, caption="4. Laplacian Filter (2nd Derivative)", use_container_width=True)

    # ---------------- TAB 3: ANALYTICS & REPORT ----------------
    with tab3:
        if len(boxes) == 0:
            st.success("All clear! No defects were detected on this PCB board.")
        else:
            st.subheader("Detected Defects Summary")
            data = []
            for box in boxes:
                cls_id = int(box.cls[0])
                cls_name = model.names[cls_id]
                conf = float(box.conf[0])
                xyxy = [round(float(x), 1) for x in box.xyxy[0]]
                data.append({
                    "Defect Type": cls_name,
                    "Confidence (%)": round(conf * 100, 2),
                    "Bounding Box (x1, y1, x2, y2)": str(xyxy)
                })

            df = pd.DataFrame(data)
            chart_col, table_col = st.columns([1, 1.5])

            with chart_col:
                st.write("**Defect Count by Class**")
                st.bar_chart(df["Defect Type"].value_counts())

            with table_col:
                st.write("**Detailed Defect Log**")
                st.dataframe(df, width="stretch")

            # Export CSV
            csv_data = df.to_csv(index=False).encode("utf-8")
            st.download_button(
                label="📥 Download Defect Log (CSV)",
                data=csv_data,
                file_name="pcb_defect_report.csv",
                mime="text/csv"
            )
else:
    st.info("👆 Please upload a clean PCB image above to run real-time defect inspection and image processing.")
