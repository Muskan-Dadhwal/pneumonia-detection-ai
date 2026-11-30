import gradio as gr
import tensorflow as tf
import numpy as np
from tensorflow.keras.preprocessing import image

# Keep xrays_pneumonia.keras in the same folder as this app.py.
MODEL_PATH = "xrays_pneumonia.keras"
model = tf.keras.models.load_model(MODEL_PATH)
CLASS_NAMES = ["NORMAL", "PNEUMONIA"]


def predict_xray(img):
    if img is None:
        empty_scores = {"NORMAL": 0, "PNEUMONIA": 0}
        empty_html = """<div class='empty-state'><div class='empty-icon'>🩻</div>
        <h3>Your analysis will appear here</h3><p>Upload an X-ray, then click Analyze image.</p></div>"""
        return "### No image uploaded\nUpload a chest X-ray to begin.", empty_html



    # Model preprocessing: resize, normalize, and add batch dimension.
    resized = img.convert("RGB").resize((224, 224))
    array = image.img_to_array(resized) / 255.0
    array = np.expand_dims(array, axis=0)
    prediction = model.predict(array, verbose=0)[0]


    normal_score = float(prediction[0]) * 100
    pneumonia_score = float(prediction[1]) * 100
    predicted_class = CLASS_NAMES[int(np.argmax(prediction))]
    confidence = float(np.max(prediction)) * 100


    if predicted_class == "PNEUMONIA":
        status_class = "alert"
        icon = "⚠️"
        headline = "Pneumonia pattern predicted"
        summary = "The model predicted the pneumonia class. Consider professional medical review."
        markdown = f"## ⚠️ Pneumonia pattern predicted\n\nModel confidence: **{confidence:.1f}%**. This is an AI prediction, not a diagnosis."
    else:
        status_class = "healthy"
        icon = "✓"
        headline = "Normal pattern predicted"
        summary = "The model predicted the normal class. A normal result does not rule out illness."
        markdown = f"## ✅ Normal pattern predicted\n\nModel confidence: **{confidence:.1f}%**. This is not a medical diagnosis."

    html = f"""
    <div class='report-card {status_class} result-animate'>
      <div class='report-top'><span class='report-icon'>{icon}</span><div>
        <span class='eyebrow'>MODEL RESULT</span><h2>{headline}</h2></div></div>
      <div class='confidence-head'><span>Top-class confidence</span><strong>{confidence:.1f}%</strong></div>
      <div class='bar-track'><div class='bar-fill {status_class}' style='width:{confidence:.1f}%'></div></div>
      <p class='report-summary'>{summary}</p>
      <div class='score-grid'>
        <div class='score-card'><div class='score-label'><span>🟢 Normal</span><b>{normal_score:.1f}%</b></div>
          <div class='score-track'><div class='score-fill normal-fill' style='width:{normal_score:.1f}%'></div></div></div>
        <div class='score-card'><div class='score-label'><span>🟠 Pneumonia</span><b>{pneumonia_score:.1f}%</b></div>
          <div class='score-track'><div class='score-fill pneumonia-fill' style='width:{pneumonia_score:.1f}%'></div></div></div>
      </div>
      <div class='disclaimer-mini'>ℹ️ Confidence scores reflect the model output—not the probability of disease.</div>
    </div>"""
    return markdown, html



EMPTY_REPORT = """<div class='empty-state'><div class='empty-icon'>🩻</div>
<h3>Your analysis will appear here</h3><p>Upload an X-ray, then click Analyze image.</p></div>"""


LIGHT_CSS = """<style>
:root { color-scheme: light; }body, .gradio-container {background:#f4f7fb !important;color:#17283c !important;}
.gradio-container {max-width:1500px !important;}
#hero {background:linear-gradient(120deg,#12243b,#16647a);padding:30px 34px;border-radius:24px;color:#fff;margin-bottom:14px;box-shadow:0 12px 34px rgba(20,48,75,.14);}
#hero h1,#hero p {color:#fff !important;} #hero h1{font-size:clamp(25px,3vw,36px);margin:0 0 8px;} #hero p{margin:0;line-height:1.65;color:#dcecf6 !important;}
#sidebar,#upload-panel,#results-panel,#about-panel {background:#fff !important;color:#17283c !important;border:1px solid #e0e8f0 !important;border-radius:20px !important;padding:18px !important;box-shadow:0 8px 24px rgba(20,45,70,.05);}
#sidebar, #sidebar * ,#upload-panel *,#results-panel *,#about-panel * {color:#17283c !important;}
#sidebar .nav-tile {background:#f1f6fa !important;border:1px solid #e4edf4;border-radius:12px;padding:12px;margin:8px 0;color:#31536a !important;}
#sidebar button,#theme-btn {background:#34465d !important;color:#fff !important;border:0 !important;border-radius:12px !important;}
#sidebar button * ,#theme-btn * {color:#fff !important;}
#analyze-btn {background:linear-gradient(90deg,#087f8c,#119a9c) !important;color:white !important;border:0 !important;border-radius:13px !important;font-weight:800 !important;}
#analyze-btn:hover {filter:brightness(1.05);transform:translateY(-1px);transition:.2s;}
#clear-btn {border-radius:12px !important;}
#upload-panel,#results-panel,#about-panel {scroll-margin-top:20px;}
.empty-state {padding:30px 18px;text-align:center;border:1px dashed #c9d7e3;border-radius:18px;background:#f8fbfd;color:#5e7488;}
.empty-state h3 {color:#284258 !important;margin:8px 0;} .empty-state p{color:#61798c !important;} .empty-icon{font-size:36px;}
.report-card {padding:22px;border-radius:18px;border:1px solid #e0e8ef;background:#fff;color:#1b2d3e;}
.report-card.alert{border-left:5px solid #e5a13d;} .report-card.healthy{border-left:5px solid #1aa182;}
.report-top{display:flex;align-items:center;gap:13px;margin-bottom:20px;}.report-icon{font-size:27px;}.eyebrow{font-size:11px;letter-spacing:1.5px;color:#74889a !important;font-weight:800;}.report-top h2{font-size:20px;margin:4px 0;color:#1c3042 !important;}
.confidence-head{display:flex;justify-content:space-between;align-items:center;color:#516a7e !important;font-size:13px;margin-bottom:8px;}.confidence-head strong{font-size:26px;color:#1b3043 !important;}
.bar-track,.score-track{height:9px;background:#e8eef4;border-radius:99px;overflow:hidden;}.bar-fill{height:100%;border-radius:99px;animation:grow .85s ease-out;}.bar-fill.alert{background:linear-gradient(90deg,#f1bd67,#dd8533);}.bar-fill.healthy{background:linear-gradient(90deg,#6ed2b0,#159778);}
.report-summary{color:#60778a !important;line-height:1.6;margin:14px 0 18px;}.score-grid{display:grid;grid-template-columns:1fr 1fr;gap:12px;}.score-card{background:#f3f7fa;border:1px solid #e7eef4;border-radius:13px;padding:13px;}.score-label{display:flex;justify-content:space-between;gap:8px;color:#39566b !important;font-size:13px;margin-bottom:9px;}.score-label span{color:#39566b !important;}.score-label b{color:#20374b !important;font-weight:800;}.score-track{height:6px;}.score-fill{height:100%;border-radius:99px;animation:grow .85s ease-out;}.normal-fill{background:#159778;}.pneumonia-fill{background:#df943c;}.disclaimer-mini{margin-top:16px;font-size:12px;line-height:1.5;color:#718496 !important;background:#f6f9fb;border-radius:10px;padding:10px;}
#footer-note{text-align:center;color:#718496 !important;font-size:12px;padding:10px;}
@keyframes grow{from{width:0;}to{width:var(--final-width,100%);}} @keyframes pop{from{opacity:0;transform:translateY(12px);}to{opacity:1;transform:translateY(0);}}.result-animate{animation:pop .4s ease-out;}
@media(max-width:800px){.score-grid{grid-template-columns:1fr;}#hero{padding:22px;}}
</style>"""

DARK_CSS = """<style>
:root { color-scheme: dark; }
body, .gradio-container {background:#0b1220 !important;color:#e7eef7 !important;}
.gradio-container {max-width:1500px !important;}
#hero {background:linear-gradient(120deg,#101b2d,#17465b);padding:30px 34px;border-radius:24px;color:#fff;margin-bottom:14px;box-shadow:0 12px 34px rgba(0,0,0,.2);}
#hero h1,#hero p{color:#fff !important;} #hero h1{font-size:clamp(25px,3vw,36px);margin:0 0 8px;}#hero p{margin:0;line-height:1.65;color:#d8e8f4 !important;}
#sidebar,#upload-panel,#results-panel,#about-panel {background:#131e2e !important;color:#e7eef7 !important;border:1px solid #29384c !important;border-radius:20px !important;padding:18px !important;box-shadow:0 8px 24px rgba(0,0,0,.18);}
#sidebar *,#upload-panel *,#results-panel *,#about-panel *{color:#e7eef7 !important;}
#sidebar .nav-tile{background:#1b2a3e !important;border:1px solid #293b50;border-radius:12px;padding:12px;margin:8px 0;color:#c3d4e5 !important;}
#sidebar button,#theme-btn{background:#34465d !important;color:#fff !important;border:0 !important;border-radius:12px !important;}
#sidebar button *,#theme-btn *{color:#fff !important;}
#analyze-btn{background:linear-gradient(90deg,#087f8c,#119a9c) !important;color:#fff !important;border:0 !important;border-radius:13px !important;font-weight:800 !important;}
#analyze-btn:hover{filter:brightness(1.08);transform:translateY(-1px);transition:.2s;}
#clear-btn{border-radius:12px !important;}
.empty-state{padding:30px 18px;text-align:center;border:1px dashed #40536a;border-radius:18px;background:#172436;color:#afc2d4 !important;}.empty-state h3{color:#e7eef7 !important;margin:8px 0;}.empty-state p{color:#afc2d4 !important;}.empty-icon{font-size:36px;}
.report-card{padding:22px;border-radius:18px;border:1px solid #2b4056;background:#172436;color:#e7eef7 !important;}.report-card.alert{border-left:5px solid #e5a13d;}.report-card.healthy{border-left:5px solid #1aa182;}
.report-top{display:flex;align-items:center;gap:13px;margin-bottom:20px;}.report-icon{font-size:27px;}.eyebrow{font-size:11px;letter-spacing:1.5px;color:#a8bbce !important;font-weight:800;}.report-top h2{font-size:20px;margin:4px 0;color:#e7eef7 !important;}
.confidence-head{display:flex;justify-content:space-between;align-items:center;color:#b5c8da !important;font-size:13px;margin-bottom:8px;}.confidence-head strong{font-size:26px;color:#f0f6fc !important;}.bar-track,.score-track{height:9px;background:#2b4056;border-radius:99px;overflow:hidden;}.bar-fill{height:100%;border-radius:99px;animation:grow .85s ease-out;}.bar-fill.alert{background:linear-gradient(90deg,#f1bd67,#dd8533);}.bar-fill.healthy{background:linear-gradient(90deg,#6ed2b0,#159778);}
.report-summary{color:#b4c8da !important;line-height:1.6;margin:14px 0 18px;}.score-grid{display:grid;grid-template-columns:1fr 1fr;gap:12px;}.score-card{background:#1b2a3e;border:1px solid #2b4056;border-radius:13px;padding:13px;}.score-label{display:flex;justify-content:space-between;gap:8px;color:#e6f0fa !important;font-size:13px;margin-bottom:9px;}.score-label span{color:#e6f0fa !important;}.score-label b{color:#ffffff !important;font-weight:800;}.score-track{height:6px;}.score-fill{height:100%;border-radius:99px;animation:grow .85s ease-out;}.normal-fill{background:#159778;}.pneumonia-fill{background:#df943c;}.disclaimer-mini{margin-top:16px;font-size:12px;line-height:1.5;color:#afc2d4 !important;background:#1b2a3e;border-radius:10px;padding:10px;}
#footer-note{text-align:center;color:#a9bdcf !important;font-size:12px;padding:10px;}
@keyframes grow{from{width:0;}to{width:var(--final-width,100%);}} @keyframes pop{from{opacity:0;transform:translateY(12px);}to{opacity:1;transform:translateY(0);}}.result-animate{animation:pop .4s ease-out;}
@media(max-width:800px){.score-grid{grid-template-columns:1fr;}#hero{padding:22px;}}
</style>"""

with gr.Blocks(theme=gr.themes.Soft(), css=LIGHT_CSS, title="Pneumonia Detection AI | X-ray Lab") as demo:
    theme_state = gr.State(False)
    theme_css = gr.HTML(visible=True, elem_id="theme-css")
    with gr.Row():
        with gr.Column(scale=1, min_width=230, elem_id="sidebar"):
            gr.Markdown("## 🫁 X-ray Lab")
            gr.Markdown("AI screening workspace")
            theme_button = gr.Button("🌙 Switch to dark mode", elem_id="theme-btn")
            gr.Markdown("---")
            gr.Markdown("### 🧭 Workspace")
            gr.HTML("<div class='nav-tile'>📊 <b>Overview</b><br><small>Screening workspace</small></div><div class='nav-tile'>🩻 <b>Image analysis</b><br><small>Upload and inspect X-rays</small></div><div class='nav-tile'>📈 <b>Model scores</b><br><small>Class confidence details</small></div>")
            gr.Markdown("### ℹ️ About this tool")
            gr.Markdown("A learning demo that classifies chest X-ray images into two model classes.")
        with gr.Column(scale=4):
            gr.HTML("<div id='hero'><h1>🫁 Pneumonia Detection AI</h1><p>AI-assisted chest X-ray screening demo · Upload an image to view the model prediction and confidence scores.</p></div>")
            with gr.Row(equal_height=True):
                with gr.Column(scale=1, elem_id="upload-panel"):
                    gr.Markdown("### 📤 Image upload")
                    image_input = gr.Image(type="pil", label="Chest X-ray", height=340)
                    gr.Markdown("*For best results, use a clear chest X-ray image.*")
                    analyze_button = gr.Button("🔍 Analyze image", variant="primary", elem_id="analyze-btn")
                    clear_button = gr.Button("🧹 Clear image and results", elem_id="clear-btn")
                with gr.Column(scale=1, elem_id="results-panel"):
                    gr.Markdown("### 🧪 Analysis report")
                    result_text = gr.Markdown("Upload an image and select **Analyze image** to begin.")
                    report_output = gr.HTML(EMPTY_REPORT)
            with gr.Column(elem_id="about-panel"):
                gr.Markdown("### 🛡️ Responsible use")
                gr.Markdown("This is an educational AI demo, not a diagnostic tool. Confidence scores are not medical probabilities. Consult a qualified healthcare professional for medical interpretation.")
            gr.HTML("<div id='footer-note'>Educational demonstration only · Not a medical diagnosis or substitute for radiologist review.</div>")


    def toggle_theme(is_dark):
        new_dark = not is_dark
        return (DARK_CSS if new_dark else LIGHT_CSS, new_dark,
                "☀️ Switch to light mode" if new_dark else "🌙 Switch to dark mode")


    theme_button.click(toggle_theme, inputs=theme_state, outputs=[theme_css, theme_state, theme_button])
    analyze_button.click(predict_xray, inputs=image_input, outputs=[result_text, report_output], show_progress="full")
    clear_button.click(lambda: (None, "Upload an image and select **Analyze image** to begin.", EMPTY_REPORT),
                       outputs=[image_input, result_text, report_output])

demo.queue().launch()
