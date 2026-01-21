"""
TranslateGemma Demo Application
-------------------------------

A Gradio-based interface for the TranslateGemma model suite, demonstrating:
1. Bidirectional text translation (focusing on African languages).
2. Zero-shot image translation.
3. Multimodal guided extraction and translation using Gemma 3.

Models:
- Translation: google/translategemma-4b-it
- Vision/Extraction: google/gemma-3-4b-it

Usage:
    python demoapp.py

Requirements:
    - transformers>=4.48.0
    - torch
    - gradio
    - bitsandbytes (optional, for quantization)
    - accelerate
Most of the code is Gemini-CLI generated. 
"""


import gradio as gr
import torch
from transformers import AutoTokenizer, AutoModelForImageTextToText, BitsAndBytesConfig, AutoProcessor
from PIL import Image
import os
import traceback

# --- Model Loading and Setup ---
DEVICE = "cuda" if torch.cuda.is_available() else "cpu"
print(f"Using device: {DEVICE}")

# --- Language Definitions (Based on Technical Report Table 5) ---
CORE_AFRICAN_LANGUAGES = {
    "Afrikaans": "af", "Amharic": "am", "Bambara": "bm", "Bemba": "bem", 
    "Ewe": "ee", "Fulani": "ff", "Hausa": "ha", "Igbo": "ig", 
    "Kinyarwanda": "rw", "Lingala": "ln", "Luba-Katanga": "lu", "Luganda": "lg", 
    "Malagasy": "mg", "Nyanja (Chichewa)": "ny", "Oromo": "om", "Rundi": "rn", 
    "Sango": "sg", "Shona": "sn", "Somali": "so", "Swahili": "sw", 
    "Swati": "ss", "Tigrinya": "ti", "Tswana": "tn", "Tsonga": "ts", 
    "Venda": "ve", "Wolof": "wo", "Xhosa": "xh", "Yoruba": "yo", "Zulu": "zu"
}

# Major world languages for translation pairs
WORLD_LANGUAGES = {
    "English": "en", "French": "fr", "Portuguese": "pt", 
    "Spanish": "es", "Arabic": "ar", "Chinese": "zh"
}

# Combined for Dropdowns (Sorted)
ALL_LANG_CHOICES = sorted([(k, v) for k, v in CORE_AFRICAN_LANGUAGES.items()]) + \
                   sorted([(k, v) for k, v in WORLD_LANGUAGES.items()])

# --- Shared Configuration ---
# Quantization options can be added here if needed for memory constrained environments.
# bnb_config = BitsAndBytesConfig(...)

# Load TranslateGemma 4B
print("Loading TranslateGemma 4B...")
translate_model = None
translate_processor = None

try:
    translate_model_id = "google/translategemma-4b-it"
    translate_model = AutoModelForImageTextToText.from_pretrained(
        translate_model_id,
        # quantization_config=bnb_config, 
        device_map="auto",
        torch_dtype=torch.bfloat16
    )
    translate_processor = AutoProcessor.from_pretrained(translate_model_id)
    print("TranslateGemma Model loaded successfully.")
except Exception as e:
    print(f"Error loading TranslateGemma: {e}")
    traceback.print_exc()

# Load Gemma 3 4B
print("Loading Gemma 3 4B...")
gemma3_model = None
gemma3_processor = None

try:
    gemma3_model_id = "google/gemma-3-4b-it"
    gemma3_model = AutoModelForImageTextToText.from_pretrained(
        gemma3_model_id,
        # quantization_config=bnb_config,
        device_map="auto",
        torch_dtype=torch.bfloat16
    )
    gemma3_processor = AutoProcessor.from_pretrained(gemma3_model_id)
    print("Gemma 3 4B loaded successfully.")
except Exception as e:
    print(f"Error loading Gemma 3: {e}")
    traceback.print_exc()


# --- Core Functions ---

def run_inference(model, processor, messages, max_new_tokens=512):
    """Helper to run inference consistently"""
    try:
        inputs = processor.apply_chat_template(
            messages,
            add_generation_prompt=True,
            tokenize=True,
            return_dict=True,
            return_tensors="pt",
        )
        
        # Ensure inputs are on the correct device
        target_device = model.device
        inputs = {k: v.to(target_device) for k, v in inputs.items()}
        
        # Cast pixel_values if present to match model dtype
        if "pixel_values" in inputs:
            inputs["pixel_values"] = inputs["pixel_values"].to(dtype=torch.bfloat16)

        with torch.no_grad():
            outputs = model.generate(
                **inputs, 
                max_new_tokens=max_new_tokens,
                do_sample=True,
                temperature=0.1
            )
            
        input_len = inputs["input_ids"].shape[1]
        decoded = processor.batch_decode(outputs[:, input_len:], skip_special_tokens=True)[0]
        return decoded.strip()
        
    except Exception as e:
        print(f"Inference Error: {e}")
        traceback.print_exc()
        return f"Error: {e}"

def translate_text(text, source_code, target_code):
    if not translate_model:
        return "Model not loaded."
    
    print(f"DEBUG: Translating '{text}' ({source_code}->{target_code})")
    
    messages = [{"role": "user", "content": [{"type": "text", "source_lang_code": source_code, "target_lang_code": target_code, "text": text}]}]
    
    return run_inference(translate_model, translate_processor, messages)

def translate_image(image, source_code, target_code):
    if not translate_model:
        return "Model not loaded."
    
    messages = [{"role": "user", "content": [{"type": "image", "source_lang_code": source_code, "target_lang_code": target_code, "image": image}]}]
    
    return run_inference(translate_model, translate_processor, messages, max_new_tokens=300)

def guided_extraction_translate(image, extraction_prompt, target_lang_code):
    if not gemma3_model:
        return "Gemma 3 Model not loaded (required for extraction)."
        
    # Use Gemma 3 for extraction. 
    # We treat it as a "transcription" or "extraction" request.
    strict_prompt = f"{extraction_prompt}\n\nPlease transcribe or extract the text from the image exactly as it appears. Output ONLY the extracted text. Do not add any conversational text or introductions."
    messages = [{
        "role": "user", 
        "content": [
            {"type": "image", "image": image},
            {"type": "text", "text": strict_prompt}
        ]
    }]
    
    extracted = run_inference(gemma3_model, gemma3_processor, messages, max_new_tokens=256)
    return extracted

def full_guided_pipeline(image, extraction_prompt, source_code, target_code):
    extracted = guided_extraction_translate(image, extraction_prompt, target_code)
    if "Error" in extracted:
        return extracted, "Failed"
        
    translated = translate_text(extracted, source_code, target_code)
    return extracted, translated

# --- UI Layout ---

with gr.Blocks(title="TranslateGemma Demo") as demo:
    with gr.Row():
        with gr.Column(scale=3):
            gr.Markdown("# 🌍 TranslateGemma: Demo")
            gr.Markdown(
                "An interactive demonstration of **TranslateGemma-4B-IT**"
            )
        with gr.Column(scale=1):
            gr.Markdown(
                """
                **Technical Report:** [arXiv:2601.09012](https://arxiv.org/abs/2601.09012)  
                **Model:** `google/translategemma-4b-it` (Unquantized bfloat16)  
                **Architecture:** Gemma 3 (Multimodal)
                """
            )
    
    with gr.Tabs():
        with gr.Tab("📝 Text Translation"):
            gr.Markdown("### Bidirectional Text Translation")
            with gr.Row():
                src_lang = gr.Dropdown(choices=ALL_LANG_CHOICES, value="en", label="Source Language")
                tgt_lang = gr.Dropdown(choices=ALL_LANG_CHOICES, value="sw", label="Target Language")
            
            with gr.Row():
                txt_input = gr.Textbox(lines=4, label="Input Text", placeholder="Enter text here...")
                txt_output = gr.Textbox(lines=4, label="Translation", interactive=False)
                
            btn_translate = gr.Button("Translate", variant="primary")
            btn_translate.click(translate_text, inputs=[txt_input, src_lang, tgt_lang], outputs=txt_output)
            
            gr.Examples(
                examples=[
                    ["Hello, how are you doing today?", "en", "sw"],
                    ["Artificial intelligence is transforming Africa.", "en", "yo"],
                    ["Ubumwe n'ubwiyunge ni inkingi y'iterambere.", "rw", "en"],
                ],
                inputs=[txt_input, src_lang, tgt_lang],
                label="Quick Examples"
            )

        with gr.Tab("🖼️ Image Translation"):
            gr.Markdown("### Zero-Shot Image Translation")
            gr.Markdown("_Upload an image containing text (e.g., signs, menus) to translate it directly._")
            with gr.Row():
                img_src = gr.Dropdown(choices=ALL_LANG_CHOICES, value="sw", label="Source Language (in Image)")
                img_tgt = gr.Dropdown(choices=ALL_LANG_CHOICES, value="en", label="Target Language")
            
            with gr.Row():
                img_in = gr.Image(type="pil", label="Input Image", height=300)
                img_out = gr.Textbox(lines=4, label="Translation", interactive=False)
                
            btn_img = gr.Button("Translate Image", variant="primary")
            btn_img.click(translate_image, inputs=[img_in, img_src, img_tgt], outputs=img_out)

        with gr.Tab("📑 Document Extraction"):
            gr.Markdown("### Guided Extraction & Translation (Hybrid Pipeline)")
            gr.Markdown(
                """
                _This tab uses a **two-step pipeline**:_
                1. **Gemma 3 4B** (Multimodal) extracts the specific text you've requested from the image.
                2. **TranslateGemma-4B** translates that extracted text into your target language.
                """
            )
            
            with gr.Row():
                g_src = gr.Dropdown(choices=ALL_LANG_CHOICES, value="sw", label="Source Language")
                g_tgt = gr.Dropdown(choices=ALL_LANG_CHOICES, value="en", label="Target Language")
            
            g_prompt = gr.Textbox(label="Extraction Prompt", value="Extract the main headline", placeholder="e.g. 'Extract the first paragraph'")
            
            with gr.Row():
                g_img = gr.Image(type="pil", label="Document Image", height=400)
                with gr.Column():
                    g_ext = gr.Textbox(lines=5, label="Extracted Text (via Gemma 3)", interactive=False)
                    g_trans = gr.Textbox(lines=5, label="Translated Text (via TranslateGemma)", interactive=False)
            
            btn_guide = gr.Button("Extract & Translate", variant="primary")
            btn_guide.click(full_guided_pipeline, inputs=[g_img, g_prompt, g_src, g_tgt], outputs=[g_ext, g_trans])

    with gr.Accordion("⚙️ System & Model Details", open=False):
        gr.Markdown(
            """
            *   **Translation Model**: `google/translategemma-4b-it` (Unquantized bfloat16).
            *   **Vision/Extraction Model**: `google/gemma-3-4b-it` (Unquantized bfloat16).
            *   **Architecture**: Both models are based on the **Gemma 3** multimodal architecture.
            *   **Hybrid Workflow**: We leverage Gemma 3's general-purpose vision capabilities for OCR/Extraction and TranslateGemma's specialized tuning for high-fidelity African language translation.
            """
        )

if __name__ == "__main__":
    # Theme passed to launch() as per Gradio 6.0 warnings
    demo.launch(server_name="0.0.0.0", server_port=7860)
