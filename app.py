import os
import gradio as gr
import torch
from transformers import AutoTokenizer, AutoModelForCausalLM, BitsAndBytesConfig
from peft import PeftModel

# ── Config ────────────────────────────────────────────────────
HF_TOKEN        = os.environ.get("HF_TOKEN")
BASE_MODEL_ID   = "unsloth/Meta-Llama-3.1-8B-Instruct-bnb-4bit"
# Set to your HuggingFace adapter repo, e.g. "username/your-adapter-name"
FINETUNED_REPO  = os.environ.get("FINETUNED_REPO", "YOUR_HF_USERNAME/YOUR_ADAPTER_REPO")
MAX_NEW_TOKENS  = 1024
DEVICE          = "cuda" if torch.cuda.is_available() else "cpu"

print(f"🖥  Running on: {DEVICE}")

bnb_config = BitsAndBytesConfig(
    load_in_4bit              = True,
    bnb_4bit_quant_type       = "nf4",
    bnb_4bit_compute_dtype    = torch.float16,
    bnb_4bit_use_double_quant = True,
)

print("⏳ Loading tokenizer...")
tokenizer = AutoTokenizer.from_pretrained(BASE_MODEL_ID, token=HF_TOKEN)
tokenizer.pad_token = tokenizer.eos_token
print("✅ Tokenizer loaded")

print("⏳ Loading base model...")
base_model = AutoModelForCausalLM.from_pretrained(
    BASE_MODEL_ID,
    token               = HF_TOKEN,
    quantization_config = bnb_config,
    device_map          = "auto",
)
print("✅ Base model loaded")

print("⏳ Loading fine-tuned model...")
ft_base = AutoModelForCausalLM.from_pretrained(
    BASE_MODEL_ID,
    token               = HF_TOKEN,
    quantization_config = bnb_config,
    device_map          = "auto",
)
finetuned_model = PeftModel.from_pretrained(ft_base, FINETUNED_REPO, token=HF_TOKEN)
print("✅ Fine-tuned model loaded")
print("🚀 Both models ready!")

# ── Inference ─────────────────────────────────────────────────
def build_prompt(question: str) -> str:
    system = (
        "You are a senior pharmaceutical regulatory affairs expert specializing in "
        "FDA regulations, 21 CFR Parts 210/211, ICH guidelines, GMP compliance, "
        "and pharmaceutical quality systems."
    )
    return (
        f"<|begin_of_text|>"
        f"<|start_header_id|>system<|end_header_id|>\n{system}<|eot_id|>"
        f"<|start_header_id|>user<|end_header_id|>\n{question}<|eot_id|>"
        f"<|start_header_id|>assistant<|end_header_id|>\n"
    )

def generate(model, question: str) -> str:
    prompt = build_prompt(question)
    inputs = tokenizer(prompt, return_tensors="pt", truncation=True, max_length=600).to(DEVICE)
    with torch.no_grad():
        out = model.generate(
            **inputs,
            max_new_tokens     = MAX_NEW_TOKENS,
            temperature        = 0.1,
            do_sample          = True,
            repetition_penalty = 1.1,
            pad_token_id       = tokenizer.eos_token_id,
        )
    new_tokens = out[0][inputs["input_ids"].shape[1]:]
    return tokenizer.decode(new_tokens, skip_special_tokens=True).strip()

def compare(question: str):
    if not question.strip():
        return "⚠️ Please enter a question.", "⚠️ Please enter a question."
    return generate(base_model, question), generate(finetuned_model, question)

# ── Examples ──────────────────────────────────────────────────
EXAMPLES = [
    ["What is the endotoxin limit for Water for Injection per USP?"],
    ["What are GMP requirements for equipment cleaning under 21 CFR 211.67?"],
    ["Define CAPA and explain its regulatory requirements in pharmaceutical GMP."],
    ["What records are required in a pharmaceutical batch record per 21 CFR 211.188?"],
    ["Explain FDA process validation requirements per the 2011 guidance."],
]

# ── UI ────────────────────────────────────────────────────────
CSS = """
body { background: #0a0a0a; }
.gradio-container { background: #0a0a0a; font-family: 'Inter', monospace; }
.header { text-align: center; padding: 20px; }
.header h1 { color: #00ff88; font-size: 2rem; font-weight: 700; letter-spacing: -1px; }
.header p  { color: #888; font-size: 0.95rem; }
"""

with gr.Blocks() as demo:

    gr.HTML("""
        <div class="header">
            <h1>🧬 Pharma Compliance LLM: Base vs Fine-Tuned</h1>
            <p>
                Base: <b>LLaMA-3.1-8B-Instruct</b> vs
                Fine-tuned: <b>QLoRA on 14,400 FDA/GMP samples</b>
            </p>
            <p style="color:#555; font-size:0.8rem;">
                Model: YOUR_HF_USERNAME/YOUR_ADAPTER_REPO ·
                Train loss: 0.021 · A100 40GB · Unsloth · 14,400 samples
            </p>
        </div>
    """)

    with gr.Row():
        question_input = gr.Textbox(
            label       = "Ask a pharmaceutical / FDA compliance question",
            placeholder = "e.g. What are GMP requirements for equipment cleaning under 21 CFR 211.67?",
            lines       = 3,
        )

    with gr.Row():
        submit_btn = gr.Button("⚡ Compare Models", variant="primary")
        clear_btn  = gr.Button("🗑 Clear", variant="secondary")

    with gr.Row():
        with gr.Column():
            gr.HTML('<p style="color:#ff6b6b; font-weight:700;">🔴 Base LLaMA-3.1-8B (no fine-tuning)</p>')
            base_output = gr.Textbox(label="", lines=20)
        with gr.Column():
            gr.HTML('<p style="color:#00ff88; font-weight:700;">🟢 Fine-tuned on FDA/GMP (QLoRA)</p>')
            ft_output = gr.Textbox(label="", lines=20)

    gr.Examples(examples=EXAMPLES, inputs=question_input, label="📋 Example questions")

    gr.HTML("""
        <div style="text-align:center; color:#555; font-size:0.8rem; padding:20px;">
            Replace links below with your HuggingFace model and W&amp;B run URLs ·
            <a href="https://huggingface.co/YOUR_HF_USERNAME/YOUR_ADAPTER_REPO"
               target="_blank" style="color:#00ff88;">HuggingFace Model</a> ·
            <a href="https://wandb.ai/YOUR_WANDB_ENTITY/YOUR_WANDB_PROJECT"
               target="_blank" style="color:#00ff88;">W&amp;B Training Run</a>
        </div>
    """)

    submit_btn.click(fn=compare, inputs=question_input, outputs=[base_output, ft_output])
    clear_btn.click(fn=lambda: ("", "", ""), outputs=[question_input, base_output, ft_output])

demo.launch(
    css   = CSS,
    theme = gr.themes.Base(),
)