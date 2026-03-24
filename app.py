import gradio as gr
from transformers import AutoTokenizer, AutoModelForCausalLM
import torch

MODEL_ID = "Qwen/Qwen3-Coder-Next"

print(f"Loading model {MODEL_ID} — this may take a while…")
tokenizer = AutoTokenizer.from_pretrained(MODEL_ID)
model = AutoModelForCausalLM.from_pretrained(
    MODEL_ID,
    device_map="auto",
    torch_dtype=torch.float16
)

def generate_response(prompt):
    inputs = tokenizer(prompt, return_tensors="pt").to(model.device)
    outputs = model.generate(**inputs, max_new_tokens=512)
    return tokenizer.decode(outputs[0], skip_special_tokens=True)

with gr.Blocks() as demo:
    gr.Markdown("# Qwen3-Coder-Next — Coding Assistant")
    user = gr.Textbox(label="Prompt")
    out = gr.Textbox(label="Response")
    user.submit(generate_response, inputs=user, outputs=out)
    gr.Button("Submit").click(generate_response, inputs=user, outputs=out)

demo.launch(server_name="0.0.0.0", server_port=8080)
