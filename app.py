import gradio as gr
from transformers import AutoTokenizer, AutoModelForCausalLM
import torch

MODEL_ID = "openai/gpt-oss-3b"
ASSISTANT_NAME = "CrywereGPT"

tokenizer = AutoTokenizer.from_pretrained(MODEL_ID, use_fast=False)
model = AutoModelForCausalLM.from_pretrained(MODEL_ID, device_map="auto")

# System message for personality
system_prompt = f"You are a helpful AI assistant named {ASSISTANT_NAME}."

def chat(user_input, chat_history, temperature, max_tokens, user_name):
    # Build prompt with system message + conversation history
    history_text = ""
    if chat_history:
        for h in chat_history:
            history_text += f"{h[0]}: {h[1]}\n"
    prompt = system_prompt + "\n" + history_text + f"{user_name}: {user_input}\n{ASSISTANT_NAME}: "

    inputs = tokenizer(prompt, return_tensors="pt").to(model.device)
    outputs = model.generate(**inputs, do_sample=True,
                             temperature=float(temperature),
                             max_new_tokens=int(max_tokens))
    reply = tokenizer.decode(outputs[0], skip_special_tokens=True)
    # Extract only the new reply
    reply = reply.split(f"{user_name}:")[-1].split(f"{ASSISTANT_NAME}:")[-1].strip()
    chat_history = chat_history or []
    chat_history.append((user_name, user_input))
    chat_history.append((ASSISTANT_NAME, reply))
    return chat_history, chat_history

with gr.Blocks(title=f"{ASSISTANT_NAME} Chat UI") as demo:
    gr.Markdown(f"# {ASSISTANT_NAME} - Your AI Assistant")
    with gr.Row():
        with gr.Column(scale=1):
            user_name = gr.Textbox(label="Your Name", value="Maushar")
            temperature = gr.Slider(0, 1, value=0.7, step=0.01, label="Temperature")
            max_tokens = gr.Slider(32, 512, value=256, step=1, label="Max Tokens")
            clear = gr.Button("Clear Chat")
        with gr.Column(scale=3):
            chatbox = gr.Chatbot(label=f"{ASSISTANT_NAME} Chat")

    user_input = gr.Textbox(label="Type your message and press Enter")

    def submit(user_input, chat_history, temperature, max_tokens, user_name):
        return chat(user_input, chat_history, temperature, max_tokens, user_name)

    user_input.submit(submit, [user_input, chatbox, temperature, max_tokens, user_name], [chatbox, chatbox])
    clear.click(lambda: ([], []), [], [chatbox, chatbox])

if __name__ == "__main__":
    demo.launch(server_name="0.0.0.0", server_port=8000)
