import streamlit as st
import requests

st.title("My DeepSeek Chatbot (OpenRouter)")

API_KEY = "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"
API_URL = "https://api.openrouter.ai/v1/chat/completions"

# Store chat messages
if "messages" not in st.session_state:
    st.session_state.messages = []

for msg in st.session_state.messages:
    st.chat_message(msg["role"]).write(msg["content"])

user_input = st.chat_input("Type your message...")

if user_input:
    st.session_state.messages.append({"role": "user", "content": user_input})
    st.chat_message("user").write(user_input)

    payload = {
        "model": "deepseek/deepseek-chat",
        "messages": st.session_state.messages
    }

    headers = {
        "Authorization": f"Bearer {API_KEY}",
        "Content-Type": "application/json"
    }

    response = requests.post(API_URL, headers=headers, json=payload)
    bot_reply = response.json()["choices"][0]["message"]["content"]

    st.session_state.messages.append({"role": "assistant", "content": bot_reply})
    st.chat_message("assistant").write(bot_reply)
