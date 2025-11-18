# app.py
import os
import streamlit as st
from groq import Groq
import requests

# ---------- safe rerun helper ----------
def safe_rerun():
    """
    Try streamlit.experimental_rerun(); if it's not available,
    toggle a session_state boolean to force Streamlit to rerun.
    """
    try:
        st.experimental_rerun()
    except Exception:
        st.session_state["_safe_rerun_toggle"] = not st.session_state.get("_safe_rerun_toggle", False)

# ---------- load Groq key and client ----------
API_KEY = os.getenv("GROQ_API_KEY")
client = Groq(api_key=API_KEY)

# ---------- helpers ----------
def get_quote():
    try:
        r = requests.get("https://zenquotes.io/api/today", timeout=8)
        r.raise_for_status()
        data = r.json()[0]
        return f"\"{data['q']}\" — {data['a']}"
    except Exception:
        return "Could not fetch quote."

def chat_ai(message):
    response = client.chat.completions.create(
        model="llama-3.1-8b-instant",
        messages=[
            {"role":"system", "content":"You are a friendly chat bot."},
            {"role":"user", "content": message}
        ]
    )
    return response.choices[0].message.content

# ---------- UI ----------
st.set_page_config(page_title="Free AI Chat (Groq)", page_icon="🤖", layout="centered")
st.title("Free AI Chat (Groq + Llama 3.1)")

if not API_KEY:
    st.error("GROQ_API_KEY is NOT set! Set it in the terminal before running the app.")
else:
    st.success("Groq key loaded successfully!")

# init history
if "history" not in st.session_state:
    st.session_state.history = [("Bot", "Hi! I am your free AI bot.")]

# sidebar controls
with st.sidebar:
    if st.button("Quote of the Day"):
        st.session_state.history.append(("Bot", get_quote()))
        safe_rerun()
    if st.button("Clear Chat"):
        st.session_state.history = [("Bot", "Chat reset!")]
        safe_rerun()

# show chat
for who, msg in st.session_state.history:
    st.write(f"**{who}:** {msg}")

# input and send
msg = st.text_input("Enter message:", key="user_input")

if st.button("Send"):
    if msg.strip() != "":
        st.session_state.history.append(("You", msg))
        try:
            answer = chat_ai(msg)
        except Exception as e:
            answer = f"Error from Groq API: {e}"
        st.session_state.history.append(("Bot", answer))
        # clear the input box by setting session_state key and force rerun
        st.session_state["user_input"] = ""
        safe_rerun()