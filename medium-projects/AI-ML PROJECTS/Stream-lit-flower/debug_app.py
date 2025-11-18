# debug_app.py
import os
import sys
import streamlit as st
import requests
import google.generativeai as genai
from dotenv import load_dotenv

# Try load .env (optional dev helper)
load_dotenv()  # will silently ignore if no .env

# ---------- Debug info: do NOT print the full key ----------
def masked(s: str, show=4):
    if not s:
        return None
    if len(s) <= show*2:
        return s[0] + "*"*(len(s)-2) + s[-1]
    return s[:show] + "..." + s[-show:]

API_KEY = os.getenv("my api key")  # what the app sees
ZEN_QUOTES_URL = "https://zenquotes.io/api/today"

# configure client only if key present
if API_KEY:
    try:
        genai.configure(api_key=API_KEY)
    except Exception:
        # continue; we'll surface error in UI if requests fail
        pass

st.set_page_config(page_title="Debug Chatty Quote Bot", page_icon="🔍")
st.title("Debug — Chatty Quote Bot")

st.markdown("### Environment diagnostics (helpful to find the problem)")

# Show interpreter path and venv info
st.write("**Python executable:**", sys.executable)
st.write("**Platform:**", sys.platform)
st.write("**Project working dir:**", os.getcwd())

# Show whether GEMINI_API_KEY is available (masked)
if API_KEY:
    st.success("GEMINI_API_KEY is SET (masked for safety).")
    st.write("Masked key:", masked(API_KEY))
else:
    st.error("GEMINI_API_KEY is NOT SET in this process.")

# Show count of environment variables and whether certain common shells have been used
st.write("Number of environment variables visible to this process:", len(os.environ))
st.write("Some env keys (search):", [k for k in os.environ.keys() if "GEMINI" in k.upper() or "API_KEY" in k.upper()][:10])

st.write("---")
st.markdown("### Quick actions (use these after setting your key in the same terminal)")

# Helpers
def fetch_quote_of_the_day():
    try:
        r = requests.get(ZEN_QUOTES_URL, timeout=8)
        r.raise_for_status()
        data = r.json()
        if isinstance(data, list) and data:
            return data[0].get("q"), data[0].get("a")
    except Exception as e:
        return None, None

def generate_gemini_reply(prompt: str) -> str:
    if not API_KEY:
        return "No GEMINI_API_KEY set. Please set the environment variable in the same terminal and restart."
    try:
        model = genai.GenerativeModel("gemini-1.5-flash")
        response = model.generate_content(prompt)
        if hasattr(response, "text") and response.text:
            return response.text
        return str(response)
    except Exception as e:
        return f"Gemini API error: {e}"

# Simple UI for testing
if "messages" not in st.session_state:
    st.session_state.messages = [{"role":"bot", "text":"Hi — debug bot ready. Try saying hi or click Quote."}]

with st.expander("Controls / Actions"):
    if st.button("Test fetch quote"):
        q,a = fetch_quote_of_the_day()
        if q:
            st.session_state.messages.append({"role":"bot","text":f"Quote: \"{q}\" — {a}"})
        else:
            st.session_state.messages.append({"role":"bot","text":"Quote fetch failed (check network)."})
    if st.button("Clear chat"):
        st.session_state.messages = [{"role":"bot","text":"Chat cleared."}]

for m in st.session_state.messages:
    prefix = "**You:**" if m["role"]=="user" else "**Bot:**"
    st.markdown(f"{prefix} {m['text']}")

with st.form("msg", clear_on_submit=True):
    txt = st.text_input("Message")
    go = st.form_submit_button("Send")
if go and txt:
    st.session_state.messages.append({"role":"user","text":txt})
    # If the key is missing, we show message; otherwise call Gemini
    if "quote" in txt.lower():
        q,a = fetch_quote_of_the_day()
        st.session_state.messages.append({"role":"bot", "text": f"Quote: \"{q}\" — {a}" if q else "Could not fetch quote."})
    else:
        st.session_state.messages.append({"role":"bot", "text": generate_gemini_reply(txt)})
    # force rerun by toggling a flag
    st.session_state["_dbg_rerun"] = not st.session_state.get("_dbg_rerun", False)
    st.experimental_rerun()


