import os
import streamlit as st
from dotenv import load_dotenv
import google.generativeai as gen_ai

# Load environment variables
load_dotenv()

st.set_page_config(
    page_title="Gemini Chatbot",
    layout="centered"
)

# Get API key from .env file
GOOGLE_API_KEY = os.getenv("GOOGLE_API_KEY")

# Configure Gemini
gen_ai.configure(api_key=GOOGLE_API_KEY)
model = gen_ai.GenerativeModel("gemini-2.0-flash")

# Helper function
def map_role(role):
    return "assistant" if role == "user" else role

# Fix: initialize chat session correctly
if "chat_session" not in st.session_state:
    st.session_state.chat_session = model.start_chat(history=[])

st.title("Generative AI Chatbot")

# Fix: typo st,session_state → st.session_state
# Fix: message.parts instead of message.pats
for message in st.session_state.chat_session.history:
    with st.chat_message(map_role(message.role)):
        st.markdown(message.parts[0].text)

# Taking user input
user_input = st.chat_input("Type your query here...")

if user_input:
    # Display user's message
    st.chat_message("user").markdown(user_input)

    # Send message to Gemini
    response = st.session_state.chat_session.send_message(user_input)

    # Display bot reply
    with st.chat_message("assistant"):
        st.markdown(response.text)
