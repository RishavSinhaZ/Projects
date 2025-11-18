# list_models.py
import os
import google.generativeai as genai

API_KEY = os.getenv("AIzaSyAGPNZPNK4qpBTW786tJYVgx17lgdU_jhs")
if not API_KEY:
    raise SystemExit("Set GEMINI_API_KEY in the same terminal and re-run this script.")

genai.configure(api_key=API_KEY)

# call list_models and print model ids
models = genai.list_models()
# models is an iterable of model metadata objects/dicts — show the names
for m in models:
    # each model object/dict might have 'name' or 'id' depending on client version
    print(m.name if hasattr(m, "name") else m.get("name", str(m)))
