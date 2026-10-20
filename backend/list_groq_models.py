"""
list_groq_models.py
--------------------
Quick diagnostic: lists exactly which model IDs your Groq API key can
access. Useful when a model name that appears in Groq's docs returns
a 404 "model not found" error for your key.

Usage:
    python list_groq_models.py
"""

import os
import requests
from dotenv import load_dotenv

load_dotenv()

api_key = os.environ.get("GROQ_API_KEY")
if not api_key:
    print("❌ GROQ_API_KEY not found in .env")
    raise SystemExit(1)

url = "https://api.groq.com/openai/v1/models"
headers = {"Authorization": f"Bearer {api_key}"}

response = requests.get(url, headers=headers)
print(f"Status: {response.status_code}\n")

if response.ok:
    models = response.json().get("data", [])
    print(f"✅ {len(models)} model(s) accessible with this key:\n")
    for m in models:
        print(f"  - {m['id']}")
else:
    print("❌ Error response:")
    print(response.text)
