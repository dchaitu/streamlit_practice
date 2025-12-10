import types

import PyPDF2
# import docx
import streamlit as st
import google.genai as genai
import os

from dotenv import load_dotenv
from google.genai.types import GenerateContentConfig

load_dotenv()
client = genai.Client(api_key=os.getenv("GOOGLE_API_KEY"))
print(os.getenv("GOOGLE_API_KEY"))

upload_file = st.file_uploader("Upload a file", type=["txt","pdf","docx"])
upload_file_content = ""
if upload_file is not None:
    try:
        if upload_file.type == "text/plain":
            upload_file_content = upload_file.getvalue().decode("utf-8")

        elif upload_file.type == "application/pdf":
            pdf_reader = PyPDF2.PdfReader(upload_file)
            for page in pdf_reader.pages:
                upload_file_content += page.extract_text()
    except Exception as e:
        st.error(f"Error processing file: {e}")
        upload_file_content = ""
# elif upload_file.type == "application/msword":
#     doc_reader = docx.Document(upload_file)
#     for paragraph in doc_reader.paragraphs:
#         upload_file_content += paragraph.text

user_prompt = st.text_input("Your Prompt")
if user_prompt:
    response = client.models.generate_content(
        model="gemini-2.5-flash-lite",
        config=GenerateContentConfig(
            system_instruction=["You are an expert assistant. Always answer in simple language, avoid technical jargon, and keep responses short."],
        ),
        contents=[{"role":"user",
                   "parts":[
                       {"text":f"Users Question: {user_prompt}"},
                       {"text":f"Reference document: {upload_file_content}"}
                   ]}
                  ]
        )

    for part in response.candidates[0].content.parts:
        if getattr(part, "text", None):
            st.write(part.text)