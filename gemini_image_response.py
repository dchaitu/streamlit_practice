
import os
from dotenv import load_dotenv
load_dotenv()
from google import genai
import streamlit as st
from google.genai import types
from PIL import Image
# api_key = os.getenv("GOOGLE_API_KEY")

# client = genai.Client()
# prompt = input("Enter your prompt: ")
# response = client.models.generate_content(
#     model="gemini-2.0-flash-exp", contents=[prompt]
# )

# user_prompt = st.text_input("Your Prompt")
# if user_prompt:
#     # response = client.models.generate_content(
#     #     model="gemini-2.5-flash-image-preview", contents=[user_prompt],
#     #
#     # )
#     # print("*" * 20, "Response", "*" * 20)
#     # print(response)
#     # print("*" * 20)
#     #
#     # for part in response.parts:
#     #     print("*"*20)
#     #     print(f"part {part}")
#     #     print("*"*20)
#     #     if part.text:
#     #         print(part.text)
#     #         st.write(part.text)
#     #
#     #     elif hasattr(part, 'inline_data') and part.inline_data:
#     #         import base64
#     #         from PIL import Image
#     #         import io
#     #
#     #         # Decode the base64 image
#     #         image_data = base64.b64decode(part.inline_data.data)
#     #         image = Image.open(io.BytesIO(image_data))
#     #
#     #         # Display in Streamlit
#     #         st.image(image, caption="Generated Image")
#     #         print(f"Image displayed - MIME type: {part.inline_data.mime_type}")
#     response = client.models.generate_content(
#         model="gemini-2.5-flash-preview-image",
#         contents=[user_prompt]
#     )
#
#     for part in response.candidates[0].content.parts:
#         if getattr(part, "text", None):
#             st.write(part.text)
#         elif getattr(part, "inline_data", None):
#             import base64, io
#             from PIL import Image
#
#             image_data = base64.b64decode(part.inline_data.data)
#             image = Image.open(io.BytesIO(image_data))
#             st.image(image, caption="Generated Banana")


import streamlit as st
import google.genai as genai
import os
import base64
import io
from PIL import Image

client = genai.Client(api_key=os.getenv("GOOGLE_API_KEY"))

st.title("Gemini Image + Text ")

user_prompt = st.text_input("Your Prompt")

if user_prompt:
    response = client.models.generate_content(
        model="gemini-2.0-flash-image",
        contents=[user_prompt]
    )

    for part in response.candidates[0].content.parts:
        if getattr(part, "text", None):
            st.write(part.text)
        elif getattr(part, "inline_data", None):
            img_bytes = base64.b64decode(part.inline_data.data)
            img = Image.open(io.BytesIO(img_bytes))
            st.image(img, caption="Generated Image")
