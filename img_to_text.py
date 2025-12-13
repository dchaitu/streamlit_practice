import json
import mimetypes
import os

from dotenv import load_dotenv
from google import genai
from google.genai.types import Part, GenerateContentConfig

load_dotenv()
def img_to_text(image_path):
    api_key = os.getenv("GOOGLE_API_KEY")
    if not api_key:
        raise ValueError("GOOGLE_API_KEY environment variable not set.")

    client = genai.Client(api_key=api_key)
    mime_type, _ = mimetypes.guess_type(image_path)
    if mime_type is None:
        mime_type = "image/jpeg"
    with open(image_path, "rb") as f:
        image_bytes = f.read()

    if image_bytes.startswith(b"[") or image_bytes.startswith(b"{"):
        raise ValueError("ERROR: This is NOT an image file. You passed a JSON file!")

    image_part = Part.from_bytes(
        data=image_bytes,
        mime_type=mime_type,
    )
    print("Image part: ", image_part)

    response = client.models.generate_content(
        model="gemini-2.5-flash-lite",
        config=GenerateContentConfig(
            system_instruction=[
                "You are an image description assistant. Always answer in simple language, "
                "avoid technical jargon, and keep responses short."
            ],
        ),
        contents=[
            {"role": "user",
             "parts": [
                {"text": "Describe the image."},
                image_part
            ]}
        ]
    )

    return response.text

def save_responses(file_path, json_path, response):
    if os.path.exists(json_path):
        with open(json_path, "r") as f:
            try:
                responses = json.load(f)
            except:
                responses = []
    else:
        responses = []
    responses.append({
        "file_path": file_path,
        "description": response
    })

    with open(json_path, "w") as f:
        json.dump(responses, f, indent=4)


if __name__ == "__main__":
    image_path = "./data/chaitu_12th.jpg"
    print("*"*50)
    print("\nImage to Text\n")
    print(img_to_text(image_path))
    breakpoint()
    image_description = img_to_text(image_path)
    print(image_description)
    json_file_path = "./image_responses.json"
    save_responses(image_path, json_file_path, image_description)
