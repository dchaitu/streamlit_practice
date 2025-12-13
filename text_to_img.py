import json
import os

import boto3
from dotenv import load_dotenv
from google import genai
from google.genai.types import GenerateContentConfig

from prompt_without_rag import client

load_dotenv()
# def text_to_img(prompt, output_path="generated_image.png"):
#     api_key = os.getenv("GOOGLE_API_KEY")
#     if not api_key:
#         raise ValueError("GOOGLE_API_KEY environment variable not set.")
#
#     client = genai.Client(api_key=api_key)
#     print(client.models.list())
#     models = client.models.list()
#     for m in models:
#         print(m.name)
#     breakpoint()
#     response = client.models.generate_images(
#         model="gemini-2.5-flash-image",
#         prompt=prompt,
#     )
#
#     # Extract the first generated image
#     image_bytes = response.images[0].image_bytes
#
#     # Save image
#     with open(output_path, "wb") as f:
#         f.write(image_bytes)
#
#     print(f"Image saved to {output_path}")
#     return output_path
#
# def bedrock_text_to_image(prompt, output_path="generated_image.png"):
#     client = boto3.client("bedrock-runtime", region_name="us-east-1")
#     body = json.dumps({
#         "taskType": "TEXT_IMAGE",
#
#     })
def text_to_img(prompt):
    import base64
    import boto3
    import json
    import os
    import random

    # Create a Bedrock Runtime client in the AWS Region of your choice.
    client = boto3.client("bedrock-runtime", region_name="us-east-1")

    # Set the model ID, e.g., Titan Image Generator G1.
    model_id = "amazon.titan-image-generator-v1"

    # Define the image generation prompt for the model.
    # prompt = "A stylized picture of a cute old steampunk robot."

    # Generate a random seed.
    seed = random.randint(0, 2147483647)

    # Format the request payload using the model's native structure.
    native_request = {
        "taskType": "TEXT_IMAGE",
        "textToImageParams": {"text": prompt},
        "imageGenerationConfig": {
            "numberOfImages": 1,
            "quality": "standard",
            "cfgScale": 8.0,
            "height": 512,
            "width": 512,
            "seed": seed,
        },
    }

    # Convert the native request to JSON.
    request = json.dumps(native_request)

    # Invoke the model with the request.
    response = client.invoke_model(modelId=model_id, body=request)

    # Decode the response body.
    model_response = json.loads(response["body"].read())

    # Extract the image data.
    base64_image_data = model_response["images"][0]

    # Save the generated image to a local folder.
    i, output_dir = 1, "output"
    if not os.path.exists(output_dir):
        os.makedirs(output_dir)
    while os.path.exists(os.path.join(output_dir, f"titan_{i}.png")):
        i += 1

    image_data = base64.b64decode(base64_image_data)

    image_path = os.path.join(output_dir, f"titan_{i}.png")
    with open(image_path, "wb") as file:
        file.write(image_data)

    print(f"The generated image has been saved to {image_path}")


if __name__ == "__main__":
    text_prompt = "A futuristic city floating in the sky with flying cars, in anime style"
    text_to_img(text_prompt)