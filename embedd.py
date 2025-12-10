import boto3
import json

def get_embedded_vector(input_statement):
    client = boto3.client("bedrock-runtime", region_name="us-east-1")
    model_id = "amazon.titan-embed-text-v1"

    input_statement_1 ="Give me some book names of fiction like Great Gatsby"
    body = json.dumps({
        "inputText":  input_statement or input_statement_1
    })

    response = client.invoke_model(
        modelId=model_id,
        body=body,
        contentType='application/json',
        accept='application/json'
    )

    response_body = json.loads(response['body'].read())
    embedding  = response_body['embedding']
    input_token_count = response_body['inputTextTokenCount']

    print("Input statement:", input_statement_1)
    print("Response: ", response_body)
    print("*"*50)
    print(response_body['embedding'])
    print("*"*50)

    print("Input token count:", input_token_count)
    print("Size of generated embedding ", len(embedding))

    return embedding
