from pathlib import Path

from ollama import Client

from .config import (
    OLLAMA_URL,
    OLLAMA_MODEL
)


def describe_image(
    image_path,
    question=(
        "Analyse cette image technique. "
        "Décris les éléments visibles, les labels, "
        "les connexions et les informations lisibles. "
        "Ne déduis pas des éléments non visibles."
    )
):

    image_path = Path(
        image_path
    )

    if not image_path.exists():

        raise FileNotFoundError(
            f"Image absente : {image_path}"
        )

    client = Client(
        host=OLLAMA_URL,
        timeout=120
    )

    response = client.chat(
        model=OLLAMA_MODEL,
        messages=[
            {
                "role": "user",
                "content": question,
                "images": [
                    str(image_path)
                ]
            }
        ],
        options={
            "temperature": 0
        }
    )

    return response["message"]["content"]
