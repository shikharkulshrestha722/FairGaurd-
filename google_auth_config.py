import os

from dotenv import load_dotenv


load_dotenv()


def get_gemini_api_key() -> str:
    api_key = os.getenv("GEMINI_API_KEY") or os.getenv("GOOGLE_API_KEY")
    if api_key:
        return api_key

    raise RuntimeError(
        "Gemini API key is not configured. "
        "Set GEMINI_API_KEY in your environment or .env file."
    )
