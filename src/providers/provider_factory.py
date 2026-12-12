
from langchain_openai import ChatOpenAI
from langchain_google_genai import ChatGoogleGenerativeAI

from providers.chat_provider import LangChainChatProvider


def create_openai_provider():
    model_name = "gpt-4o-mini"

    model = ChatOpenAI(
        model=model_name,
        temperature=0,
        timeout=20,
        max_retries=0,
    )

    return LangChainChatProvider(
        model=model,
        provider_name="OpenAI",
        model_name=model_name,
    )


def create_gemini_provider():
    model_name = "gemini-3.5-flash-lite"

    model = ChatGoogleGenerativeAI(
        model=model_name,
        timeout=20,
        max_retries=0,
    )

    return LangChainChatProvider(
        model=model,
        provider_name="Google Gemini",
        model_name=model_name,
    )
