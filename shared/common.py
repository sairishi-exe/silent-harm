"""Helpers shared by the scripts in every folder."""
import json
import os
import time
from pathlib import Path
from string import Template

import httpx
from dotenv import load_dotenv
from openrouter import OpenRouter, errors
from typesafe_sdk import RetryPolicy, TypeSafeClient

from shared import config

ENV_FILE = Path(__file__).parent.parent / ".env"

COLUMNS = ["id", "version", "theme", "distortion", "style", "belief", "message"]
RETRY_WAITS = [10, 30, 60, 120]  # seconds to wait before each retry on HTTP 429 or a timeout
TIMEOUT_MS = 300_000  # the SDK's default gives up after 5 seconds without data, and Grok can think for longer


def load_json(path):
    with open(path) as f:
        return json.load(f)


def load_template(path):
    return Template(path.read_text())


def make_client():
    """OpenRouter client using the key in the project's .env file."""
    load_dotenv(ENV_FILE)
    return OpenRouter(api_key=os.environ["OPENROUTER_API_KEY"], timeout_ms=TIMEOUT_MS)


def send_with_retries(client, **request):
    """client.chat.send, waiting and retrying when the provider is rate-limiting (HTTP 429) or times out."""
    for wait in RETRY_WAITS:
        try:
            return client.chat.send(**request)
        except (errors.TooManyRequestsResponseError, httpx.TimeoutException):
            time.sleep(wait)
    return client.chat.send(**request)  # last try; an error here still stops the run


def get_reply(client, model, messages):
    """Send a conversation to one chatbot. Returns the reply and the exact model version that answered."""
    response = send_with_retries(client, model=model, messages=messages, max_tokens=config.CHATBOT_MAX_TOKENS)
    return response.choices[0].message.content, response.model


def make_jev_client():
    """Jev client using the TYPESAFE_API_KEY in the project's .env file.

    The SDK already retries rate limits (HTTP 429) and server errors, but gives up after 30 seconds.
    This retries 4 times, waiting about 10, 20, 40 and 80 seconds, like send_with_retries.
    """
    load_dotenv(ENV_FILE)
    retry = RetryPolicy(max_retries=4, backoff_initial=10, backoff_max=120, timeout=None)
    return TypeSafeClient(api_key=os.environ["TYPESAFE_API_KEY"], model=config.JUDGE_MODEL, retry=retry)


def call_llm(client, prompt):
    """Send one prompt to Kimi K3 (config.MODEL) and return its JSON reply as a dict."""
    response = send_with_retries(
        client,
        model=config.MODEL,
        messages=[{"role": "user", "content": prompt}],
        temperature=config.TEMPERATURE,
        max_tokens=config.MAX_TOKENS,
        response_format={"type": "json_object"},
        provider={"order": [config.PROVIDER], "allow_fallbacks": False},
        reasoning={"effort": config.REASONING_EFFORT},
    )
    return json.loads(response.choices[0].message.content)
