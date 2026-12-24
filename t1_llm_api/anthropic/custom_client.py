import json
import aiohttp
import requests

from commons.models.message import Message
from commons.models.role import Role
from t1_llm_api.base_client import AIClient


class CustomAnthropicAIClient(AIClient):
    """
    Custom HTTP client for Anthropic's Claude API.

    This implementation uses raw HTTP requests (requests/aiohttp) instead of
    the official SDK, demonstrating how to interact with Claude's API directly
    and handle its Server-Sent Events (SSE) streaming format.
    """

    def response(self, messages: list[Message], **kwargs) -> Message:
        """
        Get a synchronous response using raw HTTP POST request.

        Args:
            messages (list[Message]): The conversation history.
            **kwargs: Additional parameters like max_tokens (default: 1024).

        Returns:
            Message: The AI's response message.

        Raises:
            ValueError: If the API response contains no content blocks.
            Exception: If the HTTP request fails (non-200 status code).

        Note:
            Requires 'x-api-key' header and 'anthropic-version' header.
            Claude's API returns content as an array of content blocks.
            The response is printed to stdout before being returned.
        """
        response = requests.post(
            url=self._endpoint,
            headers=self._headers(),
            json=self._request_body(messages, **kwargs),
        )
        if response.status_code != 200:
            raise Exception(f"HTTP {response.status_code}: {response.text}")

        blocks = response.json().get("content")
        if not blocks:
            raise ValueError("No content in the response")

        # Skip non-text blocks such as `thinking`
        content = "".join(block["text"] for block in blocks if block["type"] == "text")
        print(content)
        return Message(Role.ASSISTANT, content)

    async def stream_response(self, messages: list[Message], **kwargs) -> Message:
        """
        Get a streaming response using raw HTTP with Server-Sent Events (SSE).

        The response is streamed using Anthropic's SSE format, with text deltas
        printed immediately as they arrive.

        Args:
            messages (list[Message]): The conversation history.
            **kwargs: Additional parameters like max_tokens (default: 1024).

        Returns:
            Message: The complete AI response message after all deltas are received.

        Note:
            Uses Server-Sent Events (SSE) format where each line starts with "data: ".
            Listens for 'content_block_delta' events with 'text_delta' type.
            Stops processing when 'message_stop' event is received.
            Each delta is printed to stdout as it arrives.
        """
        chunks = []
        body = self._request_body(messages, **kwargs)
        body["stream"] = True

        async with aiohttp.ClientSession() as session:
            async with session.post(self._endpoint, headers=self._headers(), json=body) as response:
                if response.status != 200:
                    raise Exception(f"HTTP {response.status}: {await response.text()}")

                # SSE: the payload is on lines starting with "data: "; other lines are event names or blank
                async for raw_line in response.content:
                    line = raw_line.decode("utf-8").strip()
                    if not line.startswith("data: "):
                        continue

                    event = json.loads(line.removeprefix("data: "))
                    if event["type"] == "message_stop":
                        break
                    if event["type"] == "error":
                        raise Exception(f"Stream error: {event['error']}")
                    if event["type"] == "content_block_delta" and event["delta"]["type"] == "text_delta":
                        text = event["delta"]["text"]
                        print(text, end="", flush=True)
                        chunks.append(text)

        print()
        return Message(Role.ASSISTANT, "".join(chunks))

    def _headers(self) -> dict[str, str]:
        return {
            "x-api-key": self._api_key,
            "anthropic-version": "2023-06-01",
            "content-type": "application/json",
        }

    def _request_body(self, messages: list[Message], **kwargs) -> dict:
        return {
            "model": self._model_name,
            "system": self._system_prompt,
            "messages": [message.to_dict() for message in messages],
            "max_tokens": kwargs.get("max_tokens", 1024),
        }
