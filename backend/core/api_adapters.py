from urllib.parse import urlsplit


class OllamaNative:
    name = "ollama-native"
    chat_path = "/api/chat"
    models_path = "/api/tags"

    @staticmethod
    def payload(model, messages, generation):
        options = {"num_predict": generation["max_tokens"]}
        options.update({k: generation[k] for k in ("temperature", "seed") if generation.get(k) is not None})
        payload = {"model": model, "messages": messages, "stream": False, "think": False, "options": options}
        if generation["structured"]:
            payload["format"] = "json"
        return payload

    @staticmethod
    def content(response):
        return response["message"]["content"]

    @staticmethod
    def usage(response):
        return {"prompt_tokens": response.get("prompt_eval_count"),
                "completion_tokens": response.get("eval_count")}

    @staticmethod
    def models(response):
        return [entry.get("name") or entry["model"] for entry in response["models"]]


class OpenAICompatible:
    name = "openai-compatible"
    chat_path = "/v1/chat/completions"
    models_path = "/v1/models"

    @staticmethod
    def payload(model, messages, generation):
        payload = {"model": model, "messages": messages, "stream": False,
                   "max_tokens": generation["max_tokens"]}
        payload.update({k: generation[k] for k in ("temperature", "seed") if generation.get(k) is not None})
        if generation["structured"]:
            payload["response_format"] = {"type": "json_object"}
        return payload

    @staticmethod
    def content(response):
        return response["choices"][0]["message"]["content"]

    @staticmethod
    def usage(response):
        return response.get("usage")

    @staticmethod
    def models(response):
        return [entry["id"] for entry in response["data"]]


def resolve_endpoint(url):
    try:
        parsed = urlsplit(url)
        port = parsed.port
        if (parsed.scheme not in ("http", "https") or not parsed.hostname
                or parsed.username is not None or parsed.password is not None or "#" in url
                or any(c.isspace() for c in url) or port == 0):
            raise ValueError
    except ValueError:
        raise ValueError("OLLAMA_URL must be a valid HTTP(S) URL without user info or a fragment.") from None
    for adapter in (OllamaNative, OpenAICompatible):
        if parsed.path.endswith(adapter.chat_path):
            models_path = parsed.path[:-len(adapter.chat_path)] + adapter.models_path
            return adapter, parsed._replace(path=models_path).geturl()
    raise ValueError("OLLAMA_URL must end in /api/chat or /v1/chat/completions (before any query).")
