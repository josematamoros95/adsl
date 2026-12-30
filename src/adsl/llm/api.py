from adsl.llm.base import BackendRequest, BackendResponse


class ApiBackend:
    """Placeholder for the Anthropic API backend."""

    name = "api"

    def check_ready(self) -> None:
        raise NotImplementedError("the api backend is not implemented; set backend: claude_cli")

    def complete(self, request: BackendRequest) -> BackendResponse:
        raise NotImplementedError("the api backend is not implemented; set backend: claude_cli")
