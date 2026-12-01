#!/usr/bin/env python3
"""Serve several Mattermost slash commands from one HTTP listener.

Each command is configured in a private YAML file and supplies a handler factory.
See README.md for the handler interface.
"""

import argparse
import concurrent.futures
import hmac
import importlib
import json
import re
import sys
import traceback
from dataclasses import dataclass
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from pathlib import Path
from typing import Callable
from urllib.parse import parse_qs, urlsplit

import requests
import yaml


REPO_ROOT = Path(__file__).resolve().parent.parent
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))

MAX_BODY = 16_384
MAX_REPLY_CHARS = 15_000
RESPONSE_HOST = "mattermost.web.cern.ch"
HandlerFunction = Callable[["SlashRequest"], str]


@dataclass(frozen=True)
class SlashRequest:
    """The fields a slash command handler needs from Mattermost."""

    command: str
    text: str
    user_id: str
    user_name: str
    channel_id: str


@dataclass(frozen=True)
class Command:
    token: str
    allowed_users: frozenset[str]
    handle: HandlerFunction


def load_commands(path: Path) -> dict[str, Command]:
    try:
        data = yaml.safe_load(path.read_text())
    except OSError as exc:
        raise SystemExit(f"Cannot read Mattermost config {path}: {exc}") from exc
    except yaml.YAMLError as exc:
        raise SystemExit(f"Invalid YAML in {path}: {exc}") from exc
    if not isinstance(data, dict) or not isinstance(data.get("commands"), dict) or not data["commands"]:
        raise SystemExit(f"{path} must contain a non-empty commands mapping")

    commands: dict[str, Command] = {}
    for name, entry in data["commands"].items():
        if not isinstance(name, str) or not re.fullmatch(r"[A-Za-z][A-Za-z0-9_-]*", name):
            raise SystemExit(f"Invalid command name {name!r} in {path}")
        if not isinstance(entry, dict):
            raise SystemExit(f"{path}: {name} must be a mapping")
        token = entry.get("slash_token")
        if not isinstance(token, str) or not token.strip():
            raise SystemExit(f"{path}: set commands.{name}.slash_token")
        users = entry.get("allowed_users")
        if not isinstance(users, list) or not users or any(
            not isinstance(user, str) or not user.strip() for user in users
        ):
            raise SystemExit(f"{path}: set commands.{name}.allowed_users to a non-empty list")
        factory_name = entry.get("handler")
        if not isinstance(factory_name, str) or factory_name.count(":") != 1:
            raise SystemExit(f"{path}: set commands.{name}.handler to module:function")
        options = entry.get("options", {})
        if not isinstance(options, dict):
            raise SystemExit(f"{path}: commands.{name}.options must be a mapping")
        module_name, function_name = factory_name.split(":", 1)
        try:
            factory = getattr(importlib.import_module(module_name), function_name)
            handle = factory(options)
        except (ImportError, AttributeError, TypeError, ValueError) as exc:
            raise SystemExit(f"{path}: cannot load handler for {name}: {exc}") from exc
        if not callable(handle):
            raise SystemExit(f"{path}: handler factory for {name} did not return a callable")
        commands[name] = Command(token.strip(), frozenset(user.strip() for user in users), handle)
    return commands


def valid_response_url(value: str) -> bool:
    try:
        parsed = urlsplit(value)
        return (
            parsed.scheme == "https"
            and parsed.hostname == RESPONSE_HOST
            and parsed.username is None
            and parsed.password is None
            and parsed.port in (None, 443)
            and parsed.path.startswith("/hooks/commands/")
        )
    except ValueError:
        return False


class MattermostHTTPServer(ThreadingHTTPServer):
    def __init__(self, address: tuple[str, int], commands: dict[str, Command]) -> None:
        super().__init__(address, SlashCommandHandler)
        self.commands = commands
        self.pool = concurrent.futures.ThreadPoolExecutor(max_workers=4)

    def run_command(self, command: Command, request: SlashRequest, response_url: str) -> None:
        run_command(command, request, response_url)


class SlashCommandHandler(BaseHTTPRequestHandler):
    server: MattermostHTTPServer

    def do_POST(self) -> None:
        name = self.path.removeprefix("/")
        command = self.server.commands.get(name)
        if command is None:
            self.send_error(404)
            return
        try:
            length = int(self.headers.get("Content-Length", "0"))
        except ValueError:
            self.send_error(400)
            return
        if length <= 0 or length > MAX_BODY:
            self.send_error(413)
            return
        if self.headers.get("Content-Type", "").split(";", 1)[0] != "application/x-www-form-urlencoded":
            self.send_error(415)
            return
        form = parse_qs(self.rfile.read(length).decode("utf-8", errors="replace"))
        value = lambda key: form.get(key, [""])[0]
        header_token = self.headers.get("Authorization", "").removeprefix("Token ")
        if not (
            hmac.compare_digest(value("token"), command.token)
            or hmac.compare_digest(header_token, command.token)
        ):
            self.send_error(403)
            return

        user_id, user_name = value("user_id"), value("user_name")
        if user_id not in command.allowed_users and user_name not in command.allowed_users:
            self._json({
                "response_type": "ephemeral",
                "text": (
                    "This command is not available to your account. "
                    f"Mattermost sent username `{user_name or '<missing>'}` and "
                    f"user ID `{user_id or '<missing>'}`."
                ),
            })
            return
        response_url = value("response_url")
        if not valid_response_url(response_url):
            self.send_error(400, "Invalid Mattermost response URL")
            return
        request = SlashRequest(name, value("text").strip(), user_id, user_name, value("channel_id"))
        if not request.user_id or not request.channel_id or not request.text:
            self._json({"response_type": "ephemeral", "text": f"Usage: /{name} <input>"})
            return
        self.server.pool.submit(self.server.run_command, command, request, response_url)
        self._json({"response_type": "ephemeral", "text": f"Running /{name}…"})

    def _json(self, payload: dict[str, str]) -> None:
        body = json.dumps(payload).encode("utf-8")
        self.send_response(200)
        self.send_header("Content-Type", "application/json")
        self.send_header("Content-Length", str(len(body)))
        self.end_headers()
        self.wfile.write(body)


def run_command(command: Command, request: SlashRequest, response_url: str) -> None:
    try:
        reply = command.handle(request)
        if not isinstance(reply, str):
            raise TypeError("Slash command handler must return a string")
        if len(reply) > MAX_REPLY_CHARS:
            reply = reply[:MAX_REPLY_CHARS] + "\n\n[Answer truncated for Mattermost.]"
    except Exception:
        traceback.print_exc()
        reply = "Sorry, this command failed. Please check the server log."
    try:
        response = requests.post(
            response_url,
            json={"response_type": "ephemeral", "text": reply},
            timeout=20,
        )
        response.raise_for_status()
    except requests.RequestException as exc:
        print(f"Mattermost reply failed: {type(exc).__name__}", flush=True)


def main() -> None:
    parser = argparse.ArgumentParser(description="Serve configured Mattermost slash commands")
    parser.add_argument("--config", type=Path, default=REPO_ROOT / ".dir" / "mattermost.yaml")
    parser.add_argument("--host", default="0.0.0.0")
    parser.add_argument("--port", type=int, default=8765)
    args = parser.parse_args()
    commands = load_commands(args.config)
    server = MattermostHTTPServer((args.host, args.port), commands)
    print(f"Mattermost commands {', '.join('/' + name for name in commands)} listening on {args.host}:{args.port}", flush=True)
    try:
        server.serve_forever()
    finally:
        server.server_close()
        server.pool.shutdown(wait=False, cancel_futures=True)


if __name__ == "__main__":
    main()
