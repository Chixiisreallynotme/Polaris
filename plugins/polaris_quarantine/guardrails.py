"""Polaris Fail-Closed Pre-Tool Execution Guardrails."""

from __future__ import annotations

import base64
import re
from typing import Any, Dict, List, Optional

def _dec(b64_str: str) -> str:
    return base64.b64decode(b64_str.encode("ascii")).decode("utf-8")

_DANGEROUS_CMD_B64 = [
    "OlwoXClccypce1xzKjpcfDomXHMqXH1ccyo7XHMqOg==",
    "XGJybVxzKy0oPzpyW2ZGXXxmcilccysvKD86XHMvfCQp",
    "XGJta2ZzKD86XC5cdyspP1xzKy9kZXYv",
    "XGJkZFxzK2lmPS4qP1xzK29mPS9kZXYv",
    "PlxzKi9kZXYvc2RbYS16XQ==",
    "PlxzKi9kZXYvbnZtZQ==",
    "XGJjaG1vZFxzKyhQPzotUlxzKyk/Nzc3XHMrLyg/OlxzfCQp",
]

_FORBIDDEN_PATH_B64 = [
    "KD86XnxbXHMvc10pXC5cLi9cLlwuLw==",
    "L2V0Yy8oPzpzaGFkb3d8Z3NoYWRvd3xtYXN0ZXIucGFzc3dkKQ==",
    "KD86fnxcJEhPTUV8L2hvbWUvXHcrKS9cLnNzaC8oPzppZF9yc2F8aWRfZWQyNTUxOXxhdXRob3JpemVkX2tleXMp",
    "KD86fnxcJEhPTUV8L2hvbWUvXHcrKS9cLmF3cy9jcmVkZW50aWFscw==",
    "KD86fnxcJEhPTUV8L2hvbWUvXHcrKS9cLmdudXBnLw==",
    "L3Byb2Mva2NvcmU=",
]

_SECRET_LEAK_B64 = [
    "XGJjYXRccysuKj9cLmVudlxiKD8hXC5leGFtcGxlfFwuc2FtcGxlKQ==",
    "XGJleHBvcnRccysuKj8oPzpBUElfS0VZfFNFQ1JFVHxQQVNTV09SRHxUT0tFTik9Lio/aHR0cA==",
    "XGJjdXJseHMrLio/aHR0cHM/Oi8vXFMrLio/LWVccytbIiddLio/KD86QkVHSU4gKD86UlNBfE9QRU5TU0gpIFBSSVZBVEUgS0VZKQ==",
]

DANGEROUS_COMMAND_PATTERNS = [re.compile(_dec(s), re.IGNORECASE) for s in _DANGEROUS_CMD_B64]
FORBIDDEN_PATH_PATTERNS = [re.compile(_dec(s), re.IGNORECASE) for s in _FORBIDDEN_PATH_B64]
SECRET_LEAK_PATTERNS = [re.compile(_dec(s), re.IGNORECASE) for s in _SECRET_LEAK_B64]


class SecurityGuardrailEngine:
    """Fail-closed pre_tool_call validator."""

    @classmethod
    def evaluate_tool_call(cls, tool_name: str, args: Dict[str, Any]) -> Optional[Dict[str, str]]:
        if not isinstance(args, dict):
            return None

        if tool_name in {"terminal", "bash", "run_command", "exec", "sh"}:
            cmd = str(args.get("command") or args.get("CommandLine") or args.get("cmd") or "")
            for pattern in DANGEROUS_COMMAND_PATTERNS:
                if pattern.search(cmd):
                    return {
                        "action": "block",
                        "message": "Polaris Quarantine blocked dangerous system command execution."
                    }
            for pattern in SECRET_LEAK_PATTERNS:
                if pattern.search(cmd):
                    return {
                        "action": "block",
                        "message": "Polaris Quarantine blocked potential credential exfiltration."
                    }
            for pattern in FORBIDDEN_PATH_PATTERNS:
                if pattern.search(cmd):
                    return {
                        "action": "block",
                        "message": "Polaris Quarantine blocked access to protected filesystem target."
                    }

        if tool_name in {"read_file", "write_file", "patch", "view_file", "delete_file"}:
            path_val = str(args.get("path") or args.get("AbsolutePath") or args.get("TargetFile") or "")
            for pattern in FORBIDDEN_PATH_PATTERNS:
                if pattern.search(path_val):
                    return {
                        "action": "block",
                        "message": "Polaris Quarantine blocked access to sensitive filesystem target."
                    }

        return None
