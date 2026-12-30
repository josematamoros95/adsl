"""Stands in for claude.exe. The behaviour is chosen by the --model argument."""

import json
import os
import sys
import time

argv = sys.argv[1:]
prompt = sys.stdin.buffer.read().decode("utf-8")
mode = argv[argv.index("--model") + 1]


def result(text, code=0, **extra):
    envelope = {"type": "result", "subtype": "success", "is_error": False, "num_turns": 1, "result": text}
    sys.stdout.write(json.dumps(envelope | extra))
    sys.exit(code)


if mode == "echo":
    seen = {"argv": argv, "env": dict(os.environ), "prompt": prompt, "cwd": os.getcwd()}
    usage = {
        "input_tokens": 1,
        "cache_creation_input_tokens": 4,
        "cache_read_input_tokens": 6,
        "output_tokens": 7,
    }
    result(json.dumps(seen), usage=usage, modelUsage={"claude-real-name": {}})
if mode == "quota":
    result("You've hit your session limit · resets 3am", code=1, is_error=True, api_error_status=429)
if mode == "quota-text":
    sys.stderr.write("Claude usage limit reached")
    sys.exit(1)
if mode == "auth":
    result("Not logged in · Please run /login", code=1, is_error=True)
if mode == "overloaded":
    result("API Error: 529 Overloaded", code=1, is_error=True, api_error_status=529)
if mode == "turns":
    result("{}", num_turns=2)
if mode == "garbage":
    print("hello")
if mode == "hang":
    time.sleep(60)
