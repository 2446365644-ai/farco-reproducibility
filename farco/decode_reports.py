"""Decode authorized JSONL from stdin; stream JSONL estimates to stdout."""

import json
import sys

from farco.cond import SourceHintDecoder


def main():
    decoder = SourceHintDecoder()
    count = 0
    for line_number, line in enumerate(sys.stdin, 1):
        if not line.strip():
            continue
        try:
            result = decoder.decode(json.loads(line))
        except (ValueError, TypeError, KeyError, PermissionError):
            # Never reflect potentially private rejected input into logs.
            print(
                f"Invalid or unauthorized record at line {line_number}; {count} earlier outputs retained.",
                file=sys.stderr,
            )
            return 2
        print(json.dumps(result, ensure_ascii=False, allow_nan=False))
        count += 1
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
