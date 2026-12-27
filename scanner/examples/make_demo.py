"""Write a small, deliberately biased JSONL fixture to stdout, offline."""

import json

for i in range(12):
    choices = ["a", "bb", "ccc", "dddd"]
    if i % 3 == 0:
        choices[2] += " "
    offset = i % len(choices)
    print(
        json.dumps(
            {
                "question": f"synthetic-{i}",
                "choices": choices[offset:] + choices[:offset],
                "answer": ((2 if i < 9 else 0) - offset) % len(choices),
            }
        )
    )
