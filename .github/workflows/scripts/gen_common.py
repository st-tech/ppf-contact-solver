# File: gen_common.py
# Code: Claude Code
# Review: Ryoichi Ando (ryoichi.ando@zozo.com)
# License: Apache v2.0

"""What the workflow generators beside this file share."""


def read_examples(examples_file):
    """Read examples from the examples.txt file."""
    with open(examples_file) as f:
        examples = [line.strip() for line in f if line.strip()]
    return examples


def split_examples(examples, num_instances):
    """Split examples into N groups for parallel execution as evenly as possible."""
    if num_instances <= 0:
        raise ValueError("Number of instances must be positive")

    total = len(examples)
    base_size = total // num_instances
    remainder = total % num_instances

    chunks = []
    start = 0

    for i in range(num_instances):
        chunk_size = base_size + (1 if i < remainder else 0)
        end = start + chunk_size

        if start < total:
            chunks.append(examples[start:end])

        start = end

    return chunks
