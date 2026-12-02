#!/usr/bin/env python3
"""CPU check of real OpenRLHF aligned loader and SFTLoss, without model weights."""

import argparse
import ast
import hashlib
import importlib.util
import json
import sys
import types
from pathlib import Path
from typing import List, Optional

import torch
import torch.nn as nn
import torch.nn.functional as F


def source_definitions(path, names, namespace):
    tree = ast.parse(path.read_text())
    nodes = [
        node
        for node in tree.body
        if isinstance(node, (ast.FunctionDef, ast.ClassDef)) and node.name in names
    ]
    if {node.name for node in nodes} != set(names):
        raise ValueError("expected OpenRLHF definitions missing")
    exec(compile(ast.Module(body=nodes, type_ignores=[]), str(path), "exec"), namespace)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--openrlhf", required=True)
    parser.add_argument(
        "--fixtures", required=True, help="JSONL containing saved pretokenized rows"
    )
    parser.add_argument("--output", required=True)
    args = parser.parse_args()
    root = Path(args.openrlhf)
    # Import only the source under test, avoiding optional GPU/DeepSpeed package
    # initializers. Padding and reduction helpers are the original source too.
    namespace = dict(torch=torch, nn=nn, F=F, List=List, Optional=Optional)
    utility = root / "openrlhf/utils/utils.py"
    source_definitions(utility, {"zero_pad_sequences"}, namespace)
    for name in ("openrlhf", "openrlhf.utils", "openrlhf.utils.utils"):
        sys.modules[name] = types.ModuleType(name)
    sys.modules["openrlhf.utils.utils"].zero_pad_sequences = namespace[
        "zero_pad_sequences"
    ]
    path = root / "openrlhf/datasets/sft_dataset.py"
    spec = importlib.util.spec_from_file_location("tested_sft_dataset", path)
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    source_definitions(root / "openrlhf/models/utils.py", {"masked_mean"}, namespace)
    source_definitions(
        root / "openrlhf/models/loss.py", {"aggregate_loss", "SFTLoss"}, namespace
    )
    rows = [json.loads(line) for line in Path(args.fixtures).open()]

    class Records:
        column_names = list(rows[0])

        def __len__(self):
            return len(rows)

        def __getitem__(self, key):
            return rows[key] if isinstance(key, int) else [row[key] for row in rows]

    class Tokenizer:
        pad_token_id = 0

        def apply_chat_template(self, *_args, **_kwargs):
            raise AssertionError("aligned dataset must not render templates")

        def __call__(self, *_args, **_kwargs):
            raise AssertionError("aligned dataset must not tokenize again")

    strategy = types.SimpleNamespace(
        args=types.SimpleNamespace(data=types.SimpleNamespace()), print=lambda *_: None
    )
    data = module.SFTDataset(Records(), Tokenizer(), 81920, strategy)
    assert data.use_aligned_pretokenized
    torch.manual_seed(42)
    for index, row in enumerate(rows):
        ids, attention, loss = data[index]
        assert ids[0].tolist() == row["input_ids"]
        assert attention[0].tolist() == row["attention_mask"]
        assert loss[0].tolist() == row["loss_mask"]
        expected = torch.zeros(len(row["input_ids"]), dtype=torch.bool)
        blocked = set(row["loss_masked_assistant_message_indices"])
        for message_index, (first, end) in zip(
            row["assistant_message_indices"], row["assistant_target_ranges"]
        ):
            if message_index not in blocked:
                expected[first:end] = True
        assert torch.equal(loss[0, :-1].bool(), expected[1:])
        logits = torch.randn(
            1, ids.shape[1] - 1, 17, dtype=torch.float64, requires_grad=True
        )
        labels = ids[:, 1:] % 17
        logps = logits.log_softmax(-1).gather(-1, labels.unsqueeze(-1)).squeeze(-1)
        got = namespace["SFTLoss"]()(logps, loss[:, :-1])
        wanted = F.cross_entropy(logits[0, expected[1:]], labels[0, expected[1:]])
        torch.testing.assert_close(got, wanted)
        (gradient_a,) = torch.autograd.grad(got, logits, retain_graph=True)
        (gradient_b,) = torch.autograd.grad(wanted, logits)
        torch.testing.assert_close(gradient_a, gradient_b)
    batch = data.collate_fn([data[index] for index in range(len(rows))])
    for i, row in enumerate(rows):
        length = len(row["input_ids"])
        assert batch[0][i, :length].tolist() == row["input_ids"]
        assert not batch[1][i, length:].any() and not batch[2][i, length:].any()
    report = dict(
        status="passed",
        samples=len(rows),
        torch_version=torch.__version__,
        loader_token_differences=0,
        loader_mask_differences=0,
        loss_and_gradient_match=True,
        no_retokenization=True,
        scope="Actual aligned SFTDataset, padding helper, SFTLoss and reduction source on CPU; synthetic logits only; no model forward or training",
        source_sha256={
            str(p.relative_to(root)): hashlib.sha256(p.read_bytes()).hexdigest()
            for p in (
                path,
                utility,
                root / "openrlhf/models/loss.py",
                root / "openrlhf/models/utils.py",
            )
        },
    )
    Path(args.output).write_text(json.dumps(report, indent=2) + "\n")
    print(json.dumps(report))


if __name__ == "__main__":
    main()
