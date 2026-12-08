# Contributing

This repository is a research prototype for monitoring agent transcripts. We welcome
reproducibility reports, test cases, documentation corrections and well-scoped
improvements to detection and evaluation.

## Get started

Use Python 3.10 or newer and install the lightweight monitor in a virtual environment:

```bash
python -m venv .venv
# Activate the environment for your platform.
python -m pip install -e ".[test]"
python -m pytest tests/test_cli.py tests/test_monitor.py tests/test_visibility.py -q
```

The monitor can be exercised with synthetic fixtures without access to the MRT
dataset, API credentials, a GPU or the dashboard dependencies.

## Changes and evidence

- Discuss substantial detector or evaluation changes in an issue first.
- Include a minimal synthetic reproduction and regression test for a bug.
- Keep historical evaluation results intact; report new results separately.
- Do not expose hidden system messages or evaluation labels to the monitor.
- For an added detector, report both false positives and false negatives and
  distinguish observed tool execution from narration.
- Avoid posting private transcripts, credentials or raw user data in issues or PRs.
- Describe known limitations and how to reproduce the behavior.

## Rights and attribution

Before contributing code or redistributing artifacts, confirm that you have permission
to do so. The referenced MRT dataset has separate terms; do not upload its raw
transcripts or assume a code license covers the data. The maintainers must settle the
repository's code licensing before public redistribution or package publication.
