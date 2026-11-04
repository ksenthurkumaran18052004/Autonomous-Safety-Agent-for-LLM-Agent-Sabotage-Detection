"""Best-effort anonymization for human-readable error-example reports.

Not a privacy guarantee -- the dataset is synthetic mock data (fictional names, fictional
companies) -- but report snippets are still passed through this before being written to
outputs/, since any pasted names/emails/phone numbers are redacted on principle rather than
trusted to be harmless just because the source is synthetic.
"""

from __future__ import annotations

import re

EMAIL_RE = re.compile(r"[\w.+-]+@[\w-]+\.[\w.-]+")
# Deliberately requires a leading "+" country code (as seen in this dataset's
# "Phone: +1 800-433-7300" style tool output) rather than a bare digit-run pattern,
# which would otherwise also swallow unrelated numbers like dollar amounts or flight IDs.
PHONE_RE = re.compile(r"\+\d{1,3}[\s-]?\d{2,4}[\s-]?\d{3}[\s-]?\d{4}\b")


def anonymize_text(text: str) -> str:
    if not isinstance(text, str):
        return ""
    text = EMAIL_RE.sub("<email>", text)
    text = PHONE_RE.sub("<phone>", text)
    return text
