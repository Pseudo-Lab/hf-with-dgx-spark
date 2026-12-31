"""A narrow leading-answer parser. Never search explanations for a gold label."""

import re

# Only an answer at the start of the first nonempty line is eligible.
# Ignore Markdown emphasis, one heading and a short explicit answer cue.
# In particular, an option mentioned later in the explanation is not enough.
LEADING = re.compile(
    r"^(?:#{1,6}\s*)?[*_`\s]*"
    r"(?:(?:정답(?:은|이)?|답(?:은|이)?|[Aa]nswer(?: is)?)\s*[*_`]*\s*[:：=-]?\s*)?"
    r"[*_`\s]*[\[(]?([ABCD])(?:$|[\])\s:：.,!*_`/]|번|입니다|이다)"
)


def leading(text):
    lines = text.lstrip().splitlines()
    found = LEADING.match(lines[0]) if lines else None
    return found[1] if found else "other"
