"""Answers refer only to the archived docs, never to live software versions."""
TASKS = {
    "prettier": {
        "question": "In the current Prettier options reference, what is the default value for trailing commas? Give just the option value.",
        "old": "es5", "new": "all", "anchors": ('| `"es5"` |', '| `"all"` |'),
    },
    "vite": {
        "question": "In the current Vite configuration reference, what is the default for json.stringify? Give just the literal value.",
        "old": "false", "new": "auto", "anchors": ("## json.stringify", "- **Default:** `'auto'`"),
    },
    "mkdocs": {
        "question": "Does the current MkDocs configuration reference document relative_to_docs as a special value for validation.links.absolute_links? Answer yes or no.",
        "old": "no", "new": "yes", "anchors": ("validation.links.absolute_links", "has a special value `relative_to_docs`"),
    },
    "eslint": {
        "question": "In the main command-line help listing in the current ESLint CLI reference, which single flag is shown for disabling config file lookup? Give only the flag.",
        "old": "--no-eslintrc", "new": "--no-config-lookup",
        "anchors": ("--no-eslintrc                   Disable", "--no-config-lookup              Disable"),
    },
    "black": {
        "question": "In the current Black usage reference, what is the default number of characters per line? Answer with the integer only.",
        "old": "88", "new": "88", "anchors": ("The default is 88.", "The default is 88."),
    },
    "ruff": {
        "question": "What target-version literal is shown in the current Ruff configuration reference's initial default configuration example? Give just the literal.",
        "old": "py39", "new": "py39", "anchors": ('target-version = "py39"', 'target-version = "py39"'),
    },
}
