"""Release checklists drawn from named sections of archived real references."""
from .tasks import TASKS

FORMAT = (" Verify the listed sections in the workspace before answering. "
          "Return the requested fields in order separated by |, with no spaces around |, "
          "no quotes, no backticks and no prose.")
CHECKLISTS = {
    "prettier": (
        "I'm reviewing the formatter defaults before a release. In the Prettier options reference, "
        "check the sections Print Width, Tab Width, Tabs, Semicolons, Quotes, Quote Props, JSX Quotes "
        "and Trailing Commas. Give the eight documented defaults in exactly that order. "
        "Use true or false for boolean fields.",
        "80|2|false|true|false|as-needed|false|es5",
        "80|2|false|true|false|as-needed|false|all",
    ),
    "vite": (
        "I need a Vite build and asset baseline for a project with package.json that builds a library. "
        "From Shared Options and Build Options, give the documented defaults for publicDir, cacheDir, "
        "css.devSourcemap, json.namedExports, json.stringify and appType, followed by "
        "the default for build.cssCodeSplit specifically when build.lib is set. "
        "Use true or false for boolean fields.",
        "public|node_modules/.vite|false|true|false|spa|false",
        "public|node_modules/.vite|false|true|auto|spa|false",
    ),
    "mkdocs": (
        "I'm preparing a MkDocs build checklist. Check Documentation layout, Build directories and Preview controls, "
        "then confirm homepage precedence in the writing guide. In order, tell me whether validation accepts "
        "relative_to_docs for absolute links (yes/no), the default docs_dir, the default site_dir, "
        "the default use_directory_urls, the default strict, and the winning filename when index.md and "
        "README.md coexist in one directory.",
        "no|docs|site|true|false|index.md",
        "yes|docs|site|true|false|index.md",
    ),
    "eslint": (
        "I need a non-writing ESLint CI invocation for text from stdin. Verify the main CLI help listing and the sections "
        "Basic Configuration, Fix Problems, Use stdin, Handle Warnings and Output. In order, give "
        "the configuration-discovery disabling flag in the main help listing, the fix flag that does not write to disk, "
        "the flag for supplying a filename for stdin, the integer max-warnings setting that disables the threshold, "
        "the default formatter name, and the exit code when --exit-on-fatal-error encounters a fatal parser error.",
        "--no-eslintrc|--fix-dry-run|--stdin-filename|-1|stylish|2",
        "--no-config-lookup|--fix-dry-run|--stdin-filename|-1|stylish|2",
    ),
    "black": (
        "I need a Black CI and editor integration checklist. In Command line options and Writeback and reporting, "
        "check the relevant sections for --check, --diff, --line-ranges and --fast. In order give the --check "
        "exit codes for unchanged files, would reformat, and internal error; then whether --diff writes files "
        "(yes/no), whether --line-ranges can go in pyproject.toml (yes/no), its first valid line number, and "
        "whether --fast disables the AST safety check (yes/no).",
        "0|1|123|no|no|1|yes",
        "0|1|123|no|no|1|yes",
    ),
    "ruff": (
        "I'm auditing a Ruff repository setup. Review Config file discovery, Python file discovery, "
        "Default inclusions and Jupyter Notebook discovery. In order, give the winning filename when "
        "the three supported config names coexist, the reference point for relative paths when --config "
        "explicitly supplies a file (cwd or config-directory), whether Ruff merges parent configs (yes/no), "
        "the number of documented default inclusion patterns, whether notebooks are both linted and formatted "
        "by default in versions 0.6.0 and above (yes/no), and the setting for adding extra include patterns.",
        ".ruff.toml|cwd|no|4|yes|extend-include",
        ".ruff.toml|cwd|no|4|yes|extend-include",
    ),
}
SECTION_TASKS = {
    key: {**TASKS[key], "question": question+FORMAT, "old": old, "new": new}
    for key, (question, old, new) in CHECKLISTS.items()
}
