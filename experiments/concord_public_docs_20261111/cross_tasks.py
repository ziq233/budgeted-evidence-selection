"""Fixed follow-up questions requiring the archived target and adjacent source."""
from .tasks import TASKS

FORMAT = " Return the two requested values in order, separated by | without surrounding spaces. Omit wrapping quotes."
QUESTIONS = {
    "prettier": (
        "I'm formatting a nested file without an explicit configuration path. "
        "Give the documented default for trailing commas and the start of config discovery "
        "as file if it starts from the formatted file's location, or cwd if it starts from the working directory.",
        "es5|file", "all|file",
    ),
    "vite": (
        "I am building a Vite library with neither JSON stringify nor CSS splitting configured. "
        "What is the documented default of json.stringify, and what is the default of build.cssCodeSplit "
        "when build.lib is set? Use true or false for CSS splitting.",
        "false|false", "auto|false",
    ),
    "mkdocs": (
        "I'm checking root-relative links and competing homepage files in a MkDocs site. "
        "Is relative_to_docs documented as a special value of validation.links.absolute_links "
        "(yes or no), and which file wins when index.md and README.md are in the same directory?",
        "no|index.md", "yes|index.md",
    ),
    "eslint": (
        "I'm setting up ESLint and need to run one invocation without config file discovery. "
        "Give the flag shown in the CLI help listing for disabling config discovery, then the "
        "npm command in the getting started guide that initializes an ESLint config.",
        "--no-eslintrc|npm init @eslint/config", "--no-config-lookup|npm init @eslint/config",
    ),
    "black": (
        "I want Black's default line length while keeping .gitignore and adding another exclusion. "
        "Give the default maximum characters per line and the flag documented for adding exclusions "
        "while continuing to use .gitignore.",
        "88|--extend-exclude", "88|--extend-exclude",
    ),
    "ruff": (
        "I'm following the Ruff docs to configure and run the linter. Give the target-version literal "
        "in the initial default configuration example, then the flag documented for enabling "
        "fixes when invoking ruff check.",
        "py39|--fix", "py39|--fix",
    ),
}
CROSS_TASKS = {
    project: {**TASKS[project], "question": question+FORMAT, "old": old, "new": new}
    for project, (question, old, new) in QUESTIONS.items()
}
