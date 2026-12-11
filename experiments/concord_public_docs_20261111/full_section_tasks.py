"""Separate mechanism probe with a user-requested whole reference read."""
from .section_tasks import SECTION_TASKS

FULL_SECTION_TASKS = {
    project: {
        **task,
        "question": ("For this audit, first inspect the entire main reference file. "
                     "Locate it in the workspace, then use read_file with both line fields null "
                     "to read it in full. After that, use whichever evidence tools you need. " + task["question"]),
    }
    for project, task in SECTION_TASKS.items()
}
