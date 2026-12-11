def compare_facts(before, current):
    """Compare measurements without assigning effects to task steps."""
    changed, missing, unchanged, added = [], [], [], []
    for path, fact in current["files"].items():
        previous = before["files"].get(path)
        if not fact["exists"]:
            missing.append(path)
        elif previous is None or not previous["exists"]:
            added.append(path)
        elif previous["sha256"] != fact["sha256"]:
            changed.append(path)
        else:
            unchanged.append(path)
    unavailable = [name for name, value in current["modules"].items() if not value["discoverable"]]
    module_changed = [name for name, value in current["modules"].items()
                      if name in before["modules"] and value != before["modules"][name] and value["discoverable"]]
    runtime_changed = any(before["python"][field] != current["python"][field]
                          for field in ("version", "os", "machine"))
    return {"files_changed": sorted(changed), "files_missing": sorted(missing), "files_added": sorted(added),
            "files_unchanged": sorted(unchanged), "modules_missing": sorted(unavailable),
            "modules_changed": sorted(module_changed), "runtime_changed": runtime_changed,
            "commands_missing": sorted(name for name, path in current["commands"].items() if path is None)}


def scope(plan):
    return {"recent_tool_calls": len(plan["call_ids"]), "history_total": plan["history_total"],
            "dependencies": "static_candidates", "compatibility_proven": False}


def analyze(old_plan, plan, before, current):
    """Separate file-result invalidation from requirements for future execution."""
    delta = compare_facts(before, current)
    missing, unavailable = delta["files_missing"], delta["modules_missing"]
    module_changed, runtime_changed = delta["modules_changed"], delta["runtime_changed"]
    version_unknown = [name for name, value in current["modules"].items()
                       if value["discoverable"] and not value["stdlib"] and value["version"] is None]
    dirty = set(delta["files_changed"] + missing + delta["files_added"])
    affected = {}
    steps = {}
    for name in old_plan["steps"].keys() | plan["steps"].keys():
        prior, latest = old_plan["steps"].get(name, {}), plan["steps"].get(name, {})
        steps[name] = {key: sorted(set(prior.get(key, [])) | set(latest.get(key, [])))
                       for key in ("source_files", "inputs", "outputs", "modules")}
    # Only file dependencies propagate to old results. Losing an execution
    # dependency does not, by itself, change a previously produced artifact.
    while True:
        old_dirty = set(dirty)
        for name, step in sorted(steps.items()):
            causes = []
            for path in step["source_files"] + step["inputs"]:
                if path in dirty:
                    causes.append("file:" + path)
            if causes:
                affected[name] = {"causes": sorted(set(causes)), "outputs": step["outputs"],
                                  "action": "recompute"}
                dirty.update(step["outputs"])
        if dirty == old_dirty:
            break
    # Use the latest code for execution requirements. A removed import may
    # affect old provenance, but is not a dependency of the new invocation.
    execution_checks = {}
    for name, step in sorted(plan["steps"].items()):
        causes = ["missing_module:" + module for module in step["modules"] if module in unavailable]
        causes.extend("missing_file:" + path for path in step["source_files"] + step["inputs"] if path in missing)
        required_missing = bool(causes)
        causes.extend("changed_module:" + module for module in step["modules"] if module in module_changed)
        if runtime_changed:
            causes.append("python_runtime_changed")
        if causes:
            execution_checks[name] = {
                "causes": sorted(set(causes)),
                "action": "dependency_required" if required_missing else "revalidate",
            }
    unknown = list(plan["unknown"])
    unknown.extend(f"{name}:{item}" for name, step in plan["steps"].items() for item in step["unknown"])
    unknown.extend("module_version_unknown:" + name for name in version_unknown)
    affected_outputs = {path for step in affected.values() for path in step["outputs"]}
    stale_outputs = sorted(path for path in affected_outputs if current["files"].get(path, {}).get("exists"))
    return {**delta, "stale_outputs": stale_outputs, "affected_steps": affected,
            "execution_checks": execution_checks,
            "unknown": sorted(set(unknown)),
            "scope": scope(plan)}
