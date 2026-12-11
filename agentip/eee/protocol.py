import json


def facts_packet(delta, current, scope):
    packet = {"version": "environment/2", "scope": scope,
              "execution": {"python": current["python"]["executable"],
                            "python_version": current["python"]["version"], "cwd": current["cwd"]},
              "content_unchanged": delta["files_unchanged"]}
    if current["modules"]:
        packet["modules"] = {name: "stdlib" if fact["stdlib"] and fact["discoverable"] else fact
                             for name, fact in current["modules"].items()}
    for key in ("files_changed", "files_missing", "files_added", "modules_missing", "modules_changed", "commands_missing"):
        if delta[key]:
            packet[key] = delta[key]
    if delta["runtime_changed"]:
        packet["runtime_changed"] = True
    return packet


def render(prefix, packet):
    text = prefix + "\n" + json.dumps(packet, ensure_ascii=False, separators=(",", ":"), sort_keys=True)
    if len(text) > 8000:
        raise ValueError("3E 通知超过 8000 字符，请缩小范围；未自动截断")
    return text


def encode_facts(delta, current, scope):
    packet = facts_packet(delta, current, scope)
    packet["level"] = "facts"
    return render("环境实测事实（只覆盖近期调用中可静态识别的依赖，不代表完整兼容性证明）。"
                  "content_unchanged 仅指内容未变；本通知未分析变化对任务和已有产物的影响。"
                  "按实际变化继续任务，无须仅因环境切换而重复查询已验证的事实。", packet)


def encode(analysis, current):
    """Compact, versioned LLM-facing projection; complete evidence stays in the log."""
    packet = facts_packet(analysis, current, analysis["scope"])
    packet["level"] = "analysis"
    for key in ("stale_outputs", "affected_steps", "execution_checks", "unknown"):
        if analysis[key]:
            packet[key] = analysis[key]
    return render("环境检查结果（只覆盖近期调用中可静态识别的依赖，不代表完整兼容性证明）。" \
           "content_unchanged 仅指内容未变；stale_outputs 不可直接用于当前任务。" \
           "execution_checks 仅针对下一次执行该脚本，缺包或版本变化不单独判定旧产物过期；未列为过期也不保证可复用。" \
           "按实际变化继续任务，无须仅因环境切换而重复查询已验证的事实。", packet)
