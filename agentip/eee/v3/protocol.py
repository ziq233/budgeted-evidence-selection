"""One initial notice and measured change events; full hashes stay in the log."""
import json


def encode(receipt):
    if receipt['validity'] != 'observed_snapshot':
        raise ValueError('Cannot render invalidated evidence as a current observation')
    moved = [{'previous': old, 'current': new, 'content_matches_pause':
              'protected_file_changed:' + old not in receipt['blocked'],
              'previous_file_absent': not receipt['files'][old]['exists']}
             for old, new in receipt['locations'].items() if old != new and receipt['files'][new]['exists']]
    runtime = receipt['execution']['python']
    packet = {'version': 'environment/3', 'evidence_id': receipt['evidence_id'][:12],
              'checked_at': receipt['checked_at'], 'workspace': receipt['workspace'],
              'execution': {'python': runtime['executable'], 'version': runtime['version'], 'os': runtime['os']},
              'relocated': moved, 'blocked': receipt['blocked'], 'unknown': receipt['unknown'],
              'content_unchanged_since_pause': receipt['content_unchanged'],
              'next_command_candidate': receipt['next_argv'],
              'remaining': '执行下一步并核验新产物',
              'result_verifier': receipt['verification_contract'] or '未配置；结果仍需自行核验'}
    text = (
        '以下事实由程序在当前工作区实测。仅为寻找下列已确认路径，不必再列目录；'
        '下一步命令是已识别参数生成的候选，尚未执行，不保证业务兼容性。'
        '程序在工具调用后复测范围内文件；写操作和未知命令会先作废旧证据。'
        '复测未变时不重复通知，发生变化或产生核验结论时才附上新证据。'
        '证据是标注时刻的快照，不保证此后没有外部修改。遇到新错误、变化或 unknown，仍需调查。'
        '新产物必须核验；只有工具结果明确给出 verification.passed=true 才表示所列合同已通过。'
        '原工具错误始终保留。\n' + json.dumps(packet, ensure_ascii=False, separators=(',', ':')))
    if len(text) > 5000:
        raise ValueError('v3 notice exceeds 5000 characters; narrow task scope, no truncation applied')
    return text


def change_notice(receipt):
    """Only emitted when a fresh observation contradicts the previous one."""
    return '程序复测发现相关状态变化，旧证据已失效：' + json.dumps({
        'evidence_id': receipt['evidence_id'][:12], 'blocked': receipt['blocked'],
        'unknown': receipt['unknown'], 'verification': receipt['verification'],
        'next_command_candidate': receipt['next_argv'],
    }, ensure_ascii=False, separators=(',', ':'))


def publication_key(receipt):
    """Ignore timestamps/timing so unchanged observations cost no new prompt text."""
    return (receipt['evidence_id'], receipt['next_step_executed'],
            json.dumps(receipt['verification'], sort_keys=True, ensure_ascii=False))
