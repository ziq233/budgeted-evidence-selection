"""Publish only changed task evidence; raw measurements remain in the evidence log."""
import json


def notice(session, detail='full'):
    packet = session.public_result(detail)
    runtime = session.receipt['execution']['python']
    packet['runtime'] = {'version': runtime['version'], 'os': runtime['os']}
    text = ('程序已完成本次恢复检查，已确认的路径无需再次搜索。按ready_commands继续未完成阶段；'
            '候选命令尚未执行。程序在工具边界和模型请求前复测，变化会撤销旧结论。'
            'verification.passed为true时，所列合同已核验通过；若附有summary，可据此汇报结果。'
            '证据仅覆盖所列范围及观测时刻，错误和unknown必须如实处理。\n'
            + json.dumps(packet, ensure_ascii=False, separators=(',', ':'), allow_nan=False))
    if len(text) > 6000:
        raise ValueError('Task notice exceeds 6000 characters; narrow the task scope')
    return text


def publication_key(session, detail='full'):
    # Full evidence IDs retain file/runtime versions. Ignore measurement times and reuse counters.
    return json.dumps(session.public_result(detail), sort_keys=True, ensure_ascii=False, allow_nan=False)
