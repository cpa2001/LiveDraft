"""Independently replay one-image STM selection from accepted decision evidence."""
import math


def audit_stm1(read, layout):
    from runtime.livestar_game_audit import audit_completed_decisions, native_history_messages
    issues = list(audit_completed_decisions(read))
    key = lambda r: (r['episode_id'], r['proposal'])
    drafts = {key(r): r for r in read('draft_decisions.jsonl')}
    accepted = read('decision_acceptances.jsonl')
    captures = {(r['episode_id'], r['frame_index']): r for r in read('captures.jsonl')}
    gates = read('action_gate_decisions.jsonl')
    admissions = {(r['episode_id'], r['generation_proposal']): r for r in gates if r['gate_fire']}

    def item(row):
        d, gate = drafts[key(row)], admissions[key(row)]
        return dict(proposal=row['proposal'], frame_index=row['frame_index'],
            text=d['text'], path=captures[row['episode_id'], row['frame_index']]['path'],
            selection_score=math.exp(sum(gate['current_nll']) / len(gate['current_nll'])))

    def expected(episode, when, candidate=None):
        rounds = [item(r) for r in sorted(accepted, key=lambda r: r['time'])
            if r['episode_id'] == episode and r['time'] <= when]
        if candidate is not None:
            rounds.append(item(candidate))
        if len(rounds) <= 1:
            return rounds
        # Independent full accepted-history oracle, not the implementation's
        # two-candidate incremental state or ShortTermMemory helper.
        older = min(rounds[:-1], key=lambda r: (r['selection_score'], -r['proposal']))
        return [older, rounds[-1]]

    def trace_ok(trace, wanted):
        if (trace.get('mode') != 'native_recent_stm1' or trace.get('protected_rounds') != 1 or
                trace.get('stm_max_images') != 1 or trace.get('rounds') != wanted):
            issues.append('stm1_selection_or_protected_history_mismatch')

    def payload_ok(paths, context, history, current):
        if len(paths) > 3 or paths != [r['path'] for r in history] + [current]:
            issues.append('stm1_image_limit_or_order_mismatch')
        if context.get('messages', [])[1:] != native_history_messages(history, layout):
            issues.append('stm1_not_native_prompt_or_action_pairing')

    for gate in gates:
        wanted = expected(gate['episode_id'], gate['start'])
        trace_ok(gate.get('history', {}), wanted)
        current = captures[gate['episode_id'], gate['frame_index']]['path']
        payload_ok(gate['image_paths'], gate.get('history_context', {}), wanted, current)
    for event in read('ours_history.jsonl'):
        trace_ok(event, expected(event['episode_id'], event['time']))
        if event['event'] not in {'decision_completed', 'silent'}:
            issues.append('stm1_unexpected_history_event')
    for sc in read('ours_self_checks.jsonl'):
        gate = admissions.get(key(sc))
        if gate is None:
            issues.append('stm1_self_check_without_admission')
            continue
        wanted = expected(sc['episode_id'], gate['start'], candidate=sc)
        payload_ok(sc['image_paths'], sc['context'], wanted, gate['image_paths'][-1])
    if read('ours_stm.jsonl'):
        issues.append('stm1_unexpected_clip_or_silent_frame_memory')
    return sorted(set(issues))
