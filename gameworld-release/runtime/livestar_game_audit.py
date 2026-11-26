"""Read-only correspondence checks on the new policy's completed trace."""
import math

from runtime.livestar_wait_reference import INITIAL_WAIT_NLL


def assistant_text(message):
    if message.get('role') != 'assistant':
        return None
    content = message.get('content')
    if isinstance(content, str):
        return content
    if isinstance(content, list) and all(p.get('type') == 'text' for p in content):
        return ''.join(p.get('text', '') for p in content)
    return None


def native_inline_content(history, *, allow_invalid=False):
    """Reconstruct Qwen3-VL's original parsed-action memory from actual replies.

    Raw prose remains the scoring target; native General stores parsed actions
    (and argument reasoning), not assistant messages containing that prose.
    """
    from agents.harness.memory import MemoryEntry
    from agents.mm_agents.base.base_client import BaseClient
    from agents.mm_agents.qwen_common.general import QwenGeneralAgent
    screen = [dict(type='text', text='Game screen:\n'),
        dict(type='image_url', image_url=dict(url='<image_placeholder>'))]
    content = [dict(type='text', text='## Action History\n')] if history else []
    for item in history:
        action = QwenGeneralAgent._parse_tool_call_text(item['text'])
        if action is None and not allow_invalid:
            raise ValueError('Native history contains an unparseable submitted action')
        content.extend(screen)
        reasoning = BaseClient._extract_action_reasoning(action)
        for field, text in [('reasoning', reasoning),
                ('action', BaseClient._serialize_action_for_memory(action))]:
            if text:
                entry = MemoryEntry(type='text', role='assistant', field=field, text=text)
                content.append(dict(type='text', text=BaseClient._format_memory_text_entry(
                    entry, as_action_history=True)))
    return content + screen


def audit_ours_game(read, theta, wait_ids=None, wait_output=None, reference_mode='private_self_check',
        excluded_token_ids=None, memory_mode='clip_stm', observation_mode='async',
        native_history_layout='chat', native_history_update='submitted', history_update='legacy'):
    issues = []
    key = lambda row: (row['episode_id'], row['proposal'])
    references = {key(r): r for r in read('action_gate_references.jsonl')}
    checks = read('action_gate_decisions.jsonl')
    self_checks = {key(r): r for r in read('ours_self_checks.jsonl')}
    full_wait = reference_mode == 'full_wait_self_check'
    executed_wait = reference_mode in {'last_executed_wait', 'full_wait_self_check'}
    arrival = reference_mode in {'arrival_score', 'last_executed_wait'}
    initial_scores = {key(r): r for r in read('wait_initial_scores.jsonl')}
    checks_by_id = {(r['episode_id'], r['check_id']): r for r in checks}
    if arrival and self_checks:
        issues.append('wait_arrival_reference_has_extra_self_check')
    if executed_wait and initial_scores:
        issues.append('wait_unexpected_initial_score_request')
    generations = read('async_generations.jsonl')
    lifecycles = {key(r): r for r in read('async_actions.jsonl')}
    commits = {key(r): r for r in read('async_commits.jsonl')}
    drafts = {key(r): r for r in read('draft_decisions.jsonl')}
    submissions = {key(r): r for r in read('action_submissions.jsonl')} if executed_wait else {}
    initial = {k for k, r in references.items() if wait_ids is not None and r.get('initialization_only')}
    expected = {k for k, r in submissions.items() if
        r['action'].get('action') == 'wait' and r['action'].get('semantic_controls') == 'wait'} if executed_wait else commits.keys()
    if references.keys() - initial != expected or not expected <= commits.keys():
        issues.append('ours_reference_commit_mismatch')
    if any(k[1] != 0 or k in commits for k in initial):
        issues.append('wait_initial_reference_committed_as_action')
    for identity, ref in references.items():
        sc, draft = self_checks.get(identity), drafts.get(identity)
        if executed_wait and identity in initial:
            if (ref.get('reference_kind') != 'initial_floor' or ref.get('self_check') or
                    ref['token_ids'] != list(wait_ids or ()) or
                    ref['token_nll'] != [INITIAL_WAIT_NLL]*len(wait_ids or ()) or
                    ref['frame_index'] != -1 or ref.get('source_check_id') is not None or
                    ref.get('generation_context_sha256') is not None or
                    ref.get('score_context_sha256') is not None):
                issues.append('wait_invalid_initial_floor')
            continue
        if full_wait:
            submit, commit = submissions.get(identity), commits.get(identity)
            source = checks_by_id.get((ref['episode_id'], ref.get('source_check_id')))
            if (not submit or not commit or submit['time'] != ref['time'] or
                    commit['time'] != ref['time'] or submit['frame_index'] != ref['frame_index'] or
                    submit['action'].get('semantic_controls') != 'wait' or
                    submit['action'].get('action') != 'wait'):
                issues.append('wait_reference_without_executed_wait')
            if (not source or not source['gate_fire'] or source['generation_proposal'] != ref['proposal'] or
                    source['frame_index'] != ref['frame_index']):
                issues.append('wait_reference_not_from_its_admitting_check')
            if (ref.get('reference_kind') != 'full_wait_self_check' or not ref.get('self_check') or
                    not sc or sc['time'] > ref['time'] or sc['token_ids'] != ref['token_ids'] or
                    sc['token_nll'] != ref['token_nll']):
                issues.append('full_wait_reference_not_self_checked')
            if not draft or draft.get('body_token_ids') != ref['token_ids']:
                issues.append('full_wait_reference_not_complete_generated_output')
            if excluded_token_ids is None or ref['scored_indices'] != [i for i, t in
                    enumerate(ref['token_ids']) if t not in set(excluded_token_ids)]:
                issues.append('full_wait_reference_incomplete_scored_span')
            actual_history = False
            if sc and draft and len(sc['context']['messages']) >= 2:
                messages = sc['context']['messages']
                if memory_mode in {'native_recent', 'native_recent_stm1'} and native_history_layout == 'inline_action_history':
                    expected_tail = native_inline_content([draft])[1:]
                    actual_history = (messages[-1]['role'] == 'user' and
                        messages[-1]['content'][-len(expected_tail):] == expected_tail)
                else:
                    actual_history = assistant_text(messages[-2]) == draft['text']
            if not actual_history:
                issues.append('full_wait_self_check_not_actual_history')
            if sc and (len(sc['image_paths']) < 2 or sc['image_paths'][-1] != sc['image_paths'][-2]):
                issues.append('ours_self_check_birth_frame_not_repeated')
            continue
        if arrival:
            source = (initial_scores.get(identity) if identity in initial else
                checks_by_id.get((ref['episode_id'], ref.get('source_check_id'))))
            if ref.get('self_check') or ref.get('reference_kind') != 'arrival_score':
                issues.append('wait_reference_not_arrival_score')
            if (not source or source['frame_index'] != ref['frame_index'] or
                    source['token_ids'] != ref['token_ids'] or
                    source.get('token_nll', source.get('current_nll')) != ref['token_nll'] or
                    source.get('time', source.get('ready')) > ref['time'] or
                    source.get('score_context_sha256', source.get('context_sha256')) != ref.get('score_context_sha256')):
                issues.append('wait_reference_not_reused_arrival_score')
            if identity not in initial and (not source or not source['gate_fire'] or
                    source['generation_proposal'] != ref['proposal']):
                issues.append('wait_reference_not_from_its_admitting_check')
            if ref['token_ids'] != list(wait_ids or ()):
                issues.append('wait_reference_not_canonical_tokens')
            if executed_wait:
                submit, commit = submissions.get(identity), commits.get(identity)
                if (not submit or not commit or submit['time'] != ref['time'] or
                        commit['time'] != ref['time'] or submit['frame_index'] != ref['frame_index'] or
                        submit['action'].get('semantic_controls') != 'wait' or
                        submit['action'].get('action') != 'wait'):
                    issues.append('wait_reference_without_executed_wait')
            continue
        if (not sc or not ref.get('self_check') or sc['time'] > ref['time'] or
                sc['token_ids'] != ref['token_ids'] or sc['token_nll'] != ref['token_nll']):
            issues.append('ours_reference_not_from_self_check')
        if wait_ids is not None:
            if ref['token_ids'] != list(wait_ids):
                issues.append('wait_reference_not_canonical_tokens')
            if not wait_output or not sc or sc['context']['messages'][-2] != dict(role='assistant', content=wait_output):
                issues.append('wait_reference_not_private_wait_self_check')
        elif not draft or draft['token_ids'][:len(ref['token_ids'])] != ref['token_ids']:
            issues.append('ours_reference_not_generated_tokens')
        if sc and (len(sc['image_paths']) < 2 or sc['image_paths'][-1] != sc['image_paths'][-2]):
            issues.append('ours_self_check_birth_frame_not_repeated')
    fired = {}
    for c in checks:
        ref = references.get((c['episode_id'], c['reference_proposal']))
        if (not ref or ref['time'] > c['start'] or ref['token_ids'] != c['token_ids'] or
                ref['token_nll'] != c['reference_nll'] or ref['scored_indices'] != c['scored_indices']):
            issues.append('ours_fixed_reference_changed')
        if executed_wait:
            preceding = [r for r in references.values() if
                r['episode_id'] == c['episode_id'] and r['time'] <= c['start']]
            latest = max(preceding, key=lambda r: r['time'], default=None)
            if not latest or latest['proposal'] != c['reference_proposal']:
                issues.append('wait_reference_not_latest_executed_wait')
            if not ref or c.get('reference_kind') != ref.get('reference_kind'):
                issues.append('wait_reference_kind_mismatch')
            if (c['episode_id'], 0) not in initial:
                issues.append('wait_missing_initial_floor')
        indices = c['scored_indices']
        if not indices or len(c['current_nll']) != len(c['token_ids']):
            issues.append('ours_invalid_score_span')
            continue
        statistic = max(c['current_nll'][i] - c['reference_nll'][i] for i in indices)
        if (c['gate_theta'] != theta or not math.isclose(statistic, c['gate_statistic'], abs_tol=1e-9) or
                c['gate_fire'] != (statistic > theta) or c.get('allowed', c['gate_fire']) != c['gate_fire']):
            issues.append('ours_top1_decision_mismatch')
        proposal = c['generation_proposal']
        if c['gate_fire']:
            if proposal is None or (c['episode_id'], proposal) in fired:
                issues.append('ours_invalid_gate_admission')
            fired[c['episode_id'], proposal] = c
        elif proposal is not None:
            issues.append('ours_generation_on_silence')
    births = set()
    for g in generations:
        trigger, identity = g['trigger'], key(g)
        if wait_ids is not None and trigger != 'nll_gate':
            issues.append('wait_generation_bypassed_gate')
        if trigger == 'bootstrap':
            if g['episode_id'] in births:
                issues.append('ours_repeated_bootstrap')
            births.add(g['episode_id'])
        elif trigger == 'nll_gate':
            c = fired.get(identity)
            if not c or c['frame_index'] != g['frame_index']:
                issues.append('ours_generation_without_nll_gate')
        elif trigger in {'action_completion', 'decision_retry'}:
            previous = lifecycles.get((g['episode_id'], g['proposal']-1))
            if previous and previous['action_end'] > g['start']:
                issues.append('ours_renewal_before_action_completion')
            if trigger == 'action_completion' and (not previous or not previous['executed']):
                issues.append('ours_completion_without_executed_action')
        else:
            issues.append('ours_unknown_generation_trigger')
    if wait_ids is not None:
        for event in read('ours_stm.jsonl'):
            if event['event'] != 'commit':
                continue
            draft = drafts.get(key(event))
            if not draft or event['clips'][-1]['caption'] != draft['text']:
                issues.append('wait_hypothesis_replaced_real_history')
    if memory_mode == 'native_recent':
        if history_update == 'completed_decisions':
            issues.extend(audit_accepted_native_history(read, native_history_layout))
        else:
            issues.extend(audit_native_recent_history(read, native_history_layout, native_history_update))
    if memory_mode == 'native_recent_stm1':
        from runtime.native_recent_stm1_audit import audit_stm1
        issues.extend(audit_stm1(read, native_history_layout))
    if observation_mode == 'action_complete':
        issues.extend(audit_post_action_observation(read))
    return sorted(set(issues))


def audit_post_action_observation(read):
    """Check capture intervals as well as the frame actually used by each gate."""
    issues = []
    captures = read('captures.jsonl')
    frames = {(r['episode_id'], r['frame_index']): r for r in captures}
    actions = read('async_actions.jsonl')
    for frame in captures:
        if frame.get('role') != 'actor':
            issues.append('post_action_background_capture')
        for action in actions:
            if (action['episode_id'] == frame['episode_id'] and action.get('action_submit') is not None and
                    frame['capture_start_mono'] < action['action_end'] and
                    frame['capture_end_mono'] > action['action_submit']):
                issues.append('post_action_capture_overlaps_execution')
                break
    for check in read('action_gate_decisions.jsonl'):
        frame = frames.get((check['episode_id'], check['frame_index']))
        if not frame:
            issues.append('post_action_missing_gate_capture')
            continue
        preceding = [a for a in actions if a['episode_id'] == check['episode_id'] and
            a['generation_start'] < check['start']]
        previous = max(preceding, key=lambda a: a['generation_start'], default=None)
        if previous and frame['capture_start_mono'] < previous['action_end']:
            issues.append('post_action_evidence_before_completion')
        if frame['capture_end_mono'] > check['start']:
            issues.append('post_action_gate_before_capture_end')
    return sorted(set(issues))


def audit_native_recent_history(read, native_history_layout='chat', native_history_update='submitted'):
    """Verify history against submitted actions and explicitly recorded rejections."""
    issues = []
    if native_history_layout not in {'chat', 'inline_action_history'}:
        return ['native_recent_unknown_history_layout']
    if native_history_update not in {'submitted', 'completed_decisions'}:
        return ['native_recent_unknown_history_update']
    key = lambda r: (r['episode_id'], r['proposal'])
    drafts = {key(r): r for r in read('draft_decisions.jsonl')}
    submissions = read('action_submissions.jsonl')
    events = read('ours_history.jsonl')
    invalid_events = [r for r in events if r['event'] == 'invalid_decision']
    history_rounds = list(submissions)
    include_invalid = native_history_update == 'completed_decisions'
    if include_invalid:
        lifecycles = {key(r): r for r in read('async_actions.jsonl')}
        rejected = {k for k, r in lifecycles.items() if r.get('error') == 'invalid_action'}
        invalid_keys = [key(r) for r in invalid_events]
        if set(invalid_keys) != rejected or len(invalid_keys) != len(set(invalid_keys)):
            issues.append('native_recent_invalid_round_mismatch')
        submitted_keys = {key(r) for r in submissions}
        for event in invalid_events:
            identity = key(event)
            lifecycle, draft = lifecycles.get(identity), drafts.get(identity)
            if (not lifecycle or not draft or identity in submitted_keys or
                    lifecycle.get('error') != 'invalid_action' or lifecycle.get('executed') or
                    not lifecycle.get('history_committed') or
                    lifecycle.get('action_submit') is not None or
                    event.get('frame_index') != lifecycle.get('frame_index') or
                    event['time'] < lifecycle['generation_ready'] or event['time'] > lifecycle['action_end']):
                issues.append('native_recent_invalid_round_not_current_rejection')
        history_rounds.extend(invalid_events)
    elif invalid_events:
        issues.append('native_recent_unexpected_invalid_history')
    captures = {(r['episode_id'], r['frame_index']): r for r in read('captures.jsonl')}
    checks = read('action_gate_decisions.jsonl')
    admitted = {(r['episode_id'], r['generation_proposal']): r for r in checks if r['gate_fire']}
    if read('ours_stm.jsonl'):
        issues.append('native_recent_used_stm')

    def prior(episode, time):
        return sorted([r for r in history_rounds if r['episode_id'] == episode and r['time'] <= time],
            key=lambda r: r['time'])[-2:]

    def check_history(trace, expected):
        actual = trace.get('rounds', [])
        if trace.get('mode') != 'native_recent' or trace.get('memory_rounds') != 2 or len(actual) != len(expected):
            issues.append('native_recent_wrong_rounds')
            return
        for item, submit in zip(actual, expected):
            draft = drafts.get(key(submit), {})
            cap = captures.get((submit['episode_id'], submit['frame_index']))
            if (item.get('proposal') != submit['proposal'] or item.get('frame_index') != submit['frame_index'] or
                    item.get('text') != draft.get('text') or (cap and item.get('path') != cap['path'])):
                issues.append('native_recent_not_latest_completed_history' if include_invalid
                    else 'native_recent_not_latest_submitted_history')

    for c in checks:
        trace = c.get('history', {})
        check_history(trace, prior(c['episode_id'], c['start']))
        cap = captures.get((c['episode_id'], c['frame_index']))
        paths = [r['path'] for r in trace.get('rounds', [])]
        if len(c['image_paths']) != len(paths)+1 or c['image_paths'][:-1] != paths or (
                cap and c['image_paths'][-1] != cap['path']):
            issues.append('native_recent_input_images_mismatch')
    for event in events:
        check_history(event, prior(event['episode_id'], event['time']))
    commits = {key(r) for r in read('ours_history.jsonl') if r['event'] == 'commit'}
    if commits != {key(r) for r in submissions}:
        issues.append('native_recent_missing_history_commit')
    for sc in read('ours_self_checks.jsonl'):
        source, draft = admitted.get(key(sc)), drafts.get(key(sc))
        if not source or not draft:
            issues.append('native_recent_self_check_without_candidate')
            continue
        history = (source.get('history', {}).get('rounds', []) + [dict(
            path=source['image_paths'][-1], text=draft['text'])])[-2:]
        messages = sc['context']['messages']
        expected_paths = [r['path'] for r in history] + [source['image_paths'][-1]]
        if native_history_layout == 'inline_action_history':
            if sc['image_paths'] != expected_paths or [m['role'] for m in messages] != ['system', 'user']:
                issues.append('native_recent_self_check_history_mismatch')
            elif messages[1]['content'] != native_inline_content(history, allow_invalid=include_invalid):
                issues.extend(['native_recent_self_check_history_mismatch', 'native_recent_not_native_user_format'])
            continue
        roles = ['system'] + ['user', 'assistant']*len(history) + ['user']
        if sc['image_paths'] != expected_paths or [m['role'] for m in messages] != roles:
            issues.append('native_recent_self_check_history_mismatch')
            continue
        for i, item in enumerate(history):
            if assistant_text(messages[2+2*i]) != item['text']:
                issues.append('native_recent_self_check_history_mismatch')
        expected_user = [dict(type='text', text='Game screen:\n'),
            dict(type='image_url', image_url=dict(url='<image_placeholder>'))]
        if any(m['content'] != expected_user for m in messages if m['role'] == 'user'):
            issues.append('native_recent_not_native_user_format')
    return sorted(set(issues))


def audit_completed_decisions(read):
    """Cross-check history acceptance with independent supervisor lifecycle logs."""
    issues = []
    key = lambda r: (r['episode_id'], r['proposal'])
    accepted = read('decision_acceptances.jsonl')
    records = {key(r): r for r in accepted}
    events = [r for r in read('ours_history.jsonl') if r['event'] == 'decision_completed']
    history = {key(r): r for r in events}
    lives = {key(r): r for r in read('async_actions.jsonl')}
    drafts = {key(r): r for r in read('draft_decisions.jsonl')}
    generations = {key(r): r for r in read('async_generations.jsonl')}
    decisions = {key(r): r for r in read('decisions.jsonl')}
    if len(records) != len(accepted) or len(history) != len(events):
        issues.append('native_completed_duplicate_acceptance')
    expected = {k for k, r in lives.items() if r.get('validation_start') is not None or
        r['executed'] or r.get('error') == 'invalid_action'}
    if records.keys() != expected or history.keys() != expected:
        issues.append('native_completed_missing_history_acceptance')
    for k, life in lives.items():
        if (bool(life.get('history_committed')) != (k in records) or
                life.get('history_accepted_at') != records.get(k, {}).get('time')):
            issues.append('native_completed_lifecycle_mismatch')
    for k, row in records.items():
        life, draft, gen, event, decision = (d.get(k) for d in (lives, drafts, generations, history, decisions))
        if not all((life, draft, gen, event, decision)):
            issues.append('native_completed_without_finished_decision')
            continue
        if (any(r['frame_index'] != row['frame_index'] for r in (life, draft, gen, event, decision)) or
                row['base_action_seq'] != gen['base_action_seq'] or row['action_seq'] != gen['base_action_seq']):
            issues.append('native_completed_stale_identity')
        validation = life.get('validation_start')
        if (event['time'] != row['time'] or validation is None or
                not draft['time'] <= life['generation_ready'] <= row['time'] <= validation <= life['action_end'] or
                (life['executed'] and validation > life['action_submit'])):
            issues.append('native_completed_wrong_acceptance_time')
    return sorted(set(issues))


def native_history_messages(rounds, layout):
    if layout == "inline_action_history":
        return [dict(role="user", content=native_inline_content(rounds, allow_invalid=True))]
    """Qwen3.5 retains nonempty raw replies; empty replies leave user-only rounds."""
    user = [dict(type='text', text='Game screen:\n'),
        dict(type='image_url', image_url=dict(url='<image_placeholder>'))]
    messages = []
    for r in rounds:
        # Native _history_messages merges adjacent historical entries by role.
        if messages and messages[-1]['role'] == 'user':
            messages[-1]['content'].extend(user)
        else:
            messages.append(dict(role='user', content=list(user)))
        if r['text'].strip():
            messages.append(dict(role='assistant', content=[dict(type='text', text=r['text'])]))
    return messages + [dict(role='user', content=user)]


def audit_accepted_native_history(read, layout):
    history_update = 'completed_decisions'
    """Verify rolling history against its explicitly recorded acceptance boundary."""
    issues = []
    completed = history_update == 'completed_decisions'
    if history_update not in {'submitted', 'completed_decisions'}:
        issues.append('native_recent_unknown_history_update')
    if completed:
        issues.extend(audit_completed_decisions(read))
    key = lambda r: (r['episode_id'], r['proposal'])
    drafts = {key(r): r for r in read('draft_decisions.jsonl')}
    submissions = read('action_submissions.jsonl')
    accepted = read('decision_acceptances.jsonl') if completed else submissions
    captures = {(r['episode_id'], r['frame_index']): r for r in read('captures.jsonl')}
    checks = read('action_gate_decisions.jsonl')
    admitted = {(r['episode_id'], r['generation_proposal']): r for r in checks if r['gate_fire']}
    if read('ours_stm.jsonl'):
        issues.append('native_recent_used_stm')

    def prior(episode, time):
        return sorted([r for r in accepted if r['episode_id'] == episode and r['time'] <= time],
            key=lambda r: r['time'])[-2:]

    def check_history(trace, expected):
        actual = trace.get('rounds', [])
        if trace.get('mode') != 'native_recent' or trace.get('memory_rounds') != 2 or len(actual) != len(expected):
            issues.append('native_recent_wrong_rounds')
            return
        for item, submit in zip(actual, expected):
            draft = drafts.get(key(submit), {})
            cap = captures.get((submit['episode_id'], submit['frame_index']))
            if (item.get('proposal') != submit['proposal'] or item.get('frame_index') != submit['frame_index'] or
                    item.get('text') != draft.get('text') or (cap and item.get('path') != cap['path'])):
                issues.append('native_recent_not_latest_completed_history' if completed else
                    'native_recent_not_latest_submitted_history')

    for c in checks:
        trace = c.get('history', {})
        check_history(trace, prior(c['episode_id'], c['start']))
        cap = captures.get((c['episode_id'], c['frame_index']))
        paths = [r['path'] for r in trace.get('rounds', [])]
        if len(c['image_paths']) != len(paths)+1 or c['image_paths'][:-1] != paths or (
                cap and c['image_paths'][-1] != cap['path']):
            issues.append('native_recent_input_images_mismatch')
        if completed and c.get('history_context', {}).get('messages', [])[1:] != native_history_messages(trace.get('rounds', []), layout):
            issues.append('native_completed_not_native_prompt')
    for event in read('ours_history.jsonl'):
        check_history(event, prior(event['episode_id'], event['time']))
    event_name = 'decision_completed' if completed else 'commit'
    commits = {key(r) for r in read('ours_history.jsonl') if r['event'] == event_name}
    if commits != {key(r) for r in accepted}:
        issues.append('native_recent_missing_history_commit')
    if completed and any(r['event'] not in {'decision_completed', 'silent'} for r in read('ours_history.jsonl')):
        issues.append('native_completed_unexpected_history_event')
    for sc in read('ours_self_checks.jsonl'):
        source, draft = admitted.get(key(sc)), drafts.get(key(sc))
        if not source or not draft:
            issues.append('native_recent_self_check_without_candidate')
            continue
        history = (source.get('history', {}).get('rounds', []) + [dict(
            path=source['image_paths'][-1], text=draft['text'])])[-2:]
        messages = sc['context']['messages']
        expected_paths = [r['path'] for r in history] + [source['image_paths'][-1]]
        if completed:
            if sc['image_paths'] != expected_paths or messages[1:] != native_history_messages(history, layout):
                issues.append('native_recent_self_check_history_mismatch')
            continue
        roles = ['system'] + ['user', 'assistant']*len(history) + ['user']
        if sc['image_paths'] != expected_paths or [m['role'] for m in messages] != roles:
            issues.append('native_recent_self_check_history_mismatch')
            continue
        for i, item in enumerate(history):
            if assistant_text(messages[2+2*i]) != item['text']:
                issues.append('native_recent_self_check_history_mismatch')
        expected_user = [dict(type='text', text='Game screen:\n'),
            dict(type='image_url', image_url=dict(url='<image_placeholder>'))]
        if any(m['content'] != expected_user for m in messages if m['role'] == 'user'):
            issues.append('native_recent_not_native_user_format')
    return sorted(set(issues))
