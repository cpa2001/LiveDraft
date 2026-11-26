"""Recompute paired task scores, complete model cost and causal timing diagnostics."""
from __future__ import annotations

import argparse
import copy
import csv
import json
import math
from pathlib import Path
import statistics
import stat
import sys

ROOT=Path(__file__).resolve().parents[2]
sys.path.insert(0,str(ROOT))
from runtime.realtime_common import save_json


AUDIT_ARTIFACTS = (
    'summary.json', 'run_config.json', 'input_events.jsonl', 'action_submissions.jsonl',
    'calls.jsonl', 'decisions.jsonl', 'deliveries.jsonl', 'events.jsonl',
    'evaluations.jsonl', 'model_queue.jsonl', 'captures.jsonl', 'frame_trace.jsonl',
    'dropped_frames.jsonl', 'generated_actions.jsonl', 'draft_decisions.jsonl',
    'async_generations.jsonl', 'async_actions.jsonl', 'async_commits.jsonl',
    'action_gate_references.jsonl', 'action_gate_decisions.jsonl',
    'intent_gate_checks.jsonl', 'intent_gate_admissions.jsonl',
    'shared_context_continuations.jsonl', 'thinking_traces.jsonl', 'thinking_failures.jsonl',
    'ours_self_checks.jsonl', 'wait_initial_scores.jsonl', 'ours_stm.jsonl', 'ours_history.jsonl',
    'process.log',
)


def artifact_seal(root):
    """Detect ordinary completed-artifact replacement, edits, creation and deletion."""
    result = []
    for name in AUDIT_ARTIFACTS:
        try:
            info = (root / name).lstat()
        except FileNotFoundError:
            result.append((name, None))
            continue
        if not stat.S_ISREG(info.st_mode):
            raise ValueError(f'Non-regular audit artifact: {root / name}')
        result.append((name, info.st_dev, info.st_ino, info.st_size, info.st_mtime_ns, info.st_ctime_ns))
    return tuple(result)


class CompletedAnalysisCache:
    """Coordinator-local completed-record cache; final audits still reread raw files."""
    def __init__(self):
        self._identity = None
        self._entries = {}
        self.computed = 0
        self.completed_computed = 0
        self.hits = 0

    def begin(self, manifest):
        identifiers = [row['run_id'] for row in manifest['runs']]
        if len(set(identifiers)) != len(identifiers):
            raise ValueError('Duplicate run IDs')
        identity = json.dumps({key: manifest[key] for key in ('identity', 'fingerprint')}, sort_keys=True)
        if identity != self._identity:
            self._entries.clear()
            self._identity = identity
        self._entries = {key: self._entries[key] for key in identifiers if key in self._entries}

    def record(self, run, out):
        root = Path(run.get('output') or out / 'runs' / run['run_id']).resolve()
        key = (json.dumps(run, sort_keys=True), str(root))
        completed = run['status'] == 'completed'
        before = artifact_seal(root) if completed else None
        cached = self._entries.get(run['run_id'])
        if completed and cached is not None and cached[:2] == (key, before):
            self.hits += 1
            return copy.deepcopy(cached[2])
        row = analyze_record(run, out, settled_only=True)
        self.computed += 1
        if completed:
            after = artifact_seal(root)
            if before != after:
                raise ValueError('Completed artifact changed during analysis')
            self.completed_computed += 1
            self._entries[run['run_id']] = (key, after, copy.deepcopy(row))
        else:
            self._entries.pop(run['run_id'], None)
        return row


def read_rows(path):
    return [json.loads(line) for line in path.read_text().splitlines()] if path.exists() else []


def native_draft_reuse_violations(policy, drafts):
    """Enforce the new policy without reinterpreting historical reuse experiments."""
    if policy.get('full_response_reuse') is not False:
        return []
    violations = []
    if any(d.get('generated_tokens', 0) <= 0 or
           d.get('route') in ('top1_reuse', 'verified_reuse') for d in drafts):
        violations.append('native_response_reused_despite_disabled_policy')
    if any(d.get('retained_tokens', 0) > d.get('thought_prefix_tokens', 0) for d in drafts):
        violations.append('native_action_tokens_retained')
    return violations


def percentile(values,fraction):
    values=sorted(values)
    if not values:return None
    return values[min(len(values)-1,int((len(values)-1)*fraction))]


def intent_gate_violations(generations, checks, admissions, threshold):
    """Every post-bootstrap native generation must consume one positive binary check."""
    issues=[]
    check_map={(c['episode_id'],c['check_id']):c for c in checks}
    permits={(p['episode_id'],p['proposal']):p for p in admissions}
    if len({(p['episode_id'],p['check_id']) for p in admissions}) != len(admissions):
        issues.append('intent_gate_permission_reused')
    if len(permits)!=len(admissions):
        issues.append('duplicate_intent_gate_admission')
    for c in checks:
        if c['threshold']!=threshold:
            issues.append('intent_gate_threshold_changed')
        if 'label_logprobs' not in c:
            if c['allowed']:
                issues.append('intent_gate_without_scores')
            continue
        l0,l1=c['label_logprobs']
        top=max(l0,l1)
        expected=math.exp(l1-top)/(math.exp(l0-top)+math.exp(l1-top))
        if not math.isclose(expected,c['p_need_action'],rel_tol=1e-9,abs_tol=1e-9):
            issues.append('intent_gate_probability_mismatch')
        if c['reason'] in {'need_action','observe'} and c['allowed']!=(expected>threshold):
            issues.append('intent_gate_admission_mismatch')
    bootstraps={}
    for g in generations:
        if g['trigger']=='bootstrap':
            bootstraps[g['episode_id']]=bootstraps.get(g['episode_id'],0)+1
            continue
        if g['trigger']!='intent_gate':
            issues.append('generation_bypassed_intent_gate')
            continue
        permit=permits.get((g['episode_id'],g['proposal']))
        check=check_map.get((g['episode_id'],permit['check_id'])) if permit else None
        if (not check or not check['allowed'] or check['reason']!='need_action'
                or check['frame_index']!=g['frame_index']
                or not check['ready']<=permit['time']<=g['start']):
            issues.append('generation_without_positive_intent_gate')
    if any(n>1 for n in bootstraps.values()):
        issues.append('repeated_ungated_bootstrap')
    return issues


def shared_context_violations(continuations, checks, admissions, max_tokens):
    """The action suffix must continue the exact admitted no-thinking prompt."""
    issues=[]
    scored={(c['episode_id'],c['check_id']):c for c in checks}
    permits={(p['episode_id'],p['proposal']):p for p in admissions}
    for c in checks:
        if 'p_need_action' in c and c.get('thinking') is not False:
            issues.append('shared_gate_thinking_enabled')
    for c in continuations:
        if c.get('thinking') is not False:
            issues.append('shared_actor_thinking_enabled')
        if c['base_prompt_sha256']!=c['continuation_base_sha256']:
            issues.append('shared_continuation_prompt_changed')
        if c['prefix_token_ids']!=[c['label_token_id']]:
            issues.append('shared_continuation_prefix_mismatch')
        if c['action_token_budget']!=max_tokens-1 or c['total_token_budget']!=max_tokens:
            issues.append('shared_decision_token_outside_budget')
        if c['trigger']=='bootstrap':
            continue
        permit=permits.get((c['episode_id'],c['proposal']))
        check=scored.get((c['episode_id'],permit['check_id'])) if permit else None
        if (not check or not check['allowed'] or check['frame_index']!=c['frame_index']
                or check.get('context_sha256')!=c['context_sha256']
                or check.get('base_prompt_sha256')!=c['base_prompt_sha256']
                or check['label_token_ids'][1]!=c['label_token_id'] or check['ready']>c['time']):
            issues.append('shared_actor_context_differs_from_gate')
    return issues


def think_then_gate_violations(continuations, checks, admissions, traces, failures, decisions, max_tokens):
    """Prove thought -> label -> action prefix identity and the shared budget."""
    issues=[]
    thoughts={(t['episode_id'],t['frame_index']):t for t in traces}
    scored={(c['episode_id'],c['check_id']):c for c in checks}
    permits={(p['episode_id'],p['proposal']):p for p in admissions}
    for t in traces:
        if t['generated_tokens']!=len(t['token_ids']) or len(t['token_ids'])>max_tokens:
            issues.append('thinking_exceeds_output_budget')
    for c, is_continuation in [(c, False) for c in checks]+[(c, True) for c in continuations]:
        if c.get('thinking') is not True:
            # Cancelled checks may have no completed model result.
            if is_continuation or 'p_need_action' in c:
                issues.append('thinking_stage_disabled')
        if 'p_need_action' not in c and not is_continuation:
            continue
        t=thoughts.get((c['episode_id'],c['frame_index']))
        if (not t or not t['complete'] or t['failure'] or t['token_ids']!=c['thinking_token_ids']
                or t['context_sha256']!=c['context_sha256']
                or t['base_prompt_sha256']!=c['base_prompt_sha256']):
            issues.append('thinking_prefix_differs_from_generated_thought')
        if len(c['thinking_token_ids'])+len(c['separator_token_ids'])+1>max_tokens:
            issues.append('thinking_and_gate_exceed_output_budget')
    for c in continuations:
        expected=c['thinking_token_ids']+c['separator_token_ids']+[c['label_token_id']]
        if c['prefix_token_ids']!=expected:
            issues.append('thinking_action_prefix_mismatch')
        if c['base_prompt_sha256']!=c['continuation_base_sha256']:
            issues.append('shared_continuation_prompt_changed')
        if c['action_token_budget']!=max_tokens-len(expected) or c['total_token_budget']!=max_tokens:
            issues.append('thinking_action_budget_bypass')
        if c['trigger']=='bootstrap':
            continue
        permit=permits.get((c['episode_id'],c['proposal']))
        check=scored.get((c['episode_id'],permit['check_id'])) if permit else None
        if (not check or not check['allowed'] or check['frame_index']!=c['frame_index']
                or check.get('context_sha256')!=c['context_sha256']
                or check.get('decision_prompt_sha256')!=c['decision_prompt_sha256']
                or check.get('thinking_token_ids')!=c['thinking_token_ids'] or check['ready']>c['time']):
            issues.append('shared_actor_context_differs_from_thinking_gate')
    decided={(d['episode_id'],d['proposal']):d for d in decisions}
    failed_ids=[(f['episode_id'],f['proposal']) for f in failures]
    if len(set(failed_ids))!=len(failed_ids):
        issues.append('duplicate_failed_thinking_decision')
    for f in failures:
        d=decided.get((f['episode_id'],f['proposal']))
        if d and d['executed']:
            issues.append('incomplete_thinking_submitted_action')
        if not f['counted_in_generate'] and (not d or d['trigger']!='thinking_incomplete'):
            issues.append('incomplete_thinking_not_counted')
    return issues


def unreleased_by_episode(inputs):
    held=set()
    for event in inputs:
        if event['method'] not in ('down','up'):continue
        value=event['args'][0] if event['args'] else event['kwargs'].get('button','left')
        key=(event['episode_id'],event['device'],value)
        if event['method']=='down':held.add(key)
        else:held.discard(key)
    return sorted(held)


def transform_violations(captures, traces):
    captured = {str(row['frame_index']): row for row in captures}
    issues = []
    for trace in traces:
        transforms = trace.get('controller_image_transforms', [])
        if not transforms:
            continue
        ids = trace.get('context_frames', [])
        if len(ids) != len(transforms):
            issues.append('transformed_context_count_mismatch')
            continue
        boxes = {tuple(row['crop_box']) for row in transforms}
        if len(boxes) != 1:
            issues.append('unaligned_transformed_context')
        for frame_id, transform in zip(ids, transforms):
            source = captured.get(str(frame_id))
            if not source or source['path'] != transform['source_path'] or source['sha256'] != transform['source_sha256']:
                issues.append('transformed_source_mismatch')
                continue
            if source['capture_end_mono'] > trace['capture_end_mono']:
                issues.append('future_transformed_source')
            width, height = transform['original_size']
            left, top, right, bottom = transform['crop_box']
            if not (0 <= left < right <= width and top == 0 and bottom == height):
                issues.append('invalid_pillarbox_bounds')
    return issues


def analyze_record(run, out, *, settled_only=False):
    rows = []
    root=Path(run.get("output") or out / "runs" / run["run_id"])
    read_artifacts = not settled_only or run["status"] in ("completed", "error")
    def read(name):
        return read_rows(root / name) if read_artifacts else []
    summary=json.loads((root / "summary.json").read_text()) if read_artifacts and (root / "summary.json").exists() else {}
    inputs=read("input_events.jsonl")
    actions=read("action_submissions.jsonl")
    calls=read("calls.jsonl")
    decisions=read("decisions.jsonl")
    deliveries={d["id"]:d for d in read("deliveries.jsonl")}
    metadata=json.loads((root/"run_config.json").read_text()) if read_artifacts and (root/"run_config.json").exists() else {}
    ages=[r["evidence_age_seconds"] for r in inputs if r["method"]!="up"]
    if not ages: ages=[a["evidence_age_seconds"] for a in actions]
    violations=[]
    process_log = root/'process.log'
    if read_artifacts and process_log.exists() and '--- Logging error ---' in process_log.read_text(errors='replace'):
        violations.append('resident_logging_stream_failure')
    invalidations={e["episode_id"]:e["time"] for e in read("events.jsonl")
                   if e["event"]=="episode_invalidated"}
    held=set()
    for event in inputs:
        if event["method"] not in ("down","up"):
            continue
        value=event["args"][0] if event["args"] else event["kwargs"].get("button","left")
        key=(event["device"],value)
        if event["method"]=="down":
            held.add(key)
        else:
            held.discard(key)
    if held and run["status"] in ("completed","error"):
        violations.append("held_input_after_shutdown")
    if run['status'] in ('completed','error') and any(
            episode in invalidations for episode,_,_ in unreleased_by_episode(inputs)):
        violations.append('held_input_across_episode')
    deadline=metadata.get("args",{}).get("wall_budget_sec",float("inf")) or float("inf")
    age_limit=metadata.get("args",{}).get("max_evidence_age_sec",float("inf")) or float("inf")
    for event in inputs:
        if event["method"]=="up":continue
        if event["time"]>=deadline:violations.append("input_after_deadline")
        if event["evidence_age_seconds"]>age_limit:violations.append("stale_input")
        if event["time"]>=invalidations.get(event["episode_id"],float("inf")):
            violations.append("old_episode_input")
    for d in decisions:
        for identity in d["observation_ids"]:
            delivery=deliveries[identity]
            if delivery["delivery_time"]>d["start"]:violations.append("future_delivery")
            if delivery["episode_id"]!=d["episode_id"]:violations.append("old_episode_delivery")
    states=read("evaluations.jsonl")
    moving=[]
    playing_moving=[]
    browser_playing_moving=[]
    for a,b in zip(states,states[1:]):
        ta,tb=a["state"].get("gameTimeMs"),b["state"].get("gameTimeMs")
        if (a["episode_id"]==b["episode_id"] and isinstance(ta,(int,float)) and isinstance(tb,(int,float))
                and b["time"]>a["time"] and tb>=ta
                and not (a["state"].get("terminal") or {}).get("isTerminal")
                and not (b["state"].get("terminal") or {}).get("isTerminal")):
            # Include only intervals entirely inside a model call.
            if any(c["start"]<=a["time"] and c["ready"]>=b["time"] for c in calls):
                ratio=(tb-ta)/1000/(b["time"]-a["time"])
                moving.append(ratio)
                if a["state"].get("status")==b["state"].get("status")=="playing":
                    playing_moving.append(ratio)
                    ca=(a.get("speed_state") or {}).get("gameplayTimeMs")
                    cb=(b.get("speed_state") or {}).get("gameplayTimeMs")
                    if isinstance(ca,(int,float)) and isinstance(cb,(int,float)) and cb>=ca:
                        browser_playing_moving.append((cb-ca)/1000/(b["time"]-a["time"]))
    queue=read("model_queue.jsonl")
    ordered=sorted(queue,key=lambda q:q["start"])
    if any(a["ready"]>b["start"]+1e-6 for a,b in zip(ordered,ordered[1:])):
        violations.append("overlapping_service_transactions")
    captures=read("captures.jsonl")
    if metadata.get('capture_io_mode') and run['status'] in ('completed', 'error'):
        if summary.get('elapsed_seconds', float('inf')) > deadline + .1:
            violations.append('deadline_dispatch_late')
        if summary.get('capture_io_pending_after_flush') != 0:
            violations.append('capture_writes_not_flushed')
        if any(e['time'] >= deadline for e in states):
            violations.append('evaluation_after_deadline')
        captured = {c['frame_index']: c for c in captures}
        if any(not (c['evidence_source_time'] == c['capture_start_mono']
                <= c['capture_end_mono'] <= c['release_time']) for c in captures):
            violations.append('invalid_capture_provenance')
        for event in inputs + actions:
            source = captured.get(event['frame_index'])
            if not source or abs(event['evidence_age_seconds'] -
                    (event['time'] - source['evidence_source_time'])) > 1e-6:
                violations.append('input_evidence_age_mismatch')
    trace=read("frame_trace.jsonl")
    violations.extend(transform_violations(captures, trace))
    drops=read("dropped_frames.jsonl")
    generated=read("generated_actions.jsonl")
    draft_decisions=read('draft_decisions.jsonl')
    action_gate_decisions=read('action_gate_decisions.jsonl')
    intent_checks=read('intent_gate_checks.jsonl')
    action_gate_by_frame={(g['episode_id'],g['frame_index']):g for g in action_gate_decisions}
    from runtime.harnesses.livestar_native import HARNESS_MODES
    if run['harness'] in HARNESS_MODES:
        violations.extend(native_draft_reuse_violations(metadata.get('native_draft', {}), draft_decisions))
        stages = {'verify','verify_cache_fallback','generate','revise'}
        asynchronous_native = run['harness'] in {'livestar-thought-gated-async','livestar-intent-gated-async','livestar-intent-shared-async','livestar-think-then-gate-async','livestar-ours-game','livestar-wait-gate'}
        if run['harness'] in {'livestar-action-gated', 'livestar-thought-gated-async'}:
            stages |= {'action_gate','action_gate_cache_fallback'}
        if run['harness'] in {'livestar-intent-gated-async','livestar-intent-shared-async','livestar-think-then-gate-async'}:
            stages |= {'intent_gate','intent_gate_fallback','intent_gate_fallback_cache_fallback'}
        if run['harness']=='livestar-think-then-gate-async':
            stages.add('thinking')
        if run['harness'] in {'livestar-ours-game', 'livestar-wait-gate'}:
            stages |= {'top1_gated_generate', 'self_check', 'self_check_cache_fallback',
                'wait_initial_score', 'wait_initial_score_cache_fallback'}
        if any(c['role'] != 'actor' or c['stage'] not in stages for c in calls):
            violations.append('unexpected_livestar_native_model_path')
        if run['harness'] in {'livestar-ours-game', 'livestar-wait-gate'}:
            from runtime.livestar_game_audit import audit_ours_game
            gate_metadata = metadata.get('action_gate', {})
            if 'theta' in gate_metadata:
                violations.extend(audit_ours_game(read, gate_metadata['theta'],
                    wait_ids=gate_metadata.get('fixed_wait_token_ids'),
                    wait_output=gate_metadata.get('fixed_wait_output'),
                    reference_mode=gate_metadata.get('reference_mode', 'private_self_check'),
                    excluded_token_ids=gate_metadata.get('excluded_token_ids'),
                    memory_mode=gate_metadata.get('memory_mode', 'clip_stm'),
                    native_history_layout=gate_metadata.get('native_history_layout', 'chat'),
                    native_history_update=gate_metadata.get('native_history_update', 'submitted'),
                    history_update=gate_metadata.get('history_update', 'legacy'),
                    observation_mode=gate_metadata.get('observation_mode', 'async')))
            elif run['status'] in ('completed', 'error'):
                violations.append('missing_ours_game_gate_metadata')
        capture_roles = {'actor', 'observer'} if asynchronous_native else {'actor'}
        if any(c['role'] not in capture_roles for c in captures) or generated or deliveries:
            violations.append('non_native_sampling_or_context')
        drafted = {(d['episode_id'],d['frame_index']):d for d in draft_decisions}
        if len(drafted) != len(draft_decisions):
            violations.append('duplicate_native_draft_commit')
        for draft in draft_decisions:
            if draft['gate_fire'] is None:
                continue
            scored=draft['gate_scored_indices']
            rises=sorted((draft['current_nll'][i]-draft['reference_nll'][i] for i in scored), reverse=True)
            k=min(draft['gate_k'],len(rises))
            statistic=sum(rises[:k])/k if k else None
            actual=draft['gate']['statistic']
            if (statistic is None) != (actual is None) or (statistic is not None and
                    not math.isclose(statistic,actual,rel_tol=1e-9,abs_tol=1e-9)):
                violations.append('native_draft_gate_statistic_mismatch')
            if draft['gate_fire'] != (statistic is not None and statistic > draft['gate']['theta_eff']):
                violations.append('native_draft_gate_threshold_mismatch')
        for d in decisions:
            if not d['executed']:
                continue
            draft = drafted.get((d['episode_id'],d['frame_index']))
            if not draft or draft['time'] > d['action_submit']:
                violations.append('action_before_native_draft_ready')
            elif draft['retained_tokens']+draft['generated_tokens'] > metadata['args']['actor_max_tokens']:
                violations.append('native_draft_exceeds_output_budget')
        if not asynchronous_native and any(d['start'] <= c['capture_start_mono'] < d['ready']
                for d in decisions for c in captures if d['episode_id'] == c['episode_id']):
            violations.append('capture_overlaps_native_step')
    if run['harness'] in {'livestar-thought-gated-async','livestar-intent-gated-async','livestar-intent-shared-async','livestar-think-then-gate-async','livestar-ours-game','livestar-wait-gate'}:
        generations = read('async_generations.jsonl')
        lifecycles = read('async_actions.jsonl')
        commits = read('async_commits.jsonl')
        refs = {(r['episode_id'], r['proposal']):r for r in read('action_gate_references.jsonl')}
        if any(d['retained_tokens'] or d['route'] != 'fresh' for d in draft_decisions):
            violations.append('async_revise_enabled')
        if len({c['proposal'] for c in commits}) != len(commits):
            violations.append('duplicate_candidate_history_commit')
        if {(c['episode_id'],c['proposal']) for c in commits} != {(a['episode_id'],a['proposal']) for a in actions}:
            violations.append('candidate_history_without_submitted_action')
        for c in commits:
            if c['action_seq'] != c['base_action_seq']+1:
                violations.append('stale_candidate_action_version')
        for life in lifecycles:
            if life['executed'] and life['generation_ready'] > life['action_submit']:
                violations.append('partial_native_output_submitted')
            invalid_history = (metadata.get('action_gate', {}).get('native_history_update') == 'completed_decisions'
                and metadata.get('action_gate', {}).get('memory_mode') == 'native_recent'
                and life.get('error') == 'invalid_action')
            completed_history = metadata.get('action_gate', {}).get('history_update') == 'completed_decisions'
            expected_history = life.get('history_accepted_at') is not None if completed_history else (life['executed'] or invalid_history)
            if life['history_committed'] != expected_history:
                violations.append('unsubmitted_candidate_changed_memory')
        by_episode = {}
        for life in lifecycles:
            if life['executed']:
                by_episode.setdefault(life['episode_id'], []).append(life)
        for episode_actions in by_episode.values():
            episode_actions.sort(key=lambda r:r['action_submit'])
            if any(a['action_end'] > b['action_submit'] for a,b in zip(episode_actions,episode_actions[1:])):
                violations.append('overlapping_native_actions')
        for g in generations:
            if g['trigger'] == 'gate':
                checks = [c for c in action_gate_decisions if c['episode_id'] == g['episode_id']
                    and c['gate_fire'] and c['ready'] <= g['start']
                    and c['reference_proposal'] == g['proposal']-1]
                if not checks:
                    violations.append('early_generation_without_thought_gate')
                previous = next((a for a in lifecycles if a['episode_id']==g['episode_id']
                    and a['proposal']==g['proposal']-1), None)
                if not previous or not previous['executed'] or not previous['action_submit'] <= g['start'] <= previous['action_end']:
                    violations.append('gate_generation_outside_execution')
        for c in action_gate_decisions:
            if c['gate_fire'] is None:
                continue
            ref = refs.get((c['episode_id'], c['reference_proposal']))
            if not ref or c['scored_indices'] != ref['scored_indices'] or c['token_ids'] != ref['token_ids']:
                violations.append('thought_gate_reference_mismatch')
            if not c['scored_indices']:
                violations.append('empty_thinking_gate')
        if run['harness'] in {'livestar-intent-gated-async','livestar-intent-shared-async','livestar-think-then-gate-async'}:
            threshold=metadata.get('action_gate',{}).get('threshold')
            if threshold is not None:
                violations.extend(intent_gate_violations(generations,intent_checks,
                    read('intent_gate_admissions.jsonl'),threshold))
            elif run['status'] in ('completed','error'):
                violations.append('missing_intent_gate_metadata')
        if run['harness']=='livestar-intent-shared-async':
            continuations=read('shared_context_continuations.jsonl')
            max_tokens=metadata.get('args',{}).get('actor_max_tokens')
            if max_tokens is not None:
                violations.extend(shared_context_violations(continuations,intent_checks,
                    read('intent_gate_admissions.jsonl'),max_tokens))
            elif run['status'] in ('completed','error'):
                violations.append('missing_shared_context_budget_metadata')
            continued={(c['episode_id'],c['frame_index']) for c in continuations}
            if any((d['episode_id'],d['frame_index']) not in continued for d in draft_decisions):
                violations.append('shared_generation_without_continuation_record')
    if run['harness']=='livestar-think-then-gate-async':
        max_tokens=metadata.get('args',{}).get('actor_max_tokens')
        if max_tokens is not None:
            violations.extend(think_then_gate_violations(read('shared_context_continuations.jsonl'),
                intent_checks,read('intent_gate_admissions.jsonl'),read('thinking_traces.jsonl'),
                read('thinking_failures.jsonl'),decisions,max_tokens))
        elif run['status'] in ('completed','error'):
            violations.append('missing_think_then_gate_metadata')
    if run['harness'] in {'livestar-action-gated', 'livestar-thought-gated-async'}:
        checks = {(g['episode_id'], g['frame_index']):g for g in action_gate_decisions}
        for d in decisions if run['harness'] == 'livestar-action-gated' else []:
            check = checks.get((d['episode_id'], d['frame_index']))
            if not check or not check['allowed'] or check['ready'] > d['start']:
                violations.append('action_decision_without_gate_permission')
        for d in draft_decisions if run['harness'] == 'livestar-action-gated' else []:
            if not checks.get((d['episode_id'], d['frame_index']), {}).get('allowed'):
                violations.append('generation_during_silent_gate')
        for check in action_gate_decisions:
            if check['reason'] == 'max_idle' and check['idle_seconds'] < metadata['action_gate']['max_idle_sec']:
                violations.append('early_action_gate_idle_wakeup')
            if check['gate_fire'] is None:
                continue
            rises = sorted((check['current_nll'][i]-check['reference_nll'][i]
                for i in check['scored_indices']), reverse=True)
            k = min(check['gate_k'], len(rises))
            statistic = sum(rises[:k])/k if k else None
            if ((statistic is None) != (check['gate_statistic'] is None) or
                    (statistic is not None and not math.isclose(statistic, check['gate_statistic'],
                        rel_tol=1e-9, abs_tol=1e-9))):
                violations.append('action_gate_statistic_mismatch')
            if check['gate_fire'] != (statistic is not None and statistic > check['gate_theta']):
                violations.append('action_gate_threshold_mismatch')
    if run['harness'] == 'gameworld-gated':
        if any((c['role'], c['stage']) not in {('actor', 'actor'), ('native_gate', 'gate'),
                ('native_gate', 'rearm')} for c in calls):
            violations.append('unexpected_native_gate_model_path')
        if any(c['role'] != 'actor' for c in captures) or generated:
            violations.append('non_native_sampling_or_generation')
        checks = {t['frame_index']:t for t in trace}
        if any(not checks.get(d['frame_index'], {}).get('fire') for d in decisions):
            violations.append('native_decision_without_gate_permission')
        if any(d['start'] <= c['capture_start_mono'] < d['ready']
                for d in decisions for c in captures if d['episode_id'] == c['episode_id']):
            violations.append('capture_overlaps_native_step')
    if run["harness"] == "livestar-stream-action":
        if any(c["role"] != "controller" or c["stage"] != "action_generate" for c in calls):
            violations.append("unexpected_model_path")
        if any(c["role"] != "controller" for c in captures):
            violations.append("extra_actor_capture")
        for t in trace:
            if any(c > t["capture_end_mono"] for c in t.get("context_capture_times", [])):
                violations.append("future_frame_in_context")
        generated_by_id={p["id"]:p for p in generated}
        for d in decisions:
            packet=generated_by_id.get((d.get("interaction") or {}).get("generation_id"))
            if not packet or packet["frame"]["frame_index"] != d["frame_index"]:
                violations.append("action_evidence_mismatch")
            elif d["action_submit"] is not None and packet["ready"] > d["action_submit"]:
                violations.append("action_before_generation")
    rows.append(dict(game=run["game"],task=run["task"],seed=run["seed"],harness=run["harness"],
        profile=run.get('profile'),stage=run.get('stage'),
        engine_fingerprint=metadata.get("server_info",{}).get("engine_fingerprint"),
        status=run["status"],success=int(bool(summary.get("success"))),progress=summary.get("progress",0),
        elapsed=summary.get("elapsed_seconds"),stop_reason=summary.get("stop_reason"),
        actions=summary.get("executed_actions",0),decisions=summary.get("decisions",0),
        invalid=summary.get("invalid_actions",0),discarded=summary.get("discarded_returns",0),resets=summary.get("resets",0),
        calls=len(calls),actor_calls=sum(c["role"]=="actor" for c in calls),
        observer_calls=sum(c["role"]=="observer" for c in calls),
        controller_calls=sum(c["role"]=="controller" for c in calls),
        native_gate_calls=sum(c['role']=='native_gate' for c in calls),
        native_gate_checks=sum('natural_gate_fire' in t for t in trace) if run['harness']=='gameworld-gated' else 0,
        native_gate_fires=sum(bool(t.get('natural_gate_fire')) for t in trace) if run['harness']=='gameworld-gated' else 0,
        action_gate_observations=len(action_gate_decisions),
        action_gate_checks=sum(g['gate_fire'] is not None for g in action_gate_decisions),
        action_gate_fires=sum(bool(g['gate_fire']) for g in action_gate_decisions),
        action_gate_initial_floor_fires=sum(bool(g['gate_fire']) and
            g.get('reference_kind') == 'initial_floor' for g in action_gate_decisions),
        action_gate_silent=sum(g['reason']=='silent' for g in action_gate_decisions),
        action_gate_idle_wakeups=sum(g['reason']=='max_idle' for g in action_gate_decisions),
        action_gate_bootstrap_wakeups=sum(g['reason']=='bootstrap_or_invalid' for g in action_gate_decisions),
        action_gate_model_seconds=sum(c['seconds'] for c in calls if c['stage'].startswith('action_gate')) +
            sum(c.get('score_seconds', 0) for c in calls if c['stage']=='top1_gated_generate'),
        ours_game_generations_by_trigger={reason:sum(g['trigger']==reason for g in read('async_generations.jsonl'))
            for reason in ['bootstrap','nll_gate','action_completion','decision_retry']} if run['harness'] in {'livestar-ours-game', 'livestar-wait-gate'} else None,
        thinking_model_seconds=sum(c['seconds'] for c in calls if c['stage']=='thinking'),
        thinking_output_tokens=sum(t['generated_tokens'] for t in read('thinking_traces.jsonl')),
        incomplete_thinking_decisions=len(read('thinking_failures.jsonl')),
        intent_gate_attempts=len(intent_checks),
        intent_gate_scored=sum('p_need_action' in c for c in intent_checks),
        intent_gate_positive=sum(c['allowed'] for c in intent_checks),
        intent_gate_silent=sum(c['reason']=='observe' for c in intent_checks),
        intent_gate_model_seconds=sum(c['seconds'] for c in calls if c['stage'].startswith('intent_gate')),
        intent_gate_fallbacks=sum(bool(c.get('fallback_token_ids')) for c in intent_checks),
        actions_by_gate_reason={reason:sum(d['executed'] and
            action_gate_by_frame.get((d['episode_id'],d['frame_index']),{}).get('reason')==reason
            for d in decisions) for reason in ['gate','max_idle','bootstrap_or_invalid']},
        draft_checks=sum(d['gate_fire'] is not None for d in draft_decisions),
        draft_fires=sum(bool(d['gate_fire']) for d in draft_decisions),
        draft_reuses=sum(d['route'] in ('top1_reuse','verified_reuse') for d in draft_decisions),
        draft_revisions=sum(d['route']=='revise' for d in draft_decisions),
        draft_retained_tokens=sum(d['retained_tokens'] for d in draft_decisions),
        draft_generated_tokens=sum(d['generated_tokens'] for d in draft_decisions),
        generated_actions=len(generated),
        dropped_actions=summary.get("dropped_actions",0),
        executed_actions_per_second=summary.get("executed_actions",0)/summary["elapsed_seconds"] if summary.get("elapsed_seconds") else None,
        generated_actions_per_second=len(generated)/summary["elapsed_seconds"] if summary.get("elapsed_seconds") else None,
        captured_frames_per_second=len(captures)/summary["elapsed_seconds"] if summary.get("elapsed_seconds") else None,
        processed_controller_frames=sum(t.get("completed",False) and t["foreground_end"]<=deadline for t in trace) if run["harness"]=="livestar-stream-action" else 0,
        request_seconds=sum(c.get("seconds",0) for c in calls),
        capture_seconds=sum(c["capture_end_mono"]-c["capture_start_mono"] for c in captures),
        model_transaction_seconds=sum(q["ready"]-q["start"] for q in queue),
        prompt_tokens=sum(c.get("prompt_tokens") or 0 for c in calls),
        output_tokens=sum(c.get("output_tokens") or 0 for c in calls),
        unknown_token_calls=sum(c.get("prompt_tokens") is None for c in calls),
        age_p50=percentile(ages,.5),age_p95=percentile(ages,.95),
        age_max=max(ages) if ages else None,
        actor_queue_p95=percentile([q["queue_seconds"] for q in queue if q["role"]=="actor"],.95),
        clock_ratio_during_requests=statistics.median(moving) if moving else None,
        frozen_clock_intervals=sum(ratio==0 for ratio in moving),
        clock_intervals=len(moving),dropped_frames=summary.get("dropped_frames",0),
        clock_ratio_while_playing=statistics.median(playing_moving) if playing_moving else None,
        playing_clock_intervals=len(playing_moving),
        frozen_playing_clock_intervals=sum(ratio==0 for ratio in playing_moving),
        browser_clock_ratio_while_playing=statistics.median(browser_playing_moving) if browser_playing_moving else None,
        browser_playing_clock_intervals=len(browser_playing_moving),
        playing_samples=sum(e["state"].get("status")=="playing" for e in states),
        ready_samples=sum(e["state"].get("status")=="ready" for e in states),
        processed_observer_frames=len(trace) if run['harness'] in {'livestar-gated', 'livestar-periodic'} else 0,
        periodic_unscheduled_frames=sum(d["reason"]=="periodic_not_due" for d in drops),
        queue_overflow_frames=sum(d["reason"]=="queue_overflow" for d in drops),
        stale_frames=sum("expired" in d["reason"] for d in drops),
        paused_samples=sum(bool((e.get("speed_state") or {}).get("isPaused")) for e in states),
        missed_capture_slots=summary.get("missed_capture_slots",0),
        observer_fires=summary.get("observer_fires",0),continuations=summary.get("actor_continuations",0),
        held_inputs_after_run=sorted(held),violations=violations))
    return rows[0]


def analyze(out, *, settled_only=False, quiet=False, cache=None):
    manifest=json.loads((out / "manifest.json").read_text())
    if cache is not None:
        if not settled_only:
            raise ValueError("Incremental analysis requires settled-only records")
        cache.begin(manifest)
    rows = [cache.record(run, out) if cache is not None else
        analyze_record(run, out, settled_only=settled_only) for run in manifest["runs"]]
    aggregate=[]
    for task,harness in sorted({(r["task"],r["harness"]) for r in rows}):
        group=[r for r in rows if r["task"]==task and r["harness"]==harness]
        aggregate.append(dict(task=task,harness=harness,n=len(group),completed=sum(r["status"]=="completed" for r in group),
            successes=sum(r["success"] for r in group),SR=statistics.mean(r["success"] for r in group),
            PG=statistics.mean(r["progress"] for r in group),
            calls=statistics.mean(r["calls"] for r in group),
            request_seconds=statistics.mean(r["request_seconds"] for r in group)))
    paired=[]
    for row in rows:
        if row["harness"]=="gameworld":continue
        baseline=next((r for r in rows if r["task"]==row["task"] and r["seed"]==row["seed"] and r["harness"]=="gameworld"),None)
        if baseline:
            paired.append(dict(task=row["task"],seed=row["seed"],harness=row["harness"],
                both_completed=row["status"]==baseline["status"]=="completed",
                same_engine=bool(row["engine_fingerprint"]) and row["engine_fingerprint"]==baseline["engine_fingerprint"],
                delta_success=row["success"]-baseline["success"],delta_progress=row["progress"]-baseline["progress"],
                delta_calls=row["calls"]-baseline["calls"]))
    report=dict(protocol=manifest["identity"]["protocol"],fingerprint=manifest["fingerprint"],
        specified_runs=len(rows),completed=sum(r["status"]=="completed" for r in rows),
        errors=sum(r["status"]=="error" for r in rows),runs=rows,aggregate=aggregate,paired=paired,
        timing_note="Evidence age and game clock only; no labelled event-to-correct-action latency. "
            "Nonterminal clock intervals may include ready screens; use playing-only fields to audit active gameplay.")
    save_json(out/"analysis.json",report)
    if rows:
        with (out/"runs.csv").open("w") as stream:
            writer=csv.DictWriter(stream,fieldnames=list(rows[0]));writer.writeheader();writer.writerows(rows)
    if not quiet:
        print(json.dumps(dict(completed=report["completed"],specified=report["specified_runs"],aggregate=aggregate),indent=2))
    return report


if __name__=="__main__":
    p=argparse.ArgumentParser(description=__doc__);p.add_argument("out",type=Path)
    analyze(p.parse_args().out.resolve())
