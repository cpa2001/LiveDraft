"""Preserved Native outcome accounting; no model calls."""
import json
from datetime import datetime

def summarize(out, timing):
    path = out/'agent_0/interactions.jsonl'
    records = [json.loads(line) for line in path.read_text().splitlines()] if path.exists() else []
    budget = timing['wall_budget_sec']
    cutoff = timing['started_wall']+budget if budget else float('inf')
    accepted, late = [], []
    for row in records:
        evaluation = row.get('task_evaluation')
        if evaluation:
            timestamp = datetime.fromisoformat(evaluation['timestamp']).timestamp()
            (accepted if timestamp <= cutoff else late).append(row)
    last = accepted[-1]['task_evaluation'] if accepted else {}
    successes = [r['task_evaluation'] for r in accepted if r['task_evaluation'].get('task_status') == 'success']
    success = bool(successes)
    elapsed = (datetime.fromisoformat(successes[0]['timestamp']).timestamp()-timing['started_wall']
        if successes else budget)
    if not budget:
        elapsed = (datetime.fromisoformat((successes[0] if successes else last)['timestamp']).timestamp()
            - timing['started_wall']) if last else timing.get('cleanup_finished_seconds', 0)
    # Preserve native evaluation and parsing; never credit a post-deadline result.
    return dict(status='completed', success=success, progress=last.get('progress') or 0,
        decisions=len(accepted), invalid_actions=sum(not (r.get('output',{}).get('action_validity') or {}).get('is_valid',False) for r in accepted),
        executed_actions=sum(bool(r.get('output',{}).get('executed_action')) for r in accepted),
        late_evaluations_excluded=len(late), unfinished_interactions=sum(not r.get('task_evaluation') for r in records),
        elapsed_seconds=max(0,min(budget,elapsed) if budget else elapsed),
        stop_reason='deadline' if timing.get('deadline_reached') else last.get('stop_reason'),
        native_evaluation=last, timing=timing,
        note=('Scores use only timestamped upstream evaluations within the external wall budget; native synchronous logs and per-action evaluation are preserved.'
            if budget else 'No external wall deadline; original max_steps=400 and native task termination determine completion.'))
