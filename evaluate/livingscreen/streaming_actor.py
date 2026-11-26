"""Concurrent page-frame actor with one-shot, validated early action delivery.

The official prompt, history filter, tool schema and dispatch remain external.
Only PNGs already published by the recorder enter the consumer's frame prefix.
No producer thread calls the model; no consumer thread touches the browser.
"""
import base64
import copy
import hashlib
import json
from pathlib import Path
from queue import Queue
import threading
import time

from streaming_config import GateConfig
from streaming_gate import StreamingGate

from .action_model import candidate_message
from .native_model import archive_media, write_json
from .sampling import greedy_sampling, nonthinking_messages
from .state_policy import StateGate, state_fields, observation_metadata


def validate_candidate(response, validator):
    choice = response['choices'][0]
    if choice.get('finish_reason') not in ('stop', 'tool_calls'):
        return False, 'incomplete_generation'
    calls = candidate_message(response)['tool_calls']
    ids = [c.get('id') for c in calls]
    if len(ids) != len(set(ids)) or any(not x for x in ids):
        return False, 'missing_or_duplicate_tool_call_id'
    for call in calls:
        try:
            args = json.loads(call['function']['arguments'])
            if not isinstance(args, dict):
                return False, 'nonobject_arguments'
            valid, error = validator(call['function']['name'], args)
            if not valid:
                return False, error
        except (ValueError, KeyError, TypeError) as exc:
            return False, str(exc)
    return True, ''


def is_action(response):
    """Pure watch batches mean keep observing, and are delivered only at cap.

    Other valid batches (including mixed watch/action batches) are preserved
    verbatim and may end the current watch. A gate trigger alone never acts.
    """
    return any(c['function']['name'] != 'watch'
               for c in candidate_message(response)['tool_calls'])


def tool_signature(response):
    return [(c['function']['name'], json.loads(c['function']['arguments']))
            for c in candidate_message(response)['tool_calls']]


def observation_snapshot(agent, calls, previous_results, frames, observation_type='frames'):
    shadow = copy.copy(agent)
    shadow.history = copy.deepcopy(agent.history)
    shadow.add_tool_responses(calls, [*previous_results, (frames, observation_type)])
    return shadow._filter_messages()


class WatchSession:
    """One recorder/consumer lifetime, drained before any subsequent task."""
    def __init__(self, backend, messages_for_frames, tools, validator, directory,
                 method, alpha=1.03, theta=4., early=True, expected_frames=None,
                 gate_kind=None, state_theta=.1, native_harness=False, early_action_policy='all',
                 min_watch_frames=1, initial_watch_call=None, initial_watch_messages=None,
                 initial_watch_input=None):
        self.backend, self.messages_for_frames = backend, messages_for_frames
        self.tools, self.validator, self.directory = tools, validator, Path(directory)
        self.early, self.expected_frames = early, expected_frames
        self.queue = Queue()
        self.stop_capture = threading.Event()
        self.cancelled = threading.Event()
        self.capture_done = threading.Event()
        self.capture_lock = threading.Lock()
        self.capture_ended_unix = None
        self.frames, self.encoded, self.traces = [], [], []
        self.final, self.error, self.ready_unix = None, None, None
        self.max_backlog = 0
        self.state_policy = getattr(backend, 'state_policy', False)
        self.native_decisions = getattr(backend, 'native_decisions', False)
        self.native_harness = native_harness
        if type(min_watch_frames) is not int or min_watch_frames < 1:
            raise ValueError('minimum watch frames must be a positive integer')
        if min_watch_frames != 1 and not native_harness:
            raise ValueError('minimum watch frames requires the native harness')
        self.min_watch_frames = min_watch_frames
        if early_action_policy not in ('all', 'defer_answers'):
            raise ValueError('unknown early action policy')
        self.early_action_policy = early_action_policy
        self.confirmation = None
        self.fallback_reason = self.observer_error = None
        self.gate_kind = gate_kind or 'action'
        self.watch_seed = None
        if initial_watch_call is not None:
            if not native_harness or self.gate_kind != 'action' or min_watch_frames != 1:
                raise ValueError('watch seed requires native action gate and first-frame scoring')
            if initial_watch_call['function']['name'] != 'watch':
                raise ValueError('only the current watch call can seed its gate')
            self.watch_seed = dict(choices=[dict(finish_reason='tool_calls', message=dict(
                role='assistant', content='', tool_calls=[copy.deepcopy(initial_watch_call)]))])
            valid, error = validate_candidate(self.watch_seed, validator)
            if not valid:
                raise ValueError('invalid watch seed: ' + error)
        if initial_watch_messages is not None and self.watch_seed is None:
            raise ValueError('watch decision reference requires a watch seed')
        self.initial_watch_messages = copy.deepcopy(initial_watch_messages)
        if initial_watch_input is not None and (initial_watch_messages is None
                or initial_watch_input['messages'] != initial_watch_messages):
            raise ValueError('watch birth input must match its actual generation context')
        self.initial_watch_input = copy.deepcopy(initial_watch_input)
        self.completion = None
        self.gate = StateGate(state_theta) if self.gate_kind == 'state' else StreamingGate(GateConfig(alpha=alpha, k=0 if method == 'actor_A' else 1,
                                 theta=theta, exclude_special=False, num_runs=1, recall_in_context=False))
        self.thread = threading.Thread(target=self.consume, name='livingscreen-watch-consumer')
        self.thread.start()

    def publish(self, encoded, captured_unix):
        raw = base64.b64decode(encoded, validate=True)
        index = len(self.frames)
        path = self.directory/'frames'/('%05d.png' % index)
        path.parent.mkdir(parents=True, exist_ok=True)
        path.write_bytes(raw)
        frame = dict(index=index, captured_unix=captured_unix, path=str(path),
                     sha256=hashlib.sha256(raw).hexdigest(), published_unix=time.time())
        self.frames.append(frame)
        self.encoded.append(encoded)
        self.queue.put((frame, encoded))
        self.max_backlog = max(self.max_backlog, self.queue.qsize())

    def finish_capture(self):
        with self.capture_lock:
            if self.capture_ended_unix is None:
                self.capture_ended_unix = time.time()
            self.capture_done.set()
        self.queue.put(None)
        return self.capture_ended_unix

    def cancel(self):
        self.cancelled.set()
        self.stop_capture.set()
        self.finish_capture()
        # In-flight HTTP calls have a finite backend timeout. Drain their cost
        # and discard the result before reusing this worker/backend.
        self.thread.join()

    def consume(self):
        prefix, reference_ids = [], None
        gate_candidate = self.watch_seed
        birth_pending = self.initial_watch_messages is not None
        def valid_candidate(response):
            if response is None:
                return False, 'missing_candidate'
            valid, error = validate_candidate(response, self.validator)
            if valid and self.state_policy:
                try:
                    state_fields(candidate_message(response)['content'])
                    if not candidate_message(response)['tool_calls']:
                        return False, 'state_without_tool_call'
                except ValueError as exc:
                    return False, str(exc)
            return valid, error

        def request(messages, kind, frame_index, candidate=None, phase='ongoing'):
            extra = {}
            if (self.state_policy or self.native_harness) and phase != 'birth':
                extra['observation'] = observation_metadata(self.frames[:len(prefix)], self.expected_frames, phase)
            if phase == 'birth' and self.initial_watch_input is not None:
                extra['model_input_override'] = self.initial_watch_input
            if (kind == 'generate' and getattr(self.backend, 'temporal', False)
                    and getattr(self.backend, 'draft_scope', 'watch') != 'task'
                    and valid_candidate(self.final)[0]):
                extra['draft'] = self.final
            return self.backend.request(messages, self.tools, self.directory, kind, frame_index, candidate, **extra)
        try:
            while not self.cancelled.is_set():
                item = self.queue.get()
                if item is None or ((self.native_decisions or self.native_harness) and self.capture_done.is_set()):
                    break
                frame, encoded = item
                prefix.append(encoded)
                # Preserve every captured frame, but let the first candidate
                # see a short temporal sequence. The completion path still
                # handles short watches without extending their capture cap.
                if len(prefix) < self.min_watch_frames:
                    continue
                now = time.time()
                trace = dict(frame_index=frame['index'], observed_frames=len(prefix), started_unix=now,
                             age_at_start_seconds=now-frame['captured_unix'], backlog=max(0, self.queue.qsize()-int(self.capture_done.is_set())),
                             fired=self.final is None)
                self.max_backlog = max(self.max_backlog, trace['backlog'])
                self.traces.append(trace)
                messages = self.messages_for_frames(prefix)
                if self.watch_seed is not None and self.gate.reference is None:
                    # The already-issued watch is a scoring reference only. It
                    # must never become a pending response or execute again.
                    trace.update(fired=False, initial_watch_reference=True,
                                 source_tool_call_id=self.watch_seed['choices'][0]['message']['tool_calls'][0]['id'])
                    use_birth = birth_pending
                    birth_pending = False
                    if self.expected_frames is None or len(prefix) < self.expected_frames:
                        reference_index = -1 if use_birth else frame['index']
                        score = request(self.initial_watch_messages if use_birth else messages,
                                        'rearm', reference_index, gate_candidate,
                                        phase='birth' if use_birth else 'ongoing')
                        reference_ids = score.token_ids
                        self.gate.arm(reference_index, score)
                    trace['reference_context'] = 'watch_decision' if use_birth else 'first_frame'
                    if not use_birth or self.gate.reference is None:
                        trace['ended_unix'] = time.time()
                        continue
                    if self.cancelled.is_set() or self.capture_done.is_set():
                        trace['ended_unix'] = time.time()
                        break
                valid = valid_candidate(self.final)[0]
                scoring_candidate = gate_candidate if self.watch_seed is not None else self.final
                if self.gate_kind != 'every_frame' and scoring_candidate is not None and valid_candidate(scoring_candidate)[0] and self.gate.reference is not None:
                    score = request(messages, 'gate', frame['index'], scoring_candidate)
                    if score.token_ids != reference_ids:
                        raise ValueError('action token identity changed across streaming frames')
                    decision = self.gate.decide(score)
                    trace.update(fired=decision.fired, ppl=score.ppl, statistic=decision.statistic,
                                 reference_ppl=self.gate.reference.reference_ppl)
                else:
                    trace['fired'] = True
                if self.cancelled.is_set():
                    break
                if (self.native_decisions or self.native_harness) and self.capture_done.is_set():
                    trace['ended_unix'] = time.time()
                    break
                if trace['fired']:
                    self.final = request(messages, 'generate', frame['index'])
                    self.gate.reference = None
                    trace['candidate_request_index'] = len(self.backend.records)-1
                if self.cancelled.is_set():
                    break
                if (self.native_decisions or self.native_harness) and self.capture_done.is_set():
                    trace['ended_unix'] = time.time()
                    break
                valid, error = valid_candidate(self.final)
                trace.update(valid=valid, validation_error=error)
                # A candidate produced from an older prefix after capture has
                # already ended must not bypass the completion decision.
                current_enough = (not self.state_policy or not self.capture_done.is_set()
                                  or (trace['fired'] and len(prefix) == len(self.frames)))
                defer_answer = (valid and self.early_action_policy == 'defer_answers'
                    and any(c['function']['name'] in ('answer', 'finish')
                            for c in candidate_message(self.final)['tool_calls']))
                if valid and self.early and is_action(self.final) and current_enough and not defer_answer \
                        and (self.watch_seed is None or trace['fired']):
                    if self.native_harness:
                        with self.capture_lock:
                            if self.capture_done.is_set():
                                trace['ended_unix'] = time.time()
                                break
                            self.ready_unix = time.time()
                            trace['ended_unix'] = self.ready_unix
                            self.stop_capture.set()
                        break
                    if self.native_decisions:
                        # Native gets the same causal prefix without the state
                        # prompt or proposal. One confirmation attempt bounds
                        # extra work; rejection resumes the original full watch.
                        if self.capture_done.is_set():
                            continue
                        confirmed = self.backend.request(messages, self.tools, self.directory,
                            'generate', frame['index'], native_confirmation=True,
                            observation=observation_metadata(self.frames[:len(prefix)],
                                                             self.expected_frames, 'ongoing'))
                        accepted = (validate_candidate(confirmed, self.validator)[0]
                                    and is_action(confirmed)
                                    and tool_signature(confirmed) == tool_signature(self.final)
                                    and not self.capture_done.is_set())
                        self.confirmation = dict(frame_index=frame['index'],
                            request_index=len(self.backend.records)-1, accepted=accepted)
                        if not accepted:
                            self.final = None
                            self.fallback_reason = 'native_confirmation_not_accepted'
                            trace['ended_unix'] = time.time()
                            return
                        self.final = confirmed
                    self.ready_unix = time.time()
                    trace['ended_unix'] = self.ready_unix
                    self.stop_capture.set()
                    break
                # Rearm a new candidate only if there can be another frame.
                if self.watch_seed is not None:
                    # Invalid/tool-less replies cannot open an ungated retry.
                    # Keep waiting under the original watch if no scored tools
                    # were produced. Scoring never changes task-wide drafts.
                    gate_candidate = (self.final if valid and candidate_message(self.final)['tool_calls']
                                      else self.watch_seed)
                else:
                    gate_candidate = self.final
                if self.gate_kind != 'every_frame' and valid_candidate(gate_candidate)[0] and candidate_message(gate_candidate)['tool_calls'] and self.gate.reference is None \
                        and (frame['index']+1 < self.expected_frames if self.expected_frames is not None
                             else not self.capture_done.is_set() or self.queue.qsize() > 1):
                    score = request(messages, 'rearm', frame['index'], gate_candidate)
                    reference_ids = score.token_ids
                    self.gate.arm(frame['index'], score)
                trace['ended_unix'] = time.time()
            if self.native_decisions:
                if self.ready_unix is None or self.cancelled.is_set():
                    self.final = None
                    self.fallback_reason = 'cancelled' if self.cancelled.is_set() else 'native_at_observation_cap'
                return
            if self.native_harness and self.ready_unix is None:
                # One fresh decision sees the completed prefix. Do not spend
                # requests draining obsolete intermediate prefixes after cap.
                prefix = list(self.encoded)
            if (self.state_policy or self.native_harness) and prefix and not self.cancelled.is_set() and self.ready_unix is None:
                self.completion = dict(started_unix=time.time(), observed_frames=len(prefix),
                                       reason='observation_complete')
                self.final = request(self.messages_for_frames(prefix), 'generate', len(prefix)-1, phase='complete')
                valid, error = valid_candidate(self.final)
                self.completion.update(candidate_request_index=len(self.backend.records)-1,
                                       valid=valid, validation_error=error, ended_unix=time.time())
            if self.cancelled.is_set():
                self.final = None
            elif self.final is None:
                raise RuntimeError('watch produced no candidate')
            else:
                if not valid_candidate(self.final)[0]:
                    # At the completed observation, a truncated text-only reply
                    # is an ordinary native decision: preserve it and let the
                    # task loop append missing-tool feedback. It cannot act or
                    # end capture early, and still consumes one decision. Never
                    # deliver a truncated tool call through this path.
                    text_only_length = (self.native_harness and self.completion is not None
                        and self.final['choices'][0].get('finish_reason') == 'length'
                        and not candidate_message(self.final)['tool_calls'])
                    if not text_only_length:
                        raise ValueError('watch ended without a complete valid candidate')
                    self.completion['returned_to_native_history'] = 'tool_less_length'
                if self.ready_unix is None:
                    self.ready_unix = time.time()
        except BaseException as exc:
            if self.native_decisions and isinstance(exc, Exception):
                self.observer_error = '%s: %s' % (type(exc).__name__, exc)
                self.fallback_reason = 'observer_failed_native_fallback'
                self.final = None
                # Recording continues independently; native still receives
                # the original completed recording. Failed work is retained.
                return
            self.error = exc
            self.final = None
            self.stop_capture.set()

    def save(self):
        # Called after joining: a screenshot already in flight when the action
        # became ready may have published one final, unconsumed frame.
        write_json(self.directory/'consumer.json', dict(frames=self.frames, traces=self.traces,
                   ready_unix=self.ready_unix, max_backlog=self.max_backlog,
                   completion=self.completion,
                   native_confirmation=self.confirmation, fallback_reason=self.fallback_reason,
                   observer_error=self.observer_error,
                   cancelled=self.cancelled.is_set(), error=str(self.error) if self.error else None))


def record_watch(env, seconds, fps, session=None):
    """Keep the release's max(1,int(seconds*fps)) count and interval sleeps."""
    count = max(1, int(seconds*fps))
    interval = seconds/count
    frames, captures = [], []
    started = time.time()
    capture_error = None
    try:
        for i in range(count):
            if session and session.stop_capture.is_set():
                break
            if i:
                if session:
                    if session.stop_capture.wait(interval):
                        break
                else:
                    time.sleep(interval)
            encoded = env.get_screenshot()
            captured = time.time()
            frames.append(encoded)
            captures.append(captured)
            if session:
                session.publish(encoded, captured)
    except BaseException as exc:
        capture_error = exc
    finally:
        capture_ended = time.time()
        if session:
            if capture_error:
                session.cancel()
            else:
                capture_ended = session.finish_capture()
                session.thread.join()
            if (session.native_decisions and session.ready_unix is not None
                    and session.ready_unix > capture_ended):
                # Capture can finish between the consumer's final timing check
                # and its stop signal. The completed video must win that race.
                session.final = session.ready_unix = None
                session.fallback_reason = 'native_confirmation_after_capture'
                if session.confirmation:
                    session.confirmation['accepted'] = False
            session.save()
    row = dict(seconds=seconds, fps=fps, started_unix=started, capture_ended_unix=capture_ended,
               ended_unix=time.time(), requested_frame_count=count, frame_count=len(frames),
               encoded_seconds=len(frames)/fps, actual_sampling_seconds=capture_ended-started,
               capture_times_unix=captures, png_sha256=[hashlib.sha256(base64.b64decode(f)).hexdigest() for f in frames],
               uncollected_frames=count-len(frames), completed=capture_error is None,
               end_reason='candidate_ready' if session and session.ready_unix and
                   (len(frames)<count or ((session.state_policy or session.native_harness) and session.stop_capture.is_set()
                                         and session.completion is None)) else 'observation_cap')
    if session:
        consumed = len(frames) if session.native_harness and session.completion else len(session.traces)
        row.update(ready_unix=session.ready_unix, consumed_frames=consumed,
                   unconsumed_frames=list(range(consumed, len(frames))),
                   max_backlog=session.max_backlog,
                   decision_frame_index=(len(frames)-1 if session.native_harness and session.completion else
                                         session.traces[-1]['frame_index'] if session.traces else None))
        row['inference_overlap_seconds'] = sum(max(0., min(r['ended_unix'], capture_ended)-
            max(r['request_started_unix'], started)) for r in session.backend.records)
    if capture_error or (session and session.error):
        row.update(completed=False, end_reason='error', error=str(capture_error or session.error))
    return frames, row, capture_error or (session.error if session else None)


class StreamingActionChat:
    def __init__(self, backend, context, response_types, method, validator, alpha=1.03, theta=4.,
                 gate_kind=None, state_theta=.1):
        self.backend, self.context, self.types = backend, context, response_types
        self.method, self.validator, self.alpha, self.theta = method, validator, alpha, theta
        self.gate_kind, self.state_theta = gate_kind, state_theta
        self.native_decisions = getattr(backend, 'native_decisions', False)
        self.watch_observation_type = 'video' if self.native_decisions else 'frames'
        self.pending = None
        self.task = None
        self.job_index = self.chat_index = 0

    def new_job(self, kind):
        task = Path(self.context.task_dir)
        if self.task != task:
            if self.pending is not None:
                raise RuntimeError('unconsumed candidate crossed task boundary')
            self.task, self.job_index, self.chat_index = task, 0, 0
        directory = task/'actor_steps'/('%03d' % self.job_index)
        self.job_index += 1
        directory.mkdir(parents=True)
        self.backend.records = []
        record = dict(kind=kind, directory=str(directory), started_unix=time.time(), committed=False)
        return directory, record

    def finish_job(self, directory, record, response=None):
        records = self.backend.records
        usage = {}
        for r in records:
            for key, value in (r.get('response', {}).get('usage') or {}).items():
                if isinstance(value, (int, float)):
                    usage[key] = usage.get(key, 0)+value
        record.update(ended_unix=time.time(), internal_requests=len(records),
                      internal_request_seconds=sum(r['request_seconds'] for r in records),
                      candidate_generations=sum(r['kind']=='generate' for r in records),
                      gate_scores=sum(r['kind']=='gate' for r in records),
                      rearm_scores=sum(r['kind']=='rearm' for r in records), usage=usage)
        if response is not None:
            record['response'] = copy.deepcopy(response)
            record['response']['usage'] = usage
        write_json(directory/'job.json', record)

    def watch(self, env, agent, calls, previous_results, seconds, fps, eligible, reason):
        directory, job = self.new_job('watch')
        # The original batch is untouched, including earlier tool IDs/results.
        saved = copy.copy(agent)
        saved.history = copy.deepcopy(agent.history)
        prefix = lambda frames: observation_snapshot(saved, calls, previous_results, frames)
        write_json(directory/'snapshot.json', archive_media(dict(history=saved.history,
                   previous_results=previous_results, tool_calls=[c.model_dump() for c in calls]), self.task))
        session = WatchSession(self.backend, prefix, __import__('agent').TOOLS, self.validator,
                               directory, self.method, self.alpha, self.theta,
                               expected_frames=max(1, int(seconds*fps)), gate_kind=self.gate_kind,
                               state_theta=self.state_theta) if eligible else None
        frames, row, error = record_watch(env, seconds, fps, session)
        feedback = frames
        if self.native_decisions and not error:
            try:
                feedback = env._frames_to_video(frames, fps=fps)
                raw = base64.b64decode(feedback, validate=True)
                path = directory/'watch.mp4'
                path.write_bytes(raw)
                row.update(mp4_path=str(path), mp4_sha256=hashlib.sha256(raw).hexdigest(),
                           feedback_type='video', ended_unix=time.time(),
                           native_fallback=not (session and session.final is not None))
            except Exception as exc:
                error = exc
                row.update(completed=False, end_reason='error', error=str(exc), ended_unix=time.time())
        row.update(tool_call_id=calls[len(previous_results)].id, job_directory=str(directory),
                   early_eligible=eligible, restriction=reason, history_before_length=len(agent.history))
        job.update(watch=row, frame_count=len(frames), error=str(error) if error else None)
        self.finish_job(directory, job, session.final if session and not error else None)
        self.context.watches.append(row)
        write_json(self.task/'watches.json', self.context.watches)
        if error:
            raise error
        if session and session.final is not None:
            if self.pending:
                raise RuntimeError('pending streaming candidate overwritten')
            expected = (observation_snapshot(saved, calls, previous_results, feedback, 'video')
                        if self.native_decisions else prefix(frames))
            self.pending = dict(response=session.final, expected=expected, directory=directory,
                                job=job, watch=row, frames=session.frames)
        return feedback

    def discard_pending(self, reason):
        if self.pending:
            p, self.pending = self.pending, None
            p['job'].update(invalidated=reason, invalidated_unix=time.time())
            write_json(p['directory']/'job.json', p['job'])

    def chat(self, messages, tools=None, **kwargs):
        messages = nonthinking_messages(messages)
        if self.pending:
            p, self.pending = self.pending, None  # one shot even on failure
            directory, job, response = p['directory'], p['job'], p['response']
            if p['expected'] != messages:
                job.update(invalidated='history_changed', invalidated_unix=time.time())
                write_json(directory/'job.json', job)
                raise RuntimeError('precomputed candidate no longer matches official history')
            row = p['watch']
            row['committed_unix'] = time.time()
            row['watch_return_to_commit_seconds'] = row['committed_unix']-row['ended_unix']
            row['ready_to_commit_seconds'] = row['committed_unix']-row['ready_unix']
            row['commit_frame_age_seconds'] = row['committed_unix']-p['frames'][row['decision_frame_index']]['captured_unix']
            write_json(self.task/'watches.json', self.context.watches)
        else:
            directory, job = self.new_job('ordinary')
            response = None
            try:
                response = self.backend.request(messages, tools, directory, 'generate')
            except BaseException as exc:
                job['error'] = str(exc)
                raise
            finally:
                self.finish_job(directory, job, response)
        message = candidate_message(response)
        if getattr(self.backend, 'state_policy', False) and not self.native_decisions:
            try:
                state_fields(message['content'])
                if not message['tool_calls']:
                    raise ValueError('state_without_tool_call')
                # Ordinary tool errors must reach the official validator and
                # its text feedback, so the next decision can repair them.
                # Async candidates are validated before early delivery above.
            except ValueError as exc:
                job['error'] = str(exc)
                write_json(directory/'job.json', job)
                raise
        # Truncated generations never enter the action executor.
        if (response['choices'][0].get('finish_reason') not in ('stop', 'tool_calls')
                and not (self.native_decisions and job['kind']=='ordinary' and not message['tool_calls'])):
            job['error'] = 'incomplete generation cannot be committed'
            write_json(directory/'job.json', job)
            raise ValueError(job['error'])
        calls = [self.types.ToolCall(id=c['id'], type=c.get('type', 'function'),
                 function=self.types.FunctionCall(**c['function'])) for c in message['tool_calls']]
        job.update(committed=True, committed_unix=time.time(), chat_index=self.chat_index,
                   committed_tool_calls=message['tool_calls'])
        write_json(directory/'job.json', job)
        outer = dict(job, index=self.chat_index, request_started_unix=job['started_unix'],
                     request_seconds=job['internal_request_seconds'],
                     request=dict(messages=archive_media(messages, self.task), tools=tools,
                                  **greedy_sampling(), max_tokens=self.backend.max_tokens))
        write_json(self.task/'requests'/('%03d.json' % self.chat_index), outer)
        self.chat_index += 1
        return self.types.ChatResponse(role='assistant', content=message['content'], tool_calls=calls,
                   reasoning_content=message['reasoning_content'],
                   reasoning_details=response['choices'][0]['message'].get('reasoning_details'))
