"""LiveStar owns the task loop; native supplies instructions and tool semantics.

No GUIAgent.step, model.chat interception, state prompt, or second actor is used.
History is committed only at the task loop boundary. A watch has one growing
tool observation and a private LiveStar candidate/gate lifetime. Raw drafts
can persist across all generations within the same task.
"""
import copy
import json
from pathlib import Path
import re
import time

from .action_model import candidate_message
from .native_model import archive_media, write_json
from .sampling import greedy_sampling, nonthinking_messages
from .state_policy import prefix_draft
from .streaming_actor import WatchSession, record_watch
from .visual_memory import (DEFAULT_L_MAX, Qwen3ImageTokens, VisualMemoryPolicy,
                            project_images, watch_scores)
from .watch_media import render_watch_media
from .watch_memory import LatestWatchPolicy, WatchFrameMemory, project_watch_memory


# User-selected fixed operating point; not a calibrated GUI action threshold.
DEFAULT_ACTION_THETA = 2.0
DEFAULT_HISTORY_POLICY = 'latest_watch_stm'

TOOL_RECOVERY_FEEDBACK = (
    'The previous reply contained no tool call, so no action or answer was '
    'submitted. If ready to answer, call answer with your answer in the text '
    'argument; if the requested task is complete, call finish; otherwise call '
    'the needed tool to continue. Use the provided tool format rather than '
    'outputting plain option text or tool names.')

TRUNCATION_FEEDBACK = (
    'The previous reply was truncated at the generation length limit before '
    'producing a tool call, so no action or answer was submitted. Omit long '
    'explanations and directly call the needed tool: call an observation or '
    'action tool for more evidence, answer if ready, or finish if complete.')

CHOICE_SUBMISSION_FEEDBACK = (
    'The previous reply only wrote a text option and was not yet submitted via '
    'answer. Call the answer tool to submit your choice, then submit before '
    'finishing the task.')


class TaskDraftBackend:
    """Reuse the last completed generation, without changing model context."""
    draft_scope = 'task'

    def __init__(self, backend):
        self.inner = backend
        self.reset()

    def __getattr__(self, name):
        return getattr(self.inner, name)

    @property
    def records(self):
        return self.inner.records

    @records.setter
    def records(self, value):
        self.inner.records = value

    def reset(self):
        self.previous = None

    def request(self, messages, tools, directory, kind, *args, **kwargs):
        if kind != 'generate':
            return self.inner.request(messages, tools, directory, kind, *args, **kwargs)
        if kwargs.get('draft') is not None:
            raise ValueError('task draft is owned by the harness')
        # The current runtime's structured-output grammar cannot safely verify
        # temporal drafts after a rejected token. Keep recovery requests greedy;
        # ordinary/watch requests retain their previous completed output draft.
        kwargs['draft'] = None if kwargs.get('tool_choice') == 'required' else self.previous
        try:
            result = self.inner.request(messages, tools, directory, kind, *args, **kwargs)
        except BaseException:
            self.reset()
            raise
        self.reset()
        try:
            ids = prefix_draft(result)
        except ValueError:
            # Missing IDs or an incomplete response must not revive an older draft.
            pass
        else:
            self.previous = dict(choices=[dict(finish_reason=result['choices'][0]['finish_reason'],
                                               token_ids=list(ids))])
        return result


class NativeHistory:
    """Native message protocol, owned by the harness rather than GUIAgent."""
    def __init__(self, system_prompt, keep_tool_rounds=1, visual_memory=None, watch_context='native',
                 tool_feedback='native', watch_memory_policy=None):
        if keep_tool_rounds < 1:
            raise ValueError('retain at least one tool observation')
        self.system_prompt = system_prompt
        self.keep_tool_rounds = keep_tool_rounds
        self.visual_memory = visual_memory
        if visual_memory and watch_memory_policy:
            raise ValueError('historical STM and latest-watch STM are separate policies')
        self.watch_memory_policy = watch_memory_policy
        self.latest_watch = None
        if watch_memory_policy and watch_context != 'native':
            raise ValueError('latest-watch STM uses native watch text')
        if watch_context not in ('native', 'progress', 'evidence'):
            raise ValueError('unknown watch context')
        self.watch_context = watch_context
        if tool_feedback not in ('native', 'explicit', 'truncation', 'choice_submit'):
            raise ValueError('unknown tool feedback policy')
        self.tool_feedback = tool_feedback
        self.history = []
        self.visual_scores = {}
        self.last_finish_reason = None

    def reset(self, instruction, image):
        self.visual_scores = {}
        self.latest_watch = None
        self.last_finish_reason = None
        self.history = [dict(role='system', content=self.system_prompt),
            dict(role='user', content=[
                dict(type='image_url', image_url={'url': 'data:image/png;base64,' + image}),
                dict(type='text', text=instruction)])]

    def visual_selection(self):
        if self.watch_memory_policy:
            return self.watch_memory_policy.select(self.history, self.latest_watch, self.keep_tool_rounds)
        return self.visual_memory.select(self.history, scores=self.visual_scores) if self.visual_memory else None

    def messages(self, visual_selection=None):
        result = nonthinking_messages(self.history)
        if self.watch_memory_policy:
            selection = self.visual_selection() if visual_selection is None else visual_selection
            result = project_watch_memory(result, selection)
        elif self.visual_memory:
            selection = self.visual_selection() if visual_selection is None else visual_selection
            result = project_images(result, selection)
        else:
            indices = [i for i, m in enumerate(result) if m['role'] == 'tool']
            for i in indices[:-self.keep_tool_rounds]:
                parts = []
                for part in result[i]['content']:
                    if part['type'] in ('image_url', 'video_url'):
                        label = 'Image' if part['type'] == 'image_url' else 'Video'
                        parts.append(dict(type='text', text='[%s data omitted to save tokens]' % label))
                    else:
                        parts.append(part)
                result[i]['content'] = parts
        return render_watch_media(result)

    def append_response(self, response):
        self.last_finish_reason = response['choices'][0].get('finish_reason')
        message = candidate_message(response)
        message.pop('reasoning_content')
        self.history.append(message)
        return message['tool_calls']

    def add_results(self, calls, results):
        if len(calls) != len(results):
            raise ValueError('tool_calls and results must have the same length')
        if not calls:
            feedback = 'No tool call was produced. Please call a tool to proceed.'
            if self.tool_feedback == 'explicit':
                feedback = TOOL_RECOVERY_FEEDBACK
            elif self.tool_feedback == 'truncation' and self.last_finish_reason == 'length':
                feedback = TRUNCATION_FEEDBACK
            elif self.tool_feedback == 'choice_submit' and self.unsubmitted_choice():
                feedback = CHOICE_SUBMISSION_FEEDBACK
            self.history.append(dict(role='user', content=[
                dict(type='text', text=feedback)]))
        for call, pair in zip(calls, results):
            value, kind = pair if pair is not None else (None, 'text')
            if value is None:
                parts = [dict(type='text', text='Successfully executed tool.')]
            elif kind == 'frames':
                label = 'Screenshots of the screen recording are shown below.'
                if self.watch_context == 'progress' and call['function']['name'] == 'watch':
                    args = json.loads(call['function']['arguments'])
                    fps = args.get('fps', 1)
                    expected = max(1, int(args['seconds'] * fps))
                    label += (' This watch requested %g s at %g fps; showing the first %d/%d frames in chronological order.'
                              % (args['seconds'], fps, len(value), expected))
                    if len(value) < expected:
                        label += ' This is only a prefix of the requested recording; subsequent frames are not yet available, so do not assume the target will not appear later. Continue observing if more evidence is needed.'
                    else:
                        label += ' This requested recording is complete.'
                elif self.watch_context == 'evidence' and call['function']['name'] == 'watch':
                    args = json.loads(call['function']['arguments'])
                    fps = args.get('fps', 1)
                    expected = max(1, int(args['seconds'] * fps))
                    if len(value) >= expected:
                        label += ' This watch recording is complete.'
                    else:
                        label += (' This watch is still ongoing; currently only %d frames from 0 to %g s are available; the requested %g s is not finished yet. '
                                  'If the current frames are insufficient to complete the task (for example, missing later outcomes, the full sequence, or the target timestamp), '
                                  'call watch to continue observing; if evidence is already clear, act or answer directly.'
                                  % (len(value), max(0, len(value)-1)/fps, args['seconds']))
                parts = [dict(type='text', text=label)]
                parts += [dict(type='image_url', image_url={'url': 'data:image/png;base64,' + f}) for f in value]
            elif kind == 'video':
                parts = [dict(type='text', text='The screen recording is shown below.'),
                         dict(type='video_url', video_url={'url': 'data:video/mp4;base64,' + value})]
            elif kind == 'image':
                parts = [dict(type='text', text='Here is the screenshot after executing the previous action.'),
                         dict(type='image_url', image_url={'url': 'data:image/png;base64,' + value})]
            elif kind == 'text':
                parts = [dict(type='text', text=value)]
            else:
                raise ValueError('unknown observation type: ' + kind)
            self.history.append(dict(role='tool', content=parts, tool_call_id=call['id']))

    def unsubmitted_choice(self):
        """Recognize an unsubmitted option without synthesizing an answer call."""
        if len(self.history) < 3 or self.last_finish_reason not in ('stop', 'tool_calls'):
            return False
        last = self.history[-1]
        letter = (last.get('content') or '').strip()
        if last['role'] != 'assistant' or last.get('tool_calls') or not re.fullmatch('[A-Z]', letter):
            return False
        task = ' '.join(p['text'] for p in self.history[1]['content'] if p['type'] == 'text')
        options = set(re.findall(r'(?<![A-Za-z])([A-Z])\s*[:：]', task))
        if len(options) < 2 or letter not in options:
            return False
        return not any(c['function']['name'] == 'answer' for m in self.history
                       for c in m.get('tool_calls', []))

    def freeze_observation(self, calls, previous_results):
        if not self.visual_memory:
            return None
        shadow = copy.copy(self)
        shadow.history = copy.deepcopy(self.history)
        shadow.add_results(calls[:len(previous_results)+1], [*previous_results, ([], 'frames')])
        return self.visual_memory.select(shadow.history, active_tool_index=len(shadow.history)-1,
                                         scores=self.visual_scores)

    def observation(self, calls, previous_results, frames, visual_selection=None):
        shadow = copy.copy(self)
        shadow.history = copy.deepcopy(self.history)
        shadow.add_results(calls[:len(previous_results)+1], [*previous_results, (frames, 'frames')])
        return shadow.messages(visual_selection)


class LiveStarHarness:
    """One owner for native history, streaming inference and tool execution."""
    def __init__(self, backend, context, system_prompt, tools, validator,
                 gate_kind='action', theta=DEFAULT_ACTION_THETA, keep_tool_rounds=1,
                 history_policy=DEFAULT_HISTORY_POLICY, l_max=DEFAULT_L_MAX, image_tokens=None,
                 draft_scope='task', watch_context='native', early_action_policy='all',
                 tool_feedback='native', tool_recovery='native', min_watch_frames=1,
                 watch_start_policy='gate'):
        if getattr(backend, 'state_policy', False) or getattr(backend, 'native_decisions', False):
            raise ValueError('the native harness requires a single native policy')
        if gate_kind not in ('action', 'every_frame'):
            raise ValueError('the native harness scores native actions')
        if draft_scope not in ('task', 'watch'):
            raise ValueError('unknown temporal draft scope')
        self.draft_scope = draft_scope
        self.backend = TaskDraftBackend(backend) if backend.temporal and draft_scope == 'task' else backend
        self.context = context
        self.tools, self.validator = tools, validator
        self.gate_kind, self.theta = gate_kind, theta
        if early_action_policy not in ('all', 'defer_answers'):
            raise ValueError('unknown early action policy')
        self.early_action_policy = early_action_policy
        if tool_recovery not in ('native', 'required', 'truncation_required'):
            raise ValueError('unknown tool recovery policy')
        self.tool_recovery = tool_recovery
        self.require_tool_next = False
        if type(min_watch_frames) is not int or min_watch_frames < 1:
            raise ValueError('minimum watch frames must be a positive integer')
        self.min_watch_frames = min_watch_frames
        if watch_start_policy not in ('generate', 'gate', 'decision_gate'):
            raise ValueError('unknown watch start policy')
        if watch_start_policy != 'generate' and (gate_kind != 'action' or min_watch_frames != 1):
            raise ValueError('gate watch start requires action gate and first-frame scoring')
        self.watch_start_policy = watch_start_policy
        if history_policy not in ('native', 'stm', 'latest_watch_stm'):
            raise ValueError('unknown harness history policy')
        if history_policy == 'latest_watch_stm' and getattr(backend, 'watch_transport', 'images') != 'images':
            raise ValueError('latest-watch STM requires PNG image transport')
        visual = VisualMemoryPolicy(l_max, image_tokens or Qwen3ImageTokens()) if history_policy == 'stm' else None
        watch_memory = LatestWatchPolicy(l_max, image_tokens or Qwen3ImageTokens()) if history_policy == 'latest_watch_stm' else None
        self.dialogue = NativeHistory(system_prompt, keep_tool_rounds, visual_memory=visual,
                                      watch_context=watch_context, tool_feedback=tool_feedback,
                                      watch_memory_policy=watch_memory)
        self.job_index = self.decision_index = 0
        self.pending = None
        self.executions = []
        self.last_decision_messages = None
        self.last_decision_input = None

    @property
    def history(self):
        return self.dialogue.history

    def reset_goal(self, instruction, image):
        if self.pending:
            raise RuntimeError('pending candidate crossed task boundary')
        self.dialogue.reset(instruction, image)
        if isinstance(self.backend, TaskDraftBackend):
            self.backend.reset()
        self.job_index = self.decision_index = 0
        self.executions = []
        self.require_tool_next = False
        self.last_decision_messages = None
        self.last_decision_input = None
        if hasattr(self.backend, 'reset_generation_input'):
            self.backend.reset_generation_input()

    @property
    def task_dir(self):
        return Path(self.context.task_dir)

    def new_job(self, kind):
        directory = self.task_dir/'actor_steps'/('%03d' % self.job_index)
        directory.mkdir(parents=True)
        self.job_index += 1
        self.backend.records = []
        return directory, dict(kind=kind, directory=str(directory), started_unix=time.time(), committed=False)

    def finish_job(self, directory, job, response=None):
        records, usage = self.backend.records, {}
        for record in records:
            for key, value in (record.get('response', {}).get('usage') or {}).items():
                if isinstance(value, (int, float)):
                    usage[key] = usage.get(key, 0) + value
        job.update(ended_unix=time.time(), internal_requests=len(records),
                   internal_request_seconds=sum(r['request_seconds'] for r in records), usage=usage,
                   candidate_generations=sum(r['kind']=='generate' for r in records),
                   gate_scores=sum(r['kind']=='gate' for r in records),
                   rearm_scores=sum(r['kind']=='rearm' for r in records))
        if response is not None:
            job['response'] = copy.deepcopy(response)
            job['response']['usage'] = usage
        write_json(directory/'job.json', job)

    def decide(self):
        selection = self.pending.get('visual_selection') if self.pending else self.dialogue.visual_selection()
        messages = self.dialogue.messages(selection)
        if self.pending is not None:
            pending, self.pending = self.pending, None
            directory, job, response = pending['directory'], pending['job'], pending['response']
            if pending['expected'] != messages:
                job.update(invalidated='history_changed', invalidated_unix=time.time())
                write_json(directory/'job.json', job)
                raise RuntimeError('streaming candidate no longer matches committed history')
            watch = pending['watch']
            now = time.time()
            watch.update(committed_unix=now, watch_return_to_commit_seconds=now-watch['ended_unix'],
                         ready_to_commit_seconds=now-watch['ready_unix'],
                         commit_frame_age_seconds=now-pending['frames'][watch['decision_frame_index']]['captured_unix'])
            write_json(self.task_dir/'watches.json', self.context.watches)
        else:
            directory, job = self.new_job('ordinary')
            if selection is not None:
                job['visual_selection'] = selection
            response = None
            try:
                recovery = self.require_tool_next and (self.tool_recovery == 'required'
                    or (self.tool_recovery == 'truncation_required'
                        and self.dialogue.last_finish_reason == 'length'))
                job['tool_choice'] = 'required' if recovery else 'auto'
                response = self.backend.request(messages, self.tools, directory, 'generate',
                    **({'tool_choice': 'required'} if recovery else {}))
            except BaseException as exc:
                job['error'] = str(exc)
                raise
            finally:
                self.finish_job(directory, job, response)
        choice = response['choices'][0]
        if choice.get('finish_reason') not in ('stop', 'tool_calls') and candidate_message(response)['tool_calls']:
            job['error'] = 'incomplete generation cannot execute tools'
            write_json(directory/'job.json', job)
            raise ValueError(job['error'])
        calls = self.dialogue.append_response(response)
        # Keep the actual filtered input that gave birth to this decision.
        # It is private scoring context, not another committed history turn.
        wire_input = getattr(self.backend, 'last_generation_input', None)
        self.last_decision_input = (copy.deepcopy(wire_input)
                                   if self.watch_start_policy == 'decision_gate' else None)
        self.last_decision_messages = (copy.deepcopy(wire_input['messages'] if wire_input else messages)
                                       if self.watch_start_policy == 'decision_gate' else None)
        self.require_tool_next = not calls
        job.update(committed=True, committed_unix=time.time(), chat_index=self.decision_index,
                   committed_tool_calls=calls)
        write_json(directory/'job.json', job)
        outer = dict(job, index=self.decision_index, request_started_unix=job['started_unix'],
                     request_seconds=job['internal_request_seconds'],
                     request=dict(messages=archive_media(messages, self.task_dir), tools=self.tools,
                                  tool_choice=job.get('tool_choice', 'auto'),
                                  **greedy_sampling(), max_tokens=self.backend.max_tokens))
        if wire_input is not None:
            outer['model_input'] = archive_media(wire_input, self.task_dir)
        write_json(self.task_dir/'requests'/('%03d.json' % self.decision_index), outer)
        self.decision_index += 1
        return calls

    def watch(self, env, calls, previous_results, seconds, fps, eligible, reason):
        directory, job = self.new_job('watch')
        snapshot = copy.deepcopy(self.dialogue)
        if snapshot.watch_memory_policy:
            snapshot.latest_watch = WatchFrameMemory(snapshot.watch_memory_policy, calls[len(previous_results)]['id'])
        selection = snapshot.freeze_observation(calls, previous_results)
        def prefix(frames):
            if snapshot.watch_memory_policy:
                snapshot.latest_watch.update(frames, watch_scores(self.backend.records))
            return snapshot.observation(calls, previous_results, frames, selection)
        write_json(directory/'snapshot.json', archive_media(dict(history=snapshot.history,
                   previous_results=previous_results, tool_calls=calls, visual_selection=selection,
                   visual_scores=snapshot.visual_scores), self.task_dir))
        if selection is not None:
            job['visual_selection'] = selection
        session = WatchSession(self.backend, prefix, self.tools, self.validator, directory,
            'actor_temporal', theta=self.theta, expected_frames=max(1, int(seconds*fps)),
            gate_kind=self.gate_kind, native_harness=True,
            early_action_policy=self.early_action_policy,
            min_watch_frames=self.min_watch_frames,
            initial_watch_call=(calls[len(previous_results)] if self.watch_start_policy != 'generate'
                                else None),
            initial_watch_messages=(self.last_decision_messages if self.watch_start_policy == 'decision_gate'
                                    else None),
            initial_watch_input=self.last_decision_input) if eligible else None
        frames, row, error = record_watch(env, seconds, fps, session)
        row.update(tool_call_id=calls[len(previous_results)]['id'], job_directory=str(directory),
                   early_eligible=eligible, restriction=reason, history_before_length=len(self.history),
                   feedback_type='frames')
        job.update(watch=row, frame_count=len(frames), error=str(error) if error else None)
        self.finish_job(directory, job, session.final if session and not error else None)
        self.context.watches.append(row)
        write_json(self.task_dir/'watches.json', self.context.watches)
        if error:
            raise error
        if snapshot.watch_memory_policy:
            if session is None:
                snapshot.latest_watch.update(frames, {})
            self.dialogue.latest_watch = snapshot.latest_watch
            shadow = copy.copy(snapshot)
            shadow.history = copy.deepcopy(snapshot.history)
            shadow.add_results(calls[:len(previous_results)+1], [*previous_results, (frames, 'frames')])
            selection = shadow.visual_selection()
            job.update(visual_selection=selection, watch_memory_updates=snapshot.latest_watch.updates)
            write_json(directory/'job.json', job)
        if self.dialogue.visual_memory:
            # Results from this tool batch are appended together after dispatch.
            mi = len(self.history) + len(previous_results)
            self.dialogue.visual_scores[str(mi)] = watch_scores(self.backend.records)
        if session and session.final is not None:
            if self.pending is not None:
                raise RuntimeError('pending streaming candidate overwritten')
            expected = (snapshot.observation(calls, previous_results, frames, selection)
                        if snapshot.watch_memory_policy else prefix(frames))
            self.pending = dict(response=session.final, expected=expected, directory=directory,
                                job=job, watch=row, frames=session.frames, visual_selection=selection)
        return frames

    def discard_pending(self, reason):
        if self.pending is not None:
            pending, self.pending = self.pending, None
            pending['job'].update(invalidated=reason, invalidated_unix=time.time())
            write_json(pending['directory']/'job.json', pending['job'])

    def run(self, env, max_steps=30, progress_callback=None):
        """Drive the whole episode. The release supplies the environment/grader."""
        if not self.history or self.decision_index:
            raise RuntimeError('reset_goal is required before a new task loop')
        feedbacks = [dict(type='image', content=env.get_screenshot())]
        finished = False
        try:
            while self.decision_index < max_steps and not finished:
                calls = self.decide()
                results = []
                step = self.decision_index - 1
                for call_index, call in enumerate(calls):
                    name = call['function']['name']
                    if progress_callback:
                        progress_callback(step=step+1, func_name=name)
                    try:
                        args = json.loads(call['function']['arguments'])
                    except json.JSONDecodeError as exc:
                        results.append(('JSON parse error: %s' % exc, 'text'))
                        break
                    valid, error = self.validator(name, args)
                    if not valid:
                        results.append((error, 'text'))
                        break
                    execution = dict(step=step, call_index=call_index, tool_call_id=call['id'],
                                     function=name, arguments=args, started_unix=time.time())
                    self.executions.append(execution)
                    write_json(self.task_dir/'executions.json', self.executions)
                    kind = 'image'
                    if name == 'click':
                        result = env.click_at(args['x']/1000.*env.width, args['y']/1000.*env.height)
                    elif name == 'swipe':
                        result = env.swipe(args['x1']/1000.*env.width, args['y1']/1000.*env.height,
                                           args['x2']/1000.*env.width, args['y2']/1000.*env.height)
                    elif name == 'mark_point':
                        result = env.mark_point(args['x']/1000.*env.width, args['y']/1000.*env.height)
                    elif name == 'type':
                        result = env.type_text(args['text'])
                    elif name == 'wait':
                        result = env.wait(args['seconds'])
                    elif name == 'watch':
                        reason = ('watch_not_last_in_batch' if call_index != len(calls)-1 else
                                  'no_next_decision_budget' if self.decision_index >= max_steps else
                                  'batch_already_finished' if finished else None)
                        result = self.watch(env, calls, results, args['seconds'], args.get('fps', 1),
                                            reason is None, reason)
                        kind = 'frames'
                    elif name == 'finish':
                        finished, result = True, None
                    else:
                        result, kind = None, 'text'
                    execution['ended_unix'] = time.time()
                    write_json(self.task_dir/'executions.json', self.executions)
                    results.append((result, kind))
                self.dialogue.add_results(calls, results)
                if results and results[-1][0] is not None:
                    feedbacks.append(dict(type=results[-1][1], content=results[-1][0]))
        finally:
            self.discard_pending('task_end')
            write_json(self.task_dir/'history.json', archive_media(self.history, self.task_dir))
        history = copy.deepcopy(self.history)
        for message in history:
            if isinstance(message['content'], list):
                message['content'] = [p for p in message['content'] if p['type'] not in ('image_url', 'video_url')]
        return feedbacks, history
