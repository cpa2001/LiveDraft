"""Streaming watch dispatch; other action branches follow the frozen official runner.

Compare with source_snapshot/benchmark/main_threaded.py. Official worker,
validation, history filtering, 30-step budget and grading remain unchanged.
"""
import json


def run_task(env, agent, use_video=True, max_steps=10, progress_callback=None):
    from main_threaded import validate_tool_args
    from .native_model import write_json
    import time
    model = agent.model.inner
    executions = []
    finished = False
    feedbacks = [{"type": "image", "content": env.get_screenshot()}]

    for i in range(max_steps):
        tool_calls = agent.step()
        results = []

        for call_index, tool_call in enumerate(tool_calls):
            func_name = tool_call.function.name
            if progress_callback:
                progress_callback(step=i + 1, func_name=func_name)

            # Parse tool arguments
            try:
                args = json.loads(tool_call.function.arguments)
            except json.JSONDecodeError as e:
                results.append((f"JSON parse error: {str(e)}", 'text'))
                break

            # Validate argument types
            is_valid, error_msg = validate_tool_args(func_name, args)
            if not is_valid:
                results.append((error_msg, 'text'))
                break

            execution = dict(step=i, call_index=call_index, tool_call_id=tool_call.id,
                             function=func_name, arguments=args, started_unix=time.time())
            executions.append(execution)
            write_json(model.context.task_dir/'executions.json', executions)
            # Dispatch to the corresponding environment action (normalized to env size)
            if func_name == "click":
                result = env.click_at(
                    args['x'] / 1000.0 * env.width,
                    args['y'] / 1000.0 * env.height,
                )
                observation_type = 'image'
            elif func_name == "swipe":
                result = env.swipe(
                    args['x1'] / 1000.0 * env.width,
                    args['y1'] / 1000.0 * env.height,
                    args['x2'] / 1000.0 * env.width,
                    args['y2'] / 1000.0 * env.height,
                )
                observation_type = 'image'
            elif func_name == 'mark_point':
                result = env.mark_point(
                    args['x'] / 1000.0 * env.width,
                    args['y'] / 1000.0 * env.height,
                )
                observation_type = 'image'
            elif func_name == "type":
                result = env.type_text(args['text'])
                observation_type = 'image'
            elif func_name == "wait":
                result = env.wait(args['seconds'])
                observation_type = 'image'
            elif func_name == "watch":
                fps = args.get('fps', 1)
                eligible = call_index == len(tool_calls)-1 and i+1 < max_steps and not finished
                reason = ('watch_not_last_in_batch' if call_index != len(tool_calls)-1 else
                          'no_next_decision_budget' if i+1 >= max_steps else
                          'batch_already_finished' if finished else None)
                result = model.watch(env, agent, tool_calls, results, args['seconds'], fps, eligible, reason)
                observation_type = getattr(model, 'watch_observation_type', 'frames')
            elif func_name == "finish":
                finished = True
                result = None
                observation_type = 'image'
            elif func_name == "answer":
                result = None
                observation_type = 'text'
            else:
                result = None
                observation_type = 'text'

            execution['ended_unix'] = time.time()
            write_json(model.context.task_dir/'executions.json', executions)
            results.append((result, observation_type))

        # Append tool responses from this turn back into the agent history
        agent.add_tool_responses(tool_calls, results)

        # Keep only the last tool_call result in feedbacks for logging
        if results and results[-1] and results[-1][0] is not None:
            last_result, last_observation_type = results[-1]
            feedbacks.append({
                "type": last_observation_type,
                "content": last_result,
            })

        if finished:
            break

    # Strip large image/video payloads from agent.history for compact JSON logs
    history = []
    for item in agent.history:
        new_item = item.copy()
        if isinstance(new_item["content"], list):
            new_item["content"] = [
                c for c in new_item["content"]
                if c["type"] not in ("image_url", "video_url")
            ]
        history.append(new_item)

    return feedbacks, history


