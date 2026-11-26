"""Cheap live progress; read saved task traces only for the final report."""
import time

from .native_model import write_json


class ProgressReporter:
    def __init__(self, summarize):
        self.summarize = summarize
        self.final_results = None
        self.final_report = None

    def __call__(self, out, tasks, results, durations):
        if len(results) == len(tasks):
            if self.final_results != results:
                self.final_report = self.summarize(out, tasks, results, durations)
                self.final_results = dict(results)
            return self.final_report
        n = len(results)
        report = dict(completed=n, total=len(tasks), complete=False,
            summary_pending=True, updated_unix=time.time(), tasks=[],
            task_macro=dict(n=n, errors=sum(score is None for score, _ in results.values()),
                sr=sum(float(score or 0) for score, _ in results.values()) / n if n else None))
        write_json(out / 'report.json', report)
        return report
