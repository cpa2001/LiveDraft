"""Regression coverage for library handlers surviving consecutive resident jobs."""
from contextlib import redirect_stderr
import io
import logging
from pathlib import Path
import signal
import subprocess
import sys
import tempfile
import threading
import time
from types import SimpleNamespace
import unittest
from unittest.mock import patch

from benchmark.scripts.resident_logging import ResidentLogStreams


class ResidentLoggingTest(unittest.TestCase):
    def setUp(self):
        self.logger=logging.getLogger('resident_logging_regression')
        self.logger.propagate=False;self.logger.setLevel(logging.WARNING)
        self.handlers=list(self.logger.handlers);self.logger.handlers=[]

    def tearDown(self):
        for handler in self.logger.handlers:handler.close()
        self.logger.handlers=self.handlers

    def test_lazy_library_handler_survives_closed_previous_job(self):
        fallback=io.StringIO();streams=ResidentLogStreams(fallback)
        with tempfile.TemporaryDirectory() as folder:
            root=Path(folder)
            with (root/'first.log').open('w') as first, redirect_stderr(first), streams.bind(first):
                handler=logging.StreamHandler()  # Emulates lazy Transformers logger setup.
                self.logger.addHandler(handler);self.logger.warning('first job')
            self.assertTrue(first.closed)
            self.logger.warning('between jobs')
            with (root/'second.log').open('w') as second, redirect_stderr(second), streams.bind(second):
                self.logger.warning('second job')
            self.assertEqual((root/'first.log').read_text(),'first job\n')
            self.assertEqual((root/'second.log').read_text(),'second job\n')
            self.assertEqual(fallback.getvalue(),'between jobs\n')
            self.logger.warning('after second job')
            self.assertEqual(fallback.getvalue(),'between jobs\nafter second job\n')

    def test_failed_job_detaches_handler_before_log_closes(self):
        fallback=io.StringIO();streams=ResidentLogStreams(fallback)
        with tempfile.TemporaryDirectory() as folder:
            with self.assertRaisesRegex(RuntimeError,'job failure'):
                with (Path(folder)/'failed.log').open('w') as stream, redirect_stderr(stream), streams.bind(stream):
                    handler=logging.StreamHandler();self.logger.addHandler(handler)
                    raise RuntimeError('job failure')
            self.logger.warning('still usable')
            self.assertEqual(fallback.getvalue(),'still usable\n')

    def test_external_file_handler_keeps_its_own_destination(self):
        with tempfile.TemporaryDirectory() as folder:
            path=Path(folder)/'separate.log';external=logging.FileHandler(path)
            self.logger.addHandler(external)
            with ResidentLogStreams(io.StringIO()).bind(io.StringIO()):
                self.logger.warning('separate file')
            self.assertEqual(path.read_text(),'separate file\n')

    def test_dynamic_stderr_handler_follows_redirect_without_rebinding(self):
        handler=logging._StderrHandler(logging.WARNING)
        self.logger.addHandler(handler)
        outside=io.StringIO();streams=ResidentLogStreams(io.StringIO())
        with tempfile.TemporaryDirectory() as folder, redirect_stderr(outside):
            root=Path(folder)
            for name in ['first','second']:
                with (root/f'{name}.log').open('w') as stream, redirect_stderr(stream), streams.bind(stream):
                    self.logger.warning(name)
                self.assertEqual((root/f'{name}.log').read_text(),name+'\n')
            self.logger.warning('outside')
            self.assertEqual(outside.getvalue(),'outside\n')

    def test_real_resident_worker_rotates_two_jobs_with_both_handler_types(self):
        from benchmark.scripts import harness_rt_worker as worker
        from transformers.utils import logging as tf_logging
        from utils import setup_logging
        engine=SimpleNamespace(calls=[],_sent_mm_uuids=set(),session_lock=SimpleNamespace(_depth=0))
        count=0
        def run_once(args,bundle):
            nonlocal count
            setup_logging()
            if not count:
                tf_logging._reset_library_root_logger()
                fixed=logging.StreamHandler()
                fixed.flush=sys.stderr.flush  # Actual Transformers behavior.
                self.logger.addHandler(fixed)
                self.logger.addHandler(logging._StderrHandler(logging.WARNING))
            count+=1;self.logger.warning('job %s',count)
            tf_logging.get_logger('transformers.actual_worker_regression').warning('job %s',count)
            return 0
        with tempfile.TemporaryDirectory() as folder:
            root=Path(folder);control=root/'control';control.mkdir();controller_errors=[]
            def controller():
                try:
                    for index in [1,2]:
                        job=str(index)
                        worker.save_json(control/'job.json',dict(id=job,argv=[
                            '--config','29_tetris+29_01+qwen3-vl-8b-instruct',
                            '--harness','livestar-native','--seed','7','--out-dir',str(root/job)]))
                        deadline=time.monotonic()+10
                        while time.monotonic()<deadline:
                            status=control/'status.json'
                            if status.exists():
                                state=worker.json.loads(status.read_text())
                                if state.get('phase')=='error':raise AssertionError(state)
                                if state.get('phase')=='done' and state.get('job')==job:break
                            time.sleep(.01)
                        else:raise TimeoutError('worker did not finish job')
                    worker.save_json(control/'job.json',dict(id='stop',stop=True))
                except BaseException as exc:controller_errors.append(exc)
            old_signal=signal.getsignal(signal.SIGTERM)
            root_logger=logging.getLogger();old_handlers=root_logger.handlers;root_logger.handlers=[]
            thread=threading.Thread(target=controller,daemon=True);thread.start()
            try:
                with patch.object(sys,'argv',['worker','--control',str(control)]), \
                        patch.object(worker,'connect_observer',return_value=(engine,None,None)), \
                        patch.object(worker,'run_once',side_effect=run_once):
                    self.assertEqual(worker.main(),0)
                thread.join(1);self.assertFalse(thread.is_alive());self.assertFalse(controller_errors)
                self.assertEqual(count,2)
                for index in [1,2]:
                    text=(root/str(index)/'process.log').read_text()
                    self.assertEqual(text.count(f'job {index}'),3)
                    self.assertNotIn('Logging error',text)
            finally:
                tf_logging._reset_library_root_logger()
                signal.signal(signal.SIGTERM,old_signal);root_logger.handlers=old_handlers

    def test_actual_transformers_logger_survives_two_closed_job_logs(self):
        script='''
import io, tempfile
from pathlib import Path
from transformers.utils import logging as tf_logging
from benchmark.scripts.resident_logging import ResidentLogStreams
tf_logging._reset_library_root_logger()
fallback=io.StringIO();streams=ResidentLogStreams(fallback)
with tempfile.TemporaryDirectory() as folder:
    root=Path(folder)
    with (root/'one').open('w') as stream, streams.bind(stream):
        logger=tf_logging.get_logger('transformers.resident_regression')
        logger.warning('one')
    logger.warning('between')
    with (root/'two').open('w') as stream, streams.bind(stream):
        logger.warning('two')
    logger.warning('after')
    assert 'one' in (root/'one').read_text()
    assert 'two' in (root/'two').read_text()
    assert 'between' in fallback.getvalue() and 'after' in fallback.getvalue()
    assert 'Logging error' not in fallback.getvalue()
tf_logging._reset_library_root_logger()
'''
        result=subprocess.run([sys.executable,'-c',script],cwd=Path(__file__).resolve().parents[2],
            text=True,capture_output=True,timeout=45)
        self.assertEqual(result.returncode,0,result.stderr)
        self.assertNotIn('Logging error',result.stderr)


if __name__=='__main__':unittest.main()
