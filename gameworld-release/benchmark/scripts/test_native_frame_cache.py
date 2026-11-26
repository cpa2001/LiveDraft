import hashlib
from pathlib import Path
import tempfile
from types import SimpleNamespace as NS
import unittest
from dataclasses import dataclass
from runtime.native_frame_cache import NativeFrameCache,append_native_labels


class FrameCacheTests(unittest.TestCase):
    def test_suffix_labels_preserve_distinct_raw_and_expanded_image_spans(self):
        @dataclass(frozen=True)
        class Prompt:
            token_ids:tuple
            expected_ids:tuple
            frames:tuple
            answer_span:object=None
            raw_label_span:object=None
        pixels=object()
        base=Prompt((1,2,3),(1,2,2,2,3),(pixels,))
        suffix=append_native_labels(base,[10,20])
        self.assertEqual(suffix.token_ids,(1,2,3,10,20))
        self.assertEqual(suffix.expected_ids,(1,2,2,2,3,10,20))
        self.assertEqual((suffix.raw_label_span,suffix.answer_span),((3,5),(5,7)))
        self.assertIs(suffix.frames[0],pixels)
        self.assertIsNone(base.answer_span)
        with self.assertRaises(ValueError):append_native_labels(suffix,[30])

    def test_reuse_checks_identity_and_replacement_reloads(self):
        calls=[]
        def load(path, digest=None):
            raw=path.read_bytes();key=hashlib.sha256(raw).hexdigest()
            if digest is not None and digest != key:raise ValueError('digest')
            calls.append(path);return NS(key=key,data=raw)
        with tempfile.TemporaryDirectory() as tmp:
            path=Path(tmp)/'image.png';path.write_bytes(b'first')
            cache=NativeFrameCache(load)
            first=cache(path)
            self.assertIs(cache(path,first.key),first)
            with self.assertRaises(ValueError):cache(path,'wrong')
            other=Path(tmp)/'replacement';other.write_bytes(b'other');other.replace(path)
            self.assertEqual(cache(path).data,b'other')
            self.assertEqual(len(calls),2)

    def test_capacity_is_bounded_and_cache_clear_keeps_returned_frames_valid(self):
        with tempfile.TemporaryDirectory() as tmp:
            cache=NativeFrameCache(lambda path,digest:NS(key=path.name,data=path.read_bytes()),capacity=2)
            old=None
            for i in range(3):
                p=Path(tmp)/str(i);p.write_bytes(str(i).encode());frame=cache(p)
                if old is None:old=frame
            self.assertEqual(len(cache.frames),2)
            cache.clear();self.assertEqual(old.data,b'0');self.assertEqual(len(cache.frames),0)


if __name__=='__main__':unittest.main()
