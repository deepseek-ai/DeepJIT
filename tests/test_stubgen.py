import sys
import tempfile
import unittest
from pathlib import Path

if __name__ == '__main__':
    sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from deep_jit.stubgen import _postprocess_pyi


class StubgenTest(unittest.TestCase):
    def process(self, signature: str) -> str:
        with tempfile.TemporaryDirectory() as tmp:
            path = Path(tmp) / '_C.pyi'
            path.write_text(f'{signature}:\n    ...\n', encoding='utf-8')
            _postprocess_pyi(path, {}, {}, {}, self_module='_C')
            return path.read_text(encoding='utf-8').splitlines()[0]

    def test_preserve_string_default(self):
        self.assertEqual(
            self.process("def status(label: str = '_C.debug') -> _C.EventHandle"),
            "def status(label: str = '_C.debug') -> EventHandle:",
        )

    def test_preserve_strings_in_mixed_default(self):
        self.assertEqual(
            self.process(r'def setup(config: _C.Config = (_C.Mode.AUTO, "log=\"_C.debug\""))'),
            r'def setup(config: Config = (Mode.AUTO, "log=\"_C.debug\"")):',
        )

    def test_strip_qualified_default_and_keep_external_type(self):
        self.assertEqual(
            self.process('def run(mode: _C.Mode = _C.Mode.AUTO) -> other._C.Result'),
            'def run(mode: Mode = Mode.AUTO) -> other._C.Result:',
        )

    def test_preserve_literal_values_and_strip_forward_references(self):
        self.assertEqual(
            self.process('def log(x: "_C.Event", tag: typing.Literal["_C.debug"] = "_C.debug")'
                         ' -> tuple[Literal["_C.debug"], "_C.Event"]'),
            'def log(x: "Event", tag: typing.Literal["_C.debug"] = "_C.debug")'
            ' -> tuple[Literal["_C.debug"], "Event"]:',
        )


if __name__ == '__main__':
    unittest.main()
