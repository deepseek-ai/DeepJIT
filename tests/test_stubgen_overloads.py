import ast
import tempfile
import unittest
from importlib.util import find_spec
from pathlib import Path

from deep_jit.stubgen import _extract_cpp_ast_metadata, _postprocess_pyi


@unittest.skipUnless(find_spec('tree_sitter') and find_spec('tree_sitter_cpp'), 'requires the optional C++ AST pass')
class TestStubgen(unittest.TestCase):
    def test_overloaded_targets(self):
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            (root / 'bindings.cpp').write_text('''
// Advance by an offset.
int advance(int offset);
// Measure the interval.
int between(int start, int stop);
double scale(double factor);
void bind(py::module_& m) {
    m.def("shift", &advance);
    m.def("shift", &between);
    m.def("convert", &advance);
    m.def("convert", &scale);
}
''', encoding='utf-8')
            stub = root / '_C.pyi'
            stub.write_text('''\
import typing
@typing.overload
def shift(arg0: int) -> int:
    ...
@typing.overload
def shift(arg0: int, arg1: int) -> int:
    ...
@typing.overload
def convert(arg0: int) -> int:
    ...
@typing.overload
def convert(arg0: float) -> float:
    ...
''', encoding='utf-8')
            _postprocess_pyi(stub, *_extract_cpp_ast_metadata(root))
            tree = ast.parse(stub.read_text(encoding='utf-8'))

        first, second, *ambiguous = [n for n in tree.body if isinstance(n, ast.FunctionDef)]
        self.assertEqual([p.arg for p in first.args.posonlyargs], ['offset'])
        self.assertEqual(ast.get_docstring(first), 'Advance by an offset.')
        self.assertEqual([p.arg for p in second.args.posonlyargs], ['start', 'stop'])
        self.assertEqual(ast.get_docstring(second), 'Measure the interval.')
        for fn in ambiguous:
            self.assertEqual([p.arg for p in fn.args.args], ['arg0'])
            self.assertIsNone(ast.get_docstring(fn))


if __name__ == '__main__':
    unittest.main()
