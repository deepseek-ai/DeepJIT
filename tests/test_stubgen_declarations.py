import ast
import tempfile
import unittest
from importlib.util import find_spec
from pathlib import Path

from deep_jit.stubgen import _extract_cpp_ast_metadata, _postprocess_pyi


@unittest.skipUnless(find_spec('tree_sitter') and find_spec('tree_sitter_cpp'), 'requires C++ AST support')
class StubDeclarationsTest(unittest.TestCase):
    def test_unnamed_declaration_and_named_definition(self):
        for header, source in [('a.hpp', 'z.cpp'), ('z.hpp', 'a.cpp')]:
            with self.subTest(header=header), tempfile.TemporaryDirectory() as tmp:
                root = Path(tmp)
                (root / header).write_text('// Sum endpoints.\nint add(int, int);', encoding='utf-8')
                (root / source).write_text('int add(int left, int right) { return left + right; }', encoding='utf-8')
                stub = root / 'module.pyi'
                stub.write_text('def add(arg0: int, arg1: int) -> int:\n    ...\n', encoding='utf-8')
                _postprocess_pyi(stub, *_extract_cpp_ast_metadata(root))
                fn = ast.parse(stub.read_text(encoding='utf-8')).body[0]
                self.assertEqual([p.arg for p in fn.args.posonlyargs], ['left', 'right'])
                self.assertEqual(ast.get_docstring(fn), 'Sum endpoints.')

    def test_ambiguous_names_stay_unresolved(self):
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            (root / 'bindings.cpp').write_text('''
int scale(int);
int scale(float factor);
int move(int offset);
int move(int distance);
namespace cpu { int run(int); }
namespace gpu { int run(int threads); }
''', encoding='utf-8')
            funcs, _, _ = _extract_cpp_ast_metadata(root)
            self.assertIsNone(funcs[None, 'scale', 1][0])
            self.assertIsNone(funcs[None, 'move', 1][0])
            self.assertIsNone(funcs[None, 'run', 1][0])
