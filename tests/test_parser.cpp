// Run in an empty temporary directory.
#include <deep_jit/utils/parser.hpp>
#include <cassert>
#include <iostream>
#include <stdexcept>

int main() {
    namespace fs = std::filesystem;
    if (fs::exists("first") || fs::exists("second"))
        throw std::runtime_error("run in an empty temporary directory");
    fs::create_directories("first/lib");
    fs::create_directories("second/lib");
    deep_jit::Parser parser({"first", "second"}, {"lib/"});
    const std::string root = "#include <other/ignored.h>\n#include <lib/a.h>\n";
    const std::string a = "#include <lib/b.h>\n";
    const std::string b = "// tracked\n";
    std::ofstream("second/lib/a.h") << a;

    auto failure = [](deep_jit::Parser& p, const std::string& code, const std::string& expected) {
        try {
            p.parse_into_hash(code);
            assert(false);
        } catch (const std::exception& e) {
            std::cout << e.what() << std::endl;
            assert(std::string(e.what()).find(expected) != std::string::npos);
            assert(p.visiting.empty() && p.cache.empty());
        }
    };
    failure(parser, root, "lib/b.h");
    failure(parser, a, "first, second");
    deep_jit::Parser empty({}, {"lib/"});
    failure(empty, a, "lib/b.h");
    std::ofstream("first/lib/b.h") << b;
    fs::permissions("first/lib/b.h", fs::perms::none);
    if (!std::ifstream("first/lib/b.h"))
        failure(parser, root, "failed to open: first/lib/b.h");
    fs::permissions("first/lib/b.h", fs::perms::owner_all);
    std::ofstream("first/lib/b.h") << "#include <lib/a.h>\n";
    failure(parser, root, "circular include");
    std::ofstream("first/lib/b.h") << b;
    std::ofstream("second/lib/b.h") << "shadow";
    using deep_jit::hash::FNV1a;
    const auto ah = FNV1a().update(a).update(FNV1a().update(b).get_hex_digest()).get_hex_digest();
    const auto expected = FNV1a().update(root).update(ah).get_hex_digest();
    assert(parser.parse_into_hash(root) == expected);
    assert(parser.cache.size() == 2 && parser.visiting.empty());
    fs::remove("first/lib/b.h");
    assert(parser.parse_into_hash(root) == expected);
    std::cout << "retry, precedence, hash and cache PASS " << expected << '\n';
}
