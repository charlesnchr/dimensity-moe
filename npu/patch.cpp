// Makes new versions of files on the phone from what `difference` in host/patch.c wrote.
// usage: patch FILE...     FILE.patch and FILE become the new FILE
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <string>
#include <vector>

static std::vector<char> whole(const std::string &path) {
    FILE *f = std::fopen(path.c_str(), "rb");
    if (!f)
        std::printf("FAIL cannot read %s\n", path.c_str()), std::exit(1);
    std::fseek(f, 0, SEEK_END);
    std::vector<char> v(std::ftell(f));
    std::rewind(f);
    const bool read = std::fread(v.data(), 1, v.size(), f) == v.size();
    std::fclose(f);
    if (!read)
        std::printf("FAIL cannot read %s\n", path.c_str()), std::exit(1);
    return v;
}

int main(int argc, char **argv) {
    for (int k = 1; k < argc; ++k) {
        const std::string path = argv[k];
        const auto old = whole(path), patch = whole(path + ".patch");
        FILE *f = std::fopen((path + ".new").c_str(), "wb");
        bool good = f;
        for (size_t at = 0; good && at + 16 <= patch.size();) {
            uint64_t from, size;
            std::memcpy(&from, &patch[at], 8), std::memcpy(&size, &patch[at + 8], 8);
            at += 16;
            const bool plain = from == ~uint64_t(0);
            good = plain ? size <= patch.size() - at : from <= old.size() && size <= old.size() - from;
            good = good && std::fwrite(plain ? &patch[at] : &old[from], 1, size, f) == size;
            at += plain ? size : 0;
        }
        if (!f || std::fclose(f) || !good || std::rename((path + ".new").c_str(), path.c_str()))
            return std::printf("FAIL cannot patch %s\n", path.c_str()), 1;
        std::remove((path + ".patch").c_str());
    }
    std::printf("patched %d files\n", argc - 1);
}
