#include "core/radix_prefix_cache.h"

#include <array>
#include <cstdint>
#include <iostream>
#include <vector>

namespace {
int failures = 0;
void check(bool condition, const char* message) {
    if (!condition) {
        std::cerr << "FAIL: " << message << '\n';
        ++failures;
    }
}
std::array<std::uint64_t, 2> digest(std::uint64_t v) { return {v, v * 7 + 1}; }
} // namespace

int main() {
    using ninfer::RadixPrefixCache;
    RadixPrefixCache tree;
    const std::vector<std::int32_t> a{1, 2, 3, 4};
    const std::vector<std::int32_t> b{1, 2, 3, 9};
    const std::vector<std::int32_t> c{1, 2, 3, 4, 5};
    tree.insert(a, digest(10));
    tree.insert(b, digest(20));
    tree.insert(c, digest(30));
    check(tree.digest_count() == 3, "three digests recorded");
    check(tree.node_count() == 5, "shared prefix compresses: root + split + 3 leaves");

    auto hit = tree.match(a);
    check(hit.first == 4 && hit.second != nullptr && hit.second->digest == digest(10),
          "exact match returns the stored digest");
    tree.unlock(hit.second);
    hit = tree.match(std::vector<std::int32_t>{1, 2, 3, 4, 5, 6});
    check(hit.first == 5 && hit.second->digest == digest(30),
          "longest digest prefix wins over a longer non-digest path");
    tree.unlock(hit.second);
    hit = tree.match(std::vector<std::int32_t>{1, 2, 3});
    check(hit.first == 0 && hit.second == nullptr, "a split point without a digest is no match");
    hit = tree.match(std::vector<std::int32_t>{7});
    check(hit.first == 0 && hit.second == nullptr, "unknown first token is no match");

    // Re-inserting the same prefix must not double-count.
    tree.insert(a, digest(10));
    check(tree.digest_count() == 3, "re-insert does not double-count a digest");

    // Eviction takes unlocked leaves, LRU first, and respects locks.
    auto locked = tree.match(b);
    check(locked.second != nullptr, "lock a leaf for eviction test");
    check(tree.evict_to(2) == 1, "evict_to drops exactly one digest");
    check(tree.digest_count() == 2, "digest count drops after eviction");
    tree.unlock(locked.second);
    check(tree.evict_to(0) == 2, "unlocked leaves all evict");
    check(tree.digest_count() == 0, "no digests remain");
    if (failures != 0) { return 1; }
    std::cout << "radix prefix cache: insert, split, longest-prefix match, eviction ok\n";
    return 0;
}