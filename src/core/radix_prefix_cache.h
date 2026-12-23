#pragma once

// Path-compressed radix tree over token-id sequences, after SGLang's RadixAttention: edges are
// token sequences, not single tokens, so branch-free paths compress into one node; a partial
// match splits a node at the divergence point. A node maps a prefix to a page digest (the KV
// pages of that prefix, keyed as DiskKVIdentity) and is pinned with lock_ref while a request
// uses it. Eviction takes unlocked KV-present leaves only, least recently used first, walking
// tip-to-root as parents become leaves. Header-only; the DiskKVBridge owns one when
// --prefix-cache radix is set.

#include <cstddef>
#include <cstdint>
#include <memory>
#include <span>
#include <unordered_map>
#include <utility>
#include <vector>

namespace ninfer {

class RadixPrefixCache {
public:
    struct Node {
        std::vector<std::int32_t> edge; // token ids from the parent to this node
        std::array<std::uint64_t, 2> digest{}; // page digest of the prefix ending here
        bool has_digest = false;
        std::uint32_t lock_ref = 0; // >0: in use, not evictable
        std::uint64_t last_used = 0; // monotonic tick, for LRU eviction
        std::unordered_map<std::int32_t, std::unique_ptr<Node>> children;
    };

    // Longest stored prefix of `tokens`: returns (matched tokens, node). Locks the matched
    // node (and its ancestors are implied by the path) while the caller uses it; unlock()
    // releases it. Returns (0, nullptr) on no match.
    std::pair<std::size_t, Node*> match(std::span<const std::int32_t> tokens) {
        Node* node = &root_;
        std::size_t matched = 0;
        Node* best_node     = nullptr;
        std::size_t best     = 0;
        while (matched < tokens.size()) {
            auto it = node->children.find(tokens[matched]);
            if (it == node->children.end()) { break; }
            Node* child = it->second.get();
            const std::size_t common = common_prefix(child->edge, tokens.subspan(matched));
            if (common == 0) { break; }
            if (common < child->edge.size()) {
                // Partial match: split the edge at the divergence point.
                split(child, common);
                child = node->children[tokens[matched]].get();
            }
            matched += child->edge.size();
            node = child;
            if (node->has_digest) { best_node = node; best = matched; }
        }
        if (best_node == nullptr) { return {0, nullptr}; }
        best_node->lock_ref++;
        best_node->last_used = ++tick_;
        return {best, best_node};
    }

    void unlock(Node* node) {
        if (node != nullptr && node->lock_ref > 0) { --node->lock_ref; }
    }

    // Records `digest` for the prefix `tokens`, creating/splitting nodes as needed.
    void insert(std::span<const std::int32_t> tokens, std::array<std::uint64_t, 2> digest) {
        Node* node = &root_;
        std::size_t at = 0;
        while (at < tokens.size()) {
            auto it = node->children.find(tokens[at]);
            if (it == node->children.end()) {
                auto child = std::make_unique<Node>();
                child->edge.assign(tokens.begin() + std::ptrdiff_t(at), tokens.end());
                node->children.emplace(tokens[at], std::move(child));
                node = node->children[tokens[at]].get();
                ++node_count_;
                at = tokens.size();
                break;
            }
            Node* child = it->second.get();
            const std::size_t common = common_prefix(child->edge, tokens.subspan(at));
            if (common < child->edge.size()) {
                split(child, common);
                child = node->children[tokens[at]].get();
            }
            at += child->edge.size();
            node = child;
        }
        node->digest     = digest;
        if (!node->has_digest) { ++digest_count_; }
        node->has_digest = true;
        node->last_used  = ++tick_;
    }

    // Evicts unlocked leaves with digests until at most `max_nodes` digest nodes remain.
    // Returns the number evicted. Parents become leaves as their children go.
    std::size_t evict_to(std::size_t max_nodes) {
        std::size_t evicted = 0;
        while (digest_count_ > max_nodes) {
            Node* victim = find_lru_leaf(&root_);
            if (victim == nullptr) { break; }
            victim->has_digest = false;
            victim->digest     = {};
            --digest_count_;
            ++evicted;
        }
        return evicted;
    }

    [[nodiscard]] std::size_t digest_count() const noexcept { return digest_count_; }
    [[nodiscard]] std::size_t node_count() const noexcept { return node_count_; }

private:
    static std::size_t common_prefix(std::span<const std::int32_t> a,
                                     std::span<const std::int32_t> b) {
        std::size_t n = 0;
        while (n < a.size() && n < b.size() && a[n] == b[n]) { ++n; }
        return n;
    }

    // Splits `child` (owned by `parent` via its first token) at `at`: the first `at` tokens
    // stay on the child, the rest move to a new node below it.
    void split(Node* child, std::size_t at) {
        auto rest = std::make_unique<Node>();
        rest->edge.assign(child->edge.begin() + std::ptrdiff_t(at), child->edge.end());
        rest->digest     = child->digest;
        rest->has_digest = child->has_digest;
        rest->lock_ref   = child->lock_ref;
        rest->last_used  = child->last_used;
        rest->children   = std::move(child->children);
        if (rest->has_digest) { /* digest moved, not duplicated */ }
        child->edge.resize(at);
        child->digest     = {};
        child->has_digest = false;
        child->lock_ref   = 0;
        child->children.emplace(rest->edge.front(), std::move(rest));
        ++node_count_;
    }

    Node* find_lru_leaf(Node* node) {
        Node* best = nullptr;
        std::uint64_t best_tick = UINT64_MAX;
        std::vector<Node*> stack{node};
        while (!stack.empty()) {
            Node* cur = stack.back();
            stack.pop_back();
            // A digest node is evictable once no descendant still holds a digest:
            // eviction clears digests tip-to-root, and an emptied child node must
            // not block its parent forever.
            if (cur->has_digest && cur->lock_ref == 0 && !has_digest_descendant(cur) &&
                cur->last_used < best_tick) {
                best      = cur;
                best_tick = cur->last_used;
            }
            for (auto& [key, child] : cur->children) { stack.push_back(child.get()); }
        }
        return best;
    }

    static bool has_digest_descendant(Node* node) {
        std::vector<Node*> stack;
        for (auto& [key, child] : node->children) { stack.push_back(child.get()); }
        while (!stack.empty()) {
            Node* cur = stack.back();
            stack.pop_back();
            if (cur->has_digest) { return true; }
            for (auto& [key, child] : cur->children) { stack.push_back(child.get()); }
        }
        return false;
    }

    Node root_{};
    std::size_t digest_count_ = 0;
    std::size_t node_count_   = 1; // root
    std::uint64_t tick_       = 0;
};

} // namespace ninfer