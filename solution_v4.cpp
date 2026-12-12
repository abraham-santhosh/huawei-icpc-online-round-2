#include <algorithm>
#include <array>
#include <bitset>
#include <chrono>
#include <cmath>
#include <cstdint>
#include <iostream>
#include <limits>
#include <queue>
#include <random>
#include <string>
#include <vector>

using namespace std;
using i64 = long long;
using Clock = chrono::steady_clock;
using Order = vector<int>;
constexpr int MAX_N = 500;

struct Agent {
    i64 length, inputPrice, outputPrice;
    int first, last;
    vector<int> before, after;
};

struct Metrics {
    i64 cost = 0;
    int gain = 0;
    int risk = 0;
};

// All gain, risk, and quality values are stored in thousandths.
int readDecimal() {
    string token;
    cin >> token;
    int value = 0, decimals = 0;
    bool fractional = false;
    for (char digit : token) {
        if (digit == '.') {
            fractional = true;
        } else {
            value = 10 * value + digit - '0';
            decimals += fractional;
        }
    }
    while (decimals++ < 3) value *= 10;
    return value;
}

class Solver {
    int n, quality = 0;
    i64 initial, budget;
    vector<Agent> agents;
    vector<int> gain, risk, topoRank;
    vector<bitset<MAX_N>> reaches;
    vector<int> ratioOrder;
    vector<i64> pairLower;
    mt19937 rng{176291};
    static constexpr int edgeChoices = 20;
    vector<array<int, edgeChoices>> successors, predecessors;
    uint32_t fastState = 0x6ea9c8e5u;
    Clock::time_point start = Clock::now();
    Order best, cheapest;
    double bestValue = -numeric_limits<double>::infinity();
    i64 cheapestCost = numeric_limits<i64>::max();

    uint32_t randomWord() {
        fastState ^= fastState << 13;
        fastState ^= fastState >> 17;
        fastState ^= fastState << 5;
        return fastState;
    }

    int randomIndex(int count) {
        return int((uint64_t(randomWord()) * unsigned(count)) >> 32);
    }

    double elapsed() const {
        return chrono::duration<double>(Clock::now() - start).count();
    }

    double value(const Metrics& m) const {
        // The denominator and constant scale of the official score cancel.
        double logQuality = quality + m.gain > 0
            ? log(double(quality + m.gain))
            : (n == 1 ? 0.0 : -100.0);
        return logQuality - double(m.cost) / budget - 0.000002 * m.risk;
    }

    void remember(const Order& order, const Metrics& m) {
        if (m.cost < cheapestCost) {
            cheapestCost = m.cost;
            cheapest = order;
        }
        if (m.cost > budget) return;
        double score = value(m);
        if (score > bestValue) {
            bestValue = score;
            best = order;
        }
    }

    void addEdge(Metrics& m, int a, int b, int sign = 1) const {
        if (a < 0 || b < 0) return;
        m.gain += sign * gain[a * n + b];
        m.risk += sign * risk[a * n + b];
    }

    Metrics evaluate(const Order& order) const {
        Metrics m;
        i64 context = initial;
        for (int i = 0; i < n; ++i) {
            const Agent& a = agents[order[i]];
            m.cost += a.inputPrice * context + a.outputPrice * a.length;
            context += a.length;
            if (i) addEdge(m, order[i - 1], order[i]);
        }
        return m;
    }

    void prepare() {
        vector<int> degree(n), topo;
        queue<int> ready;
        for (int i = 0; i < n; ++i) {
            degree[i] = int(agents[i].before.size());
            if (!degree[i]) ready.push(i);
        }
        while (!ready.empty()) {
            int a = ready.front();
            ready.pop();
            topoRank[a] = int(topo.size());
            topo.push_back(a);
            for (int b : agents[a].after) {
                agents[b].first = max(agents[b].first, agents[a].first + 1);
                if (--degree[b] == 0) ready.push(b);
            }
        }
        for (auto it = topo.rbegin(); it != topo.rend(); ++it) {
            int a = *it;
            for (int b : agents[a].after) {
                agents[a].last = min(agents[a].last, agents[b].last - 1);
                reaches[a].set(b);
                reaches[a] |= reaches[b];
            }
        }
        ratioOrder.resize(n);
        for (int i = 0; i < n; ++i) ratioOrder[i] = i;
        sort(ratioOrder.begin(), ratioOrder.end(), [&](int a, int b) {
            return agents[a].length * agents[b].inputPrice
                 < agents[b].length * agents[a].inputPrice;
        });
        pairLower.resize(n * n);
        for (int a = 0; a < n; ++a) {
            for (int b = a + 1; b < n; ++b) {
                i64 ab = agents[a].length * agents[b].inputPrice;
                i64 ba = agents[b].length * agents[a].inputPrice;
                i64 lower = min(ab, ba);
                if (reaches[a][b] || agents[a].last <= agents[b].first) lower = ab;
                if (reaches[b][a] || agents[b].last <= agents[a].first) lower = ba;
                pairLower[a * n + b] = pairLower[b * n + a] = lower;
            }
        }
    }

    Order construct(bool earliestDeadline, int mode) {
        vector<int> degree(n), due(n), rank(n), noise(n);
        Order result;
        for (int i = 0; i < n; ++i) {
            degree[i] = int(agents[i].before.size());
            ++due[agents[i].last];
            rank[ratioOrder[i]] = i;
            if (mode) noise[i] = int(rng() % 1001);
        }
        for (int k = 0; k < n; ++k) {
            int cutoff = n - 1;
            int count = 0;
            for (int t = k; t < n; ++t) {
                count += due[t];
                if (count >= t - k + 1) {
                    if (count > t - k + 1) return {};
                    cutoff = t;
                    break;
                }
            }
            int chosen = -1;
            double chosenKey = numeric_limits<double>::infinity();
            for (int a = 0; a < n; ++a) {
                const Agent& item = agents[a];
                if (degree[a] || k < item.first || item.last > cutoff) continue;
                double key = item.last * n + topoRank[a];
                if (!earliestDeadline) {
                    key = double(rank[a]) / n;
                    if (mode % 4 == 1) key += 1.5 * (item.last - k) / n;
                    if (mode % 4 == 2) key += 0.5 * noise[a] / 1000.0;
                    if (mode % 4 == 3 && k) {
                        int edge = result.back() * n + a;
                        key += 0.35 * noise[a] / 1000.0
                             - 0.8 * gain[edge] / 100000.0 + 0.3 * risk[edge] / 1000.0;
                    }
                }
                if (key < chosenKey) {
                    chosenKey = key;
                    chosen = a;
                }
            }
            if (chosen < 0) return {};
            degree[chosen] = -1;
            --due[agents[chosen].last];
            for (int b : agents[chosen].after) --degree[b];
            result.push_back(chosen);
        }
        return result;
    }

    // For a fixed prefix the remaining cost is bounded below by adding the
    // cheapest possible contribution of each unscheduled pair independently.
    bool search(double stop, bool enumerate, bool diversify = false) {
        Order prefix;
        Order choices = ratioOrder;
        if (diversify) {
            for (int first = 0; first < n; first += 8) {
                shuffle(choices.begin() + first, choices.begin() + min(first + 8, n), rng);
            }
        }
        vector<int> degree(n);
        i64 priceSum = 0, outputSum = 0, pairs = 0;
        for (int a = 0; a < n; ++a) {
            const Agent& item = agents[a];
            degree[a] = int(item.before.size());
            priceSum += item.inputPrice;
            outputSum += item.length * item.outputPrice;
            for (int b = 0; b < a; ++b) pairs += pairLower[a * n + b];
        }
        unsigned nodes = 0;
        bool timedOut = false;
        auto visit = [&](auto&& self, i64 context, Metrics m, i64 prices,
                         i64 outputs, i64 lower) -> bool {
            if ((++nodes & 63u) == 1 && elapsed() >= stop) timedOut = true;
            if (timedOut || m.cost + context * prices + outputs + lower > budget) {
                return false;
            }
            int k = int(prefix.size());
            if (k == n) {
                remember(prefix, m);
                return !enumerate;
            }
            for (int a = 0; a < n; ++a) {
                if (degree[a] >= 0 && agents[a].last < k) return false;
            }
            for (int a : choices) {
                const Agent& item = agents[a];
                if (degree[a] != 0 || item.first > k) continue;
                i64 removed = 0;
                for (int b = 0; b < n; ++b) {
                    if (degree[b] >= 0) removed += pairLower[a * n + b];
                }
                Metrics next = m;
                next.cost += item.inputPrice * context + item.length * item.outputPrice;
                if (k) addEdge(next, prefix.back(), a);
                prefix.push_back(a);
                degree[a] = -1;
                for (int b : item.after) --degree[b];
                bool found = self(self, context + item.length, next, prices - item.inputPrice,
                                  outputs - item.length * item.outputPrice, lower - removed);
                if (found || timedOut) return found;
                for (int b : item.after) ++degree[b];
                degree[a] = 0;
                prefix.pop_back();
            }
            return false;
        };
        visit(visit, initial, {}, priceSum, outputSum, pairs);
        return !timedOut;
    }

    bool fits(int a, int p) const {
        return agents[a].first <= p && p <= agents[a].last;
    }

    void improve(Order order, double stop, bool costFirst) {
        if (order.empty() || n < 2) return;
        Metrics m = evaluate(order);
        remember(order, m);
        vector<int> position(n);
        vector<i64> lengths(n + 1), prices(n + 1);
        auto rebuild = [&](int first, int last) {
            for (int k = first; k <= last; ++k) {
                int a = order[k];
                position[a] = k;
                lengths[k + 1] = lengths[k] + agents[a].length;
                prices[k + 1] = prices[k] + agents[a].inputPrice;
            }
        };
        rebuild(0, n - 1);
        auto energy = [&](const Metrics& x) {
            if (costFirst) return -double(x.cost) / budget;
            double over = max(0.0, double(x.cost - budget) / budget);
            return value(x) - 10.0 * over;
        };
        double current = energy(m), begin = elapsed(), temp = 0;
        for (unsigned iteration = 0;; ++iteration) {
            if ((iteration & 511u) == 0) {
                double now = elapsed();
                if (now >= stop || (costFirst && !best.empty())) return;
                double fraction = (now - begin) / max(0.0001, stop - begin);
                temp = (costFirst ? 0.6 : 1.5) / n * exp(-8.0 * fraction);
            }
            int from = int(rng() % n), to = int(rng() % n);
            if ((rng() & 3u) == 0) {
                to = clamp(from + int(rng() % 17) - 8, 0, n - 1);
            }
            if (from == to) continue;
            int lo = min(from, to), hi = max(from, to);
            bool exchange = (rng() & 3u) == 0;
            int a = order[lo], b = order[hi];
            Metrics candidate = m;
            auto at = [&](int p) { return p < 0 || p >= n ? -1 : order[p]; };
            if (exchange) {
                if (!fits(a, hi) || !fits(b, lo) || reaches[a][b]) continue;
                bool legal = true;
                for (int v : agents[a].after) if (position[v] <= hi) legal = false;
                for (int v : agents[b].before) if (position[v] >= lo) legal = false;
                if (!legal) continue;
                i64 middleLength = lengths[hi] - lengths[lo + 1];
                i64 middlePrice = prices[hi] - prices[lo + 1];
                const Agent& x = agents[a];
                const Agent& y = agents[b];
                candidate.cost += (y.length - x.length) * middlePrice
                                + (x.inputPrice - y.inputPrice) * middleLength
                                + y.length * x.inputPrice - x.length * y.inputPrice;
                auto swapped = [&](int p) {
                    if (p == lo) return b;
                    if (p == hi) return a;
                    return at(p);
                };
                int affected[] = {lo - 1, lo, hi - 1, hi};
                for (int j = 0; j < 4; ++j) {
                    if (j && affected[j] == affected[j - 1]) continue;
                    int p = affected[j];
                    addEdge(candidate, at(p), at(p + 1), -1);
                    addEdge(candidate, swapped(p), swapped(p + 1));
                }
            } else {
                a = order[from];
                if (!fits(a, to)) continue;
                bool later = from < to, legal = true;
                if (later) {
                    for (int v : agents[a].after) if (position[v] <= to) legal = false;
                    for (int k = from + 1; legal && k <= to; ++k) legal = fits(order[k], k - 1);
                } else {
                    for (int v : agents[a].before) if (position[v] >= to) legal = false;
                    for (int k = to; legal && k < from; ++k) legal = fits(order[k], k + 1);
                }
                if (!legal) continue;
                int left = later ? from + 1 : to;
                int right = later ? to + 1 : from;
                i64 change = (lengths[right] - lengths[left]) * agents[a].inputPrice
                           - (prices[right] - prices[left]) * agents[a].length;
                candidate.cost += later ? change : -change;
                int prev = at(from - 1), next = at(from + 1);
                int edge = later ? to : to - 1;
                int u = at(edge), v = at(edge + 1);
                addEdge(candidate, prev, a, -1);
                addEdge(candidate, a, next, -1);
                addEdge(candidate, prev, next);
                addEdge(candidate, u, v, -1);
                addEdge(candidate, u, a);
                addEdge(candidate, a, v);
            }
            double proposed = energy(candidate);
            if (proposed < current && candidate.cost >= cheapestCost &&
                (candidate.cost > budget || value(candidate) <= bestValue)) {
                double random = (rng() + 1.0) / (double(mt19937::max()) + 1.0);
                if (random >= exp((proposed - current) / temp)) continue;
            }
            if (exchange) swap(order[lo], order[hi]);
            else if (from < to) rotate(order.begin() + lo, order.begin() + lo + 1, order.begin() + hi + 1);
            else rotate(order.begin() + lo, order.begin() + hi, order.begin() + hi + 1);
            rebuild(lo, hi);
            m = candidate;
            current = proposed;
            remember(order, m);
        }
    }

    void prepareNeighbors() {
        successors.resize(n);
        predecessors.resize(n);
        double gainWeight = 1.0 / max(1.0, quality + 65000.0 * (n - 1));
        for (int a = 0; a < n; ++a) {
            vector<pair<double, int>> out, in;
            for (int b = 0; b < n; ++b) {
                if (a == b) continue;
                if (!reaches[b][a] && agents[a].first < agents[b].last) {
                    int e = a * n + b;
                    out.emplace_back(risk[e] * 0.000002 - gain[e] * gainWeight, b);
                }
                if (!reaches[a][b] && agents[b].first < agents[a].last) {
                    int e = b * n + a;
                    in.emplace_back(risk[e] * 0.000002 - gain[e] * gainWeight, b);
                }
            }
            auto collect = [](auto& list, auto& destination) {
                int count = min(edgeChoices, int(list.size()));
                partial_sort(list.begin(), list.begin() + count, list.end());
                for (int i = 0; i < edgeChoices; ++i) {
                    destination[i] = count ? list[i % count].second : -1;
                }
            };
            collect(out, successors[a]);
            collect(in, predecessors[a]);
        }
    }

    // A choice fixes the order of one agent versus all remaining agents.
    // Charge the extra cost above the independent lower bound for those pairs.
    Order guidedSeed(bool backward, double costScale, double urgency, double jitter,
                     const Order* reservedNext = nullptr, const Order* reservedPrev = nullptr) {
        vector<int> degree(n), release(n), deadline(n), due(n);
        vector<i64> remainingLower(n);
        i64 totalLength = 0, totalPrice = 0;
        for (int a = 0; a < n; ++a) {
            const Agent& item = agents[a];
            degree[a] = int(backward ? item.after.size() : item.before.size());
            release[a] = backward ? n - 1 - item.last : item.first;
            deadline[a] = backward ? n - 1 - item.first : item.last;
            ++due[deadline[a]];
            totalLength += item.length;
            totalPrice += item.inputPrice;
            for (int b = 0; b < n; ++b) remainingLower[a] += pairLower[a * n + b];
        }
        double gainWeight = 1.0 / max(1.0, quality + 66000.0 * (n - 1));
        double costWeight = costScale / double(budget);
        Order order;
        for (int k = 0; k < n; ++k) {
            int cutoff = n - 1, count = 0;
            for (int t = k; t < n; ++t) {
                count += due[t];
                if (count == t - k + 1) { cutoff = t; break; }
                if (count > t - k + 1) return {};
            }
            int chosen = -1;
            double bestKey = -numeric_limits<double>::infinity();
            for (int a = 0; a < n; ++a) {
                if (degree[a] || k < release[a] || deadline[a] > cutoff) continue;
                const Agent& item = agents[a];
                i64 pairCost = backward ? item.inputPrice * (totalLength - item.length)
                                        : item.length * (totalPrice - item.inputPrice);
                double key = -costWeight * double(pairCost - remainingLower[a]);
                key += urgency / (n * sqrt(1.0 + deadline[a] - k));
                if (k) {
                    int prev = order.back();
                    int edge = backward ? a * n + prev : prev * n + a;
                    key += gain[edge] * gainWeight - risk[edge] * 0.000002;
                }
                if (reservedNext) {
                    int expectedBefore = (backward ? *reservedNext : *reservedPrev)[a];
                    int expectedAfter = (backward ? *reservedPrev : *reservedNext)[a];
                    if (expectedBefore >= 0) {
                        if (k && order.back() == expectedBefore) key += 1.25 / n;
                        else if (degree[expectedBefore] >= 0) key -= 0.5 / n;
                    }
                    if (expectedAfter >= 0 && degree[expectedAfter] >= 0) key += 0.18 / n;
                }
                if (jitter) key += jitter * randomIndex(1024) / (1024.0 * n);
                if (key > bestKey) { bestKey = key; chosen = a; }
            }
            if (chosen < 0) return {};
            const Agent& item = agents[chosen];
            degree[chosen] = -1;
            --due[deadline[chosen]];
            for (int b : backward ? item.before : item.after) --degree[b];
            totalLength -= item.length;
            totalPrice -= item.inputPrice;
            for (int b = 0; b < n; ++b) remainingLower[b] -= pairLower[chosen * n + b];
            order.push_back(chosen);
        }
        if (backward) reverse(order.begin(), order.end());
        return order;
    }

    // Reserve strong directed links before constructing the order. Each
    // reservation has at most one incoming and one outgoing link. Scheduling
    // constraints still take priority if a reserved link cannot be used.
    void seedWithLinks() {
        struct Link { int from, to; double weight; };
        vector<Link> links;
        links.reserve(n * edgeChoices);
        for (int attempt = 0; attempt < 8; ++attempt) {
            links.clear();
            double weight = 1.0 / max(1.0, quality + (n - 1) * 66000.0);
            for (int a = 0; a < n; ++a) {
                for (int b : successors[a]) {
                    if (b < 0 || agents[a].last + 1 < agents[b].first) continue;
                    int e = a * n + b;
                    double priority = gain[e] * weight - risk[e] * 0.000002;
                    priority += attempt ? randomIndex(256) * (0.25 / (256.0 * n)) : 0.0;
                    links.push_back({a, b, priority});
                }
            }
            sort(links.begin(), links.end(), [](const Link& a, const Link& b) {
                return a.weight > b.weight;
            });
            Order next(n, -1), prev(n, -1), head(n), tail(n);
            for (int a = 0; a < n; ++a) head[a] = tail[a] = a;
            for (const Link& link : links) {
                int a = link.from, b = link.to;
                if (next[a] >= 0 || prev[b] >= 0 || head[a] == b) continue;
                next[a] = b;
                prev[b] = a;
                head[tail[b]] = head[a];
                tail[head[a]] = tail[b];
            }
            Order order = guidedSeed(attempt % 2 != 0, attempt < 4 ? 1.0 : 3.5,
                                     attempt < 4 ? 0.18 : 0.85, 0.06, &next, &prev);
            if (!order.empty()) remember(order, evaluate(order));
        }
    }

    // Exchange two blocks, optionally leaving a middle block between them.
    // Every edge inside a block survives, including its direction.
    void exchangeSearch(Order order, double stop, double heat, double penalty) {
        Metrics metrics = evaluate(order);
        remember(order, metrics);
        vector<int> position(n);
        vector<i64> lengths(n + 1), prices(n + 1);
        auto rebuild = [&](int startAt, int endAt) {
            for (int k = startAt; k < endAt; ++k) {
                int a = order[k];
                position[a] = k;
                lengths[k + 1] = lengths[k] + agents[a].length;
                prices[k + 1] = prices[k] + agents[a].inputPrice;
            }
        };
        rebuild(0, n);
        auto energy = [&](const Metrics& m) {
            return value(m) - penalty * max(0.0, double(m.cost - budget) / budget);
        };
        double current = energy(metrics), begin = elapsed(), temperature = 0;
        for (unsigned iteration = 0;; ++iteration) {
            if ((iteration & 1023u) == 0) {
                double now = elapsed();
                if (now >= stop) return;
                temperature = heat / n * exp(-6.5 * (now - begin) / max(0.0001, stop - begin));
            }
            // A=[lo,left), middle=[left,right), B=[right,hi).
            int lo, left, right, hi;
            int mode = randomIndex(18);
            if (mode < 8) {
                int anchor = randomIndex(n);
                int other = mode < 4
                    ? successors[order[anchor]][randomIndex(edgeChoices)]
                    : predecessors[order[anchor]][randomIndex(edgeChoices)];
                if (other < 0) continue;
                int a = mode < 4 ? anchor : position[other];
                int b = mode < 4 ? position[other] : anchor;
                if (a + 1 == b) continue;
                int size = randomIndex(4) == 0 ? 1 + randomIndex(6) : 1;
                if (mode < 4) {
                    // Move a block starting with b immediately after a.
                    if (a < b) { lo = a + 1; left = right = b; hi = min(n, b + size); }
                    else { lo = b; left = right = min(a, b + size); hi = a + 1; }
                } else {
                    // Move a block ending with a immediately before b.
                    if (a < b) { lo = max(0, a + 1 - size); left = right = a + 1; hi = b; }
                    else { lo = b; left = right = max(b + 1, a + 1 - size); hi = a + 1; }
                }
            } else {
                int a = randomIndex(n), b = randomIndex(n);
                if (mode < 11) b = clamp(a + randomIndex(25) - 12, 0, n - 1);
                if (a == b) continue;
                lo = min(a, b);
                hi = max(a, b) + 1;
                int span = hi - lo;
                if (mode >= 13 && mode <= 16) {
                    int size = mode == 13 ? 1 : 1 + randomIndex(mode == 16 ? 18 : 5);
                    size = min(span / 2, size);
                    left = lo + size;
                    right = hi - size;
                } else {
                    int cap = mode == 17 ? span - 1 : (mode == 12 ? 10 : 3);
                    int size = 1 + randomIndex(min(span - 1, cap));
                    left = right = a < b ? lo + size : hi - size;
                }
            }
            int sizeA = left - lo, sizeB = hi - right;
            int sizeM = right - left;
            int shiftA = sizeM + sizeB, shiftB = -(sizeA + sizeM);
            bool legal = true;
            if (sizeM == 0) {
                // Only precedence edges between the two exchanged blocks can fail.
                if (sizeA <= sizeB) {
                    for (int k = lo; legal && k < left; ++k) {
                        for (int b : agents[order[k]].after) {
                            if (position[b] >= right && position[b] < hi) { legal = false; break; }
                        }
                    }
                } else {
                    for (int k = right; legal && k < hi; ++k) {
                        for (int a : agents[order[k]].before) {
                            if (position[a] >= lo && position[a] < left) { legal = false; break; }
                        }
                    }
                }
            } else {
                // With equal block lengths the middle block stays in place.
                for (int k = lo; legal && k < left; ++k) {
                    for (int b : agents[order[k]].after) {
                        if (position[b] >= left && position[b] < hi) { legal = false; break; }
                    }
                }
                for (int k = right; legal && k < hi; ++k) {
                    for (int a : agents[order[k]].before) {
                        if (position[a] >= left && position[a] < right) { legal = false; break; }
                    }
                }
            }
            if (sizeA <= sizeB) {
                for (int k = lo; legal && k < left; ++k) legal = fits(order[k], k + shiftA);
                for (int k = right; legal && k < hi; ++k) legal = fits(order[k], k + shiftB);
            } else {
                for (int k = right; legal && k < hi; ++k) legal = fits(order[k], k + shiftB);
                for (int k = lo; legal && k < left; ++k) legal = fits(order[k], k + shiftA);
            }
            if (!legal) continue;

            auto pairChange = [&](int a, int b, int c, int d) {
                return (lengths[d] - lengths[c]) * (prices[b] - prices[a])
                     - (lengths[b] - lengths[a]) * (prices[d] - prices[c]);
            };
            Metrics next = metrics;
            next.cost += pairChange(lo, left, right, hi);
            if (sizeM) {
                next.cost += pairChange(lo, left, left, right) + pairChange(left, right, right, hi);
            }
            int prev = lo > 0 ? order[lo - 1] : -1;
            int following = hi < n ? order[hi] : -1;
            addEdge(next, prev, order[lo], -1);
            addEdge(next, order[hi - 1], following, -1);
            addEdge(next, prev, order[right]);
            addEdge(next, order[left - 1], following);
            if (sizeM) {
                addEdge(next, order[left - 1], order[left], -1);
                addEdge(next, order[right - 1], order[right], -1);
                addEdge(next, order[hi - 1], order[left]);
                addEdge(next, order[right - 1], order[lo]);
            } else {
                addEdge(next, order[left - 1], order[right], -1);
                addEdge(next, order[hi - 1], order[lo]);
            }
            double nextEnergy = energy(next);
            if (nextEnergy < current &&
                (next.cost > budget || value(next) <= bestValue)) {
                double uniform = (randomWord() + 1.0) * (1.0 / 4294967296.0);
                if (uniform >= exp((nextEnergy - current) / temperature)) continue;
            }
            if (sizeM) {
                for (int k = 0; k < sizeA; ++k) swap(order[lo + k], order[right + k]);
            } else {
                rotate(order.begin() + lo, order.begin() + left, order.begin() + hi);
            }
            rebuild(lo, hi);
            metrics = next;
            current = nextEnergy;
            remember(order, metrics);
        }
    }

    // Reassign a small set of slots with subset DP. For a fixed subset already
    // placed, the next agent sees the same token count regardless of their order.
    void optimizeSections(double stop) {
        constexpr int maxWidth = 11;
        vector<double> dp((1 << maxWidth) * maxWidth);
        vector<signed char> parent(dp.size());
        vector<i64> sectionLengths(1 << maxWidth);
        vector<int> counts(1 << maxWidth), lowBit(1 << maxWidth);
        for (int mask = 1; mask < (1 << maxWidth); ++mask) {
            counts[mask] = counts[mask & (mask - 1)] + 1;
            lowBit[mask] = (mask & 1) ? 0 : lowBit[mask >> 1] + 1;
        }
        for (int attempt = 0; elapsed() < stop; ++attempt) {
            int width = min(n, 7 + randomIndex(maxWidth - 6));
            Order order = best;
            Metrics base = evaluate(order);
            double gainWeight = 1.0 / max(1, quality + base.gain);
            double costWeight = 1.0 / double(budget);
            if (base.cost > budget - budget / 30 && attempt % 3 == 1) costWeight *= 2.5;
            int required[maxWidth]{}, fitsAt[maxWidth]{};
            double transitions[maxWidth][maxWidth]{}, placement[maxWidth][maxWidth]{}, price[maxWidth]{};
            int full = (1 << width) - 1;
            auto edgeWeight = [&](int a, int b) {
                if (a < 0 || b < 0) return 0.0;
                int e = a * n + b;
                return gain[e] * gainWeight - risk[e] * 0.000002;
            };
            int nodes[maxWidth], position[MAX_N];
            bool moving[MAX_N]{};
            i64 fixedLengths[MAX_N + 1]{}, fixedPrices[MAX_N + 1]{};
            for (int k = 0; k < n; ++k) position[order[k]] = k;
            int selected[maxWidth], picked = 0;
            if (attempt % 4 < 2) {
                // Choose slots flanking weak joins and slots holding useful replacements.
                int anchor = randomIndex(n - 1);
                for (int trial = 0; trial < 6; ++trial) {
                    int k = randomIndex(n - 1);
                    if (edgeWeight(order[k], order[k + 1]) < edgeWeight(order[anchor], order[anchor + 1])) {
                        anchor = k;
                    }
                }
                bool chosen[MAX_N]{};
                auto select = [&](int k) {
                    if (k >= 0 && k < n && picked < width && !chosen[k]) {
                        chosen[k] = true;
                        selected[picked++] = k;
                    }
                };
                select(anchor);
                select(anchor + 1);
                for (int trial = 0; trial < 28 && picked < width - 2; ++trial) {
                    int rank = randomIndex(edgeChoices);
                    bool outgoing = trial % 2 == 0;
                    int a = outgoing ? successors[order[anchor]][rank]
                                     : predecessors[order[anchor + 1]][rank];
                    if (a < 0) continue;
                    int original = position[a], replace = anchor + outgoing;
                    if (!fits(a, replace) || !fits(order[replace], original)) continue;
                    select(original);
                    if (trial % 5 == 0) select(original + (outgoing ? 1 : -1));
                }
                for (int radius = 1; picked < width && radius < n; ++radius) {
                    select(anchor - radius);
                    select(anchor + 1 + radius);
                }
                sort(selected, selected + picked);
            } else {
                int span = attempt % 4 == 2 ? min(n, width + 4 + randomIndex(38)) : width;
                int lo = randomIndex(n - span + 1);
                for (int k = lo; picked < width; ++k) {
                    if (randomIndex(lo + span - k) < width - picked) selected[picked++] = k;
                }
            }
            for (int k = 0; k < width; ++k) {
                nodes[k] = order[selected[k]];
                moving[nodes[k]] = true;
            }
            for (int k = 0; k < n; ++k) {
                int a = order[k];
                fixedLengths[k + 1] = fixedLengths[k] + (moving[a] ? 0 : agents[a].length);
                fixedPrices[k + 1] = fixedPrices[k] + (moving[a] ? 0 : agents[a].inputPrice);
            }
            bool consecutive[maxWidth]{};
            for (int k = 1; k < width; ++k) consecutive[k] = selected[k] == selected[k - 1] + 1;
            for (int i = 0; i < width; ++i) {
                int a = nodes[i];
                price[i] = double(agents[a].inputPrice) * costWeight;
                int first = agents[a].first, last = agents[a].last;
                for (int b : agents[a].before) if (!moving[b]) first = max(first, position[b] + 1);
                for (int b : agents[a].after) if (!moving[b]) last = min(last, position[b] - 1);
                for (int j = 0; j < width; ++j) {
                    int b = nodes[j], slot = selected[j];
                    if (reaches[b][a]) required[i] |= 1 << j;
                    if (first <= slot && slot <= last) fitsAt[j] |= 1 << i;
                    transitions[i][j] = edgeWeight(a, b);
                    i64 fixedCost = fixedLengths[slot] * agents[a].inputPrice
                                  + (fixedPrices[n] - fixedPrices[slot + 1]) * agents[a].length;
                    double score = -double(fixedCost) * costWeight;
                    if (slot > 0 && !consecutive[j]) score += edgeWeight(order[slot - 1], a);
                    if (slot + 1 < n && (j + 1 == width || !consecutive[j + 1])) {
                        score += edgeWeight(a, order[slot + 1]);
                    }
                    placement[j][i] = score;
                }
            }
            auto slots = [&](int mask) {
                int available = fitsAt[counts[mask]] & (full ^ mask);
                int candidates = 0;
                for (; available; available &= available - 1) {
                    int j = lowBit[available];
                    if ((required[j] & mask) == required[j]) candidates |= 1 << j;
                }
                return candidates;
            };
            constexpr double unseen = -1e100;
            fill(dp.begin(), dp.begin() + (full + 1) * width, unseen);
            for (int mask = slots(0); mask; mask &= mask - 1) {
                int j = lowBit[mask];
                dp[(1 << j) * width + j] = placement[0][j];
            }
            sectionLengths[0] = 0;
            for (int mask = 1; mask < full; ++mask) {
                sectionLengths[mask] = sectionLengths[mask & (mask - 1)]
                                     + agents[nodes[lowBit[mask]]].length;
                int available = slots(mask);
                if (!available) continue;
                int slot = counts[mask];
                for (int remaining = available; remaining; remaining &= remaining - 1) {
                    int j = lowBit[remaining];
                    double inputCost = double(sectionLengths[mask]) * price[j];
                    double bestTransition = unseen;
                    int previous = -1;
                    for (int ends = mask; ends; ends &= ends - 1) {
                        int i = lowBit[ends];
                        double from = dp[mask * width + i];
                        if (from == unseen) continue;
                        double score = from + (consecutive[slot] ? transitions[i][j] : 0.0);
                        if (score > bestTransition) { bestTransition = score; previous = i; }
                    }
                    if (previous < 0) continue;
                    int next = (mask | (1 << j)) * width + j;
                    dp[next] = bestTransition + placement[slot][j] - inputCost;
                    parent[next] = static_cast<signed char>(previous);
                }
            }
            // Try every ending against the full nonlinear score and budget.
            for (int last = 0; last < width; ++last) {
                if (dp[full * width + last] == unseen) continue;
                int mask = full, j = last;
                for (int k = width - 1; k >= 0; --k) {
                    order[selected[k]] = nodes[j];
                    if (k == 0) break;
                    int before = parent[mask * width + j];
                    mask ^= 1 << j;
                    j = before;
                }
                remember(order, evaluate(order));
            }
        }
    }

    // Find the best merge of two subsequences of the incumbent. At (i,j),
    // the chosen agents and their total output length are fixed. The last
    // subsequence identifies the only extra state needed for adjacency.
    void mergeSearch(double stop, const vector<Order>& seeds) {
        struct MergeState {
            double score[2];
            signed char previous[2];
        };
        constexpr double unreachable = -1e100;
        vector<MergeState> table;
        for (int attempt = 0; elapsed() < stop; ++attempt) {
            int width = min(n, 12 + randomIndex(attempt % 5 == 0 ? 140 : 52));
            int lo = randomIndex(n - width + 1);
            Order order = best;
            Metrics base = evaluate(order);
            int left = lo > 0 ? order[lo - 1] : -1;
            int right = lo + width < n ? order[lo + width] : -1;
            Order lanes[2];
            int lane[MAX_N], index[MAX_N];
            fill(lane, lane + n, -1);
            int mode = attempt % 7;
            int stride = 2 + randomIndex(6);
            int split = 1 + randomIndex(width - 1);
            for (int k = 0; k < width; ++k) {
                int which = 0;
                switch (mode) {
                    case 0: which = k >= split; break;
                    case 1: which = randomIndex(2); break;
                    case 2: which = (k / stride) % 2; break;
                    case 3: which = randomIndex(5) == 0; break;
                    case 5: which = agents[order[lo + k]].length > agents[order[lo + k]].inputPrice; break;
                    default: which = k % 2; break;
                }
                int a = order[lo + k];
                lane[a] = which;
                index[a] = int(lanes[which].size());
                lanes[which].push_back(a);
            }
            if (lanes[0].empty() || lanes[1].empty()) continue;
            if (mode == 6 && !seeds.empty()) {
                int replace = randomIndex(2);
                const auto& donor = seeds[randomIndex(min(6, int(seeds.size())))];
                lanes[replace].clear();
                for (int a : donor) {
                    if (lane[a] != replace) continue;
                    index[a] = int(lanes[replace].size());
                    lanes[replace].push_back(a);
                }
            }
            int aCount = int(lanes[0].size()), bCount = int(lanes[1].size());
            vector<i64> length[2];
            vector<int> need[2], limit[2];
            for (int side = 0; side < 2; ++side) {
                int size = int(lanes[side].size());
                length[side].resize(size + 1);
                need[side].resize(size);
                limit[side].assign(size, int(lanes[1 - side].size()));
                for (int k = 0; k < size; ++k) {
                    int a = lanes[side][k];
                    length[side][k + 1] = length[side][k] + agents[a].length;
                    for (int b : agents[a].before) {
                        if (lane[b] == 1 - side) need[side][k] = max(need[side][k], index[b] + 1);
                    }
                    for (int b : agents[a].after) {
                        if (lane[b] == 1 - side) limit[side][k] = min(limit[side][k], index[b]);
                    }
                }
            }
            double gainWeight = 1.0 / max(1, quality + base.gain);
            double costWeight = 1.0 / double(budget);
            if (base.cost > budget - budget / 25 && attempt % 3 == 1) costWeight *= 3.0;
            if (attempt % 6 == 2) costWeight *= 0.6;
            auto edge = [&](int a, int b) {
                if (a < 0 || b < 0) return 0.0;
                int id = a * n + b;
                return gain[id] * gainWeight - risk[id] * 0.000002;
            };
            int row = bCount + 1;
            table.assign((aCount + 1) * row, {{unreachable, unreachable}, {-1, -1}});
            table[0].score[0] = 0.0;
            for (int i = 0; i <= aCount; ++i) {
                for (int j = 0; j <= bCount; ++j) {
                    int cell = i * row + j;
                    const auto current = table[cell];
                    if (current.score[0] == unreachable && current.score[1] == unreachable) continue;
                    int pos = lo + i + j;
                    int taken[2] = {i, j};
                    i64 prefix = length[0][i] + length[1][j];
                    for (int side = 0; side < 2; ++side) {
                        int k = taken[side], other = taken[1 - side];
                        if (k == int(lanes[side].size()) || other < need[side][k] ||
                            other > limit[side][k]) continue;
                        int a = lanes[side][k];
                        if (!fits(a, pos)) continue;
                        int destination = cell + (side == 0 ? row : 1);
                        double cost = double(prefix * agents[a].inputPrice) * costWeight;
                        for (int from = 0; from < 2; ++from) {
                            if (current.score[from] == unreachable) continue;
                            int prev = taken[from] ? lanes[from][taken[from] - 1] : left;
                            double proposal = current.score[from] + edge(prev, a) - cost;
                            if (proposal > table[destination].score[side]) {
                                table[destination].score[side] = proposal;
                                table[destination].previous[side] = static_cast<signed char>(from);
                            }
                        }
                    }
                }
            }
            int end = aCount * row + bCount;
            int preferred = table[end].score[0] + edge(lanes[0].back(), right) >=
                            table[end].score[1] + edge(lanes[1].back(), right) ? 0 : 1;
            for (int pass = 0; pass < 2; ++pass) {
                int side = preferred ^ pass;
                if (table[end].score[side] == unreachable) continue;
                int taken[2] = {aCount, bCount};
                int cell = end;
                for (int k = lo + width - 1; k >= lo; --k) {
                    order[k] = lanes[side][--taken[side]];
                    int previous = table[cell].previous[side];
                    cell -= side == 0 ? row : 1;
                    side = previous;
                }
                remember(order, evaluate(order));
            }
        }
    }

    // Cut an incumbent at weak joins and optimize how the intact runs reconnect.
    // Each subset fixes both the next slot and the token prefix, so the DP only
    // needs its final block to price the next transition.
    void reconnectSearch(double stop) {
        constexpr int maxBlocks = 11;
        constexpr double unreachable = -1e100;
        vector<double> dp((1 << maxBlocks) * maxBlocks);
        vector<signed char> parent(dp.size());
        array<int, 1 << maxBlocks> lowBit{}, slots{};
        array<i64, 1 << maxBlocks> lengths{};
        for (int mask = 1; mask < (1 << maxBlocks); ++mask) {
            lowBit[mask] = (mask & 1) ? 0 : lowBit[mask >> 1] + 1;
        }
        struct Run {
            int begin, end, earliest, latest, required = 0;
            i64 length = 0, price = 0;
        };
        for (int attempt = 0; elapsed() < stop; ++attempt) {
            int width = min(n, 12 + randomIndex(42));
            if (attempt % 6 == 1) width = min(n, 45 + randomIndex(135));
            if (attempt % 12 == 11) width = n;
            int lo = randomIndex(n - width + 1), hi = lo + width;
            int count = min(width, 6 + randomIndex(maxBlocks - 5));
            Order order = best;
            Metrics original = evaluate(order);
            double gainWeight = 1.0 / max(1, quality + original.gain);
            double costWeight = 1.0 / double(budget);
            if (attempt % 4 == 3 && original.cost > budget - budget / 15) costWeight *= 2.8;
            if (attempt % 7 == 5) costWeight *= 0.55;
            auto edge = [&](int a, int b) {
                if (a < 0 || b < 0) return 0.0;
                int link = a * n + b;
                return gain[link] * gainWeight - risk[link] * 0.000002;
            };
            vector<pair<double, int>> ranked;
            for (int k = lo + 1; k < hi; ++k) {
                double priority = edge(order[k - 1], order[k]);
                priority += (attempt % 3 == 0 ? 1.05 : 0.29) * randomIndex(256) / (256.0 * n);
                ranked.emplace_back(priority, k);
            }
            partial_sort(ranked.begin(), ranked.begin() + (count - 1), ranked.end());
            int cuts[maxBlocks + 1];
            cuts[0] = lo;
            cuts[count] = hi;
            for (int i = 1; i < count; ++i) cuts[i] = ranked[i - 1].second;
            sort(cuts + 1, cuts + count);
            Run run[maxBlocks];
            int blockOf[MAX_N];
            fill(blockOf, blockOf + n, -1);
            int flexible = 0;
            for (int b = 0; b < count; ++b) {
                run[b] = {cuts[b], cuts[b + 1], lo, hi - (cuts[b + 1] - cuts[b])};
                for (int k = run[b].begin; k < run[b].end; ++k) {
                    int a = order[k], offset = k - run[b].begin;
                    blockOf[a] = b;
                    run[b].earliest = max(run[b].earliest, agents[a].first - offset);
                    run[b].latest = min(run[b].latest, agents[a].last - offset);
                    run[b].length += agents[a].length;
                    run[b].price += agents[a].inputPrice;
                }
                flexible += run[b].earliest < run[b].latest;
            }
            if (flexible < 2) continue;
            for (int k = lo; k < hi; ++k) {
                int a = order[k], b = blockOf[a];
                for (int p : agents[a].before) {
                    int pred = blockOf[p];
                    if (pred >= 0 && pred != b) run[b].required |= 1 << pred;
                }
            }
            double joins[maxBlocks][maxBlocks];
            for (int a = 0; a < count; ++a) {
                for (int b = 0; b < count; ++b) {
                    joins[a][b] = edge(order[run[a].end - 1], order[run[b].begin]);
                }
            }
            int full = (1 << count) - 1;
            fill(dp.begin(), dp.begin() + (full + 1) * count, unreachable);
            int left = lo > 0 ? order[lo - 1] : -1;
            for (int mask = 0; mask < full; ++mask) {
                if (mask) {
                    int b = lowBit[mask], rest = mask & (mask - 1);
                    slots[mask] = slots[rest] + run[b].end - run[b].begin;
                    lengths[mask] = lengths[rest] + run[b].length;
                }
                int pos = lo + slots[mask];
                for (int available = full ^ mask; available; available &= available - 1) {
                    int b = lowBit[available];
                    if (run[b].earliest > pos || pos > run[b].latest ||
                        (run[b].required & mask) != run[b].required) continue;
                    int destination = (mask | (1 << b)) * count + b;
                    if (!mask) {
                        dp[destination] = edge(left, order[run[b].begin]);
                        continue;
                    }
                    double bestTransition = unreachable;
                    int previous = -1;
                    for (int ends = mask; ends; ends &= ends - 1) {
                        int a = lowBit[ends];
                        double score = dp[mask * count + a] + joins[a][b];
                        if (score > bestTransition) { bestTransition = score; previous = a; }
                    }
                    if (previous < 0) continue;
                    dp[destination] = bestTransition - double(lengths[mask] * run[b].price) * costWeight;
                    parent[destination] = static_cast<signed char>(previous);
                }
            }
            Order candidate = order;
            for (int last = 0; last < count; ++last) {
                if (dp[full * count + last] == unreachable) continue;
                int mask = full, b = last, write = hi;
                while (mask) {
                    for (int k = run[b].end; k > run[b].begin; --k) candidate[--write] = order[k - 1];
                    int previousMask = mask ^ (1 << b);
                    if (!previousMask) break;
                    b = parent[mask * count + b];
                    mask = previousMask;
                }
                remember(candidate, evaluate(candidate));
            }
        }
    }

public:
    bool read() {
        if (!(cin >> n >> initial >> budget)) return false;
        agents.resize(n);
        topoRank.resize(n);
        reaches.resize(n);
        for (auto& a : agents) {
            quality += readDecimal();
            cin >> a.length >> a.inputPrice >> a.outputPrice;
        }
        gain.resize(n * n);
        risk.resize(n * n);
        for (int& x : gain) x = readDecimal();
        for (int& x : risk) x = readDecimal();
        int m;
        cin >> m;
        while (m--) {
            int a, b;
            cin >> a >> b;
            --a;
            --b;
            agents[a].after.push_back(b);
            agents[b].before.push_back(a);
        }
        for (auto& a : agents) {
            cin >> a.first >> a.last;
            --a.first;
            --a.last;
        }
        return true;
    }

    Order solve() {
        constexpr double deadline = 4.47;
        prepare();
        if (n <= 9 && search(0.35, true)) return best;
        vector<Order> seeds;
        for (int mode = -1; mode < 28; ++mode) {
            Order order = construct(mode < 0, max(mode, 0));
            if (order.empty()) continue;
            Metrics m = evaluate(order);
            remember(order, m);
            if (find(seeds.begin(), seeds.end(), order) == seeds.end()) seeds.push_back(order);
        }
        if (!best.empty()) {
            bool fixed = true, chain = true;
            for (int k = 0; k < n; ++k) {
                const Agent& a = agents[best[k]];
                fixed = fixed && a.first == a.last;
                if (k) chain = chain && reaches[best[k - 1]][best[k]];
            }
            if (fixed || chain) return best;
        }
        for (int trial = 0; trial < 22; ++trial) {
            static constexpr double costs[] = {0.35, 1.0, 2.5, 6.0, 22.0};
            Order order = guidedSeed(trial % 2 != 0, costs[(trial / 2) % 5],
                                     trial < 10 ? 0.22 : 1.4, trial < 10 ? 0.0 : 0.22);
            if (order.empty()) continue;
            Metrics m = evaluate(order);
            remember(order, m);
            if (find(seeds.begin(), seeds.end(), order) == seeds.end()) seeds.push_back(order);
        }
        auto seedValue = [&](const Order& order) {
            Metrics m = evaluate(order);
            return value(m) - 10.0 * max(0.0, double(m.cost - budget) / budget);
        };
        sort(seeds.begin(), seeds.end(), [&](const Order& a, const Order& b) {
            return seedValue(a) > seedValue(b);
        });
        if (best.empty()) {
            double stop = min(1.0, elapsed() + 0.7);
            search(stop, false);
        }
        prepareNeighbors();
        seedWithLinks();
        for (int round = 0; elapsed() < deadline; ++round) {
            if (cheapest.empty()) break;
            if (best.empty() && round % 5 == 4) {
                search(min(deadline, elapsed() + 0.12), false, true);
            }
            bool costFirst = best.empty();
            Order order = best.empty() ? cheapest : best;
            if (round % 5 == 0 && round && !seeds.empty()) order = seeds[randomIndex(min(7, int(seeds.size())))];
            if (costFirst) {
                improve(order, min(deadline, elapsed() + 0.24), round % 3 != 2);
            } else if (round % 3 == 1) {
                mergeSearch(min(deadline, elapsed() + 0.095), seeds);
                optimizeSections(min(deadline, elapsed() + 0.05));
                reconnectSearch(min(deadline, elapsed() + 0.105));
            } else {
                double heat = round == 0 ? 0.55 : (round % 5 == 0 ? 0.9 : 0.21);
                exchangeSearch(order, min(deadline, elapsed() + 0.31), heat, 10.0);
            }
        }
        return best.empty() ? cheapest : best;
    }
};

int main() {
    ios::sync_with_stdio(false);
    cin.tie(nullptr);
    Solver solver;
    if (!solver.read()) return 0;
    Order answer = solver.solve();
    for (int i = 0; i < int(answer.size()); ++i) {
        if (i) cout << ' ';
        cout << answer[i] + 1;
    }
    cout << '\n';
}
