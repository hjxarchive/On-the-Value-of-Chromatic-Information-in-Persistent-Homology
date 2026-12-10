#pragma once
// Behavioral port of dbhaskar92/Coculture-ABM-Model, commit 637d0c82.
// Preserves its ghost-neighbor algorithm, including corner omissions.
// This is deliberately NOT a minimum-image-force implementation.
#include <algorithm>
#include <cmath>
#include <cstdint>
#include <fstream>
#include <limits>
#include <random>
#include <stdexcept>
#include <string>
#include <vector>

namespace bhaskar {
constexpr double pi = 3.141592653589793238462643383279502884;
// Cartesian position, polarity or force in the two-dimensional simulation.
struct Vector2 {
    double x = 0, y = 0;
};
// Euclidean magnitude, preserving the upstream hypot evaluation.
inline double norm(Vector2 v) {
    return std::hypot(v.x, v.y);
}
// Per-cell coordinates, polarities, polarity timers and biological types.
struct SimulationState {
    std::vector<Vector2> positions, polarities;
    std::vector<int> polarity_timers, cell_types;
};
// Fixed model parameters; rr/rg/gg refer to red-red/red-green/green-green adhesion.
struct SimulationConfig {
    double box_half_width = 10, interaction_cutoff = 1.5, time_step = .02,
           polarity_magnitude = .005, attraction_length = 14, repulsion_length = .5;
    double adhesion_rr = .01, adhesion_rg = .01, adhesion_gg = .01, neighbor_skin = .5;
    int polarity_duration = 2500;
    // Select the pair adhesion coefficient from the two cell types.
    double adhesion(int a, int b) const {
        return a == 1 && b == 1 ? adhesion_rr : (a == 2 && b == 2 ? adhesion_gg : adhesion_rg);
    }
};
// MT19937 draws, optionally replaced by a recorded uniform tape for comparisons.
class RandomGenerator {
    std::mt19937 generator;
    std::ifstream uniform_stream;

  public:
    uint64_t draw_count = 0;
    // Initialize the generator or open the supplied deterministic draw tape.
    explicit RandomGenerator(uint32_t seed, const std::string &path = "")
        : generator(seed == 0 ? 5489U : seed) {
        if (!path.empty()) {
            uniform_stream.open(path);
            if (!uniform_stream)
                throw std::runtime_error("Cannot open uniform tape");
        }
    }
    // Consume exactly one uniform draw from the selected source.
    double uniform() {
        ++draw_count;
        if (uniform_stream.is_open()) {
            double x;
            if (!(uniform_stream >> x) || !std::isfinite(x) || x < 0 || x >= 1)
                throw std::runtime_error("Uniform tape exhausted or invalid");
            return x;
        }
        // MT19937, standard 53-bit uniform conversion. The same numeric seed
        // alone is NOT a promise of bit-identical MATLAB execution.
        uint32_t a = generator() >> 5, b = generator() >> 6;
        return (double(a) * 67108864.0 + double(b)) / 9007199254740992.0;
    }
    // Sample an isotropic polarity direction at the requested magnitude.
    Vector2 sample_direction(double magnitude) {
        const double theta = 2 * pi * uniform();
        return {magnitude * std::cos(theta), magnitude * std::sin(theta)};
    }
};
// Initialize separated cells and consume random draws in the upstream order.
inline SimulationState initialize_state(int n, const SimulationConfig &config, RandomGenerator &rng,
                                        uint64_t max_attempts) {
    SimulationState state;
    uint64_t attempts = 0;
    while (int(state.positions.size()) < n) {
        // A watchdog aborts; it NEVER relaxes minimum separation or changes seed.
        if (max_attempts && attempts++ >= max_attempts)
            throw std::runtime_error("Strict initialization exceeded attempt limit at " +
                                     std::to_string(state.positions.size()) + "/" +
                                     std::to_string(n) + " cells");
        const double placement_limit = config.box_half_width - 1.6;
        Vector2 v{-placement_limit + 2 * placement_limit * rng.uniform(),
                  -placement_limit + 2 * placement_limit * rng.uniform()};
        bool separated = true;
        for (Vector2 u : state.positions)
            if (norm({u.x - v.x, u.y - v.y}) < 1) {
                separated = false;
                break;
            }
        if (separated)
            state.positions.push_back(v);
    }
    for (int j = 0; j < n; ++j)
        state.polarities.push_back(rng.sample_direction(config.polarity_magnitude));
    for (int j = 0; j < n; ++j)
        state.polarity_timers.push_back(int(std::floor(2001 * rng.uniform())));
    // The upstream draws the inactive mitosis timers before cell types.
    for (int j = 0; j < n; ++j)
        (void)rng.uniform();
    for (int j = 0; j < n; ++j)
        state.cell_types.push_back(rng.uniform() < .4 ? 1 : 2);
    return state;
}
// Construct the upstream ghost image near the lower boundaries, including its corner rule.
inline bool compute_ghost_position(Vector2 positions, const SimulationConfig &config,
                                   Vector2 &output) {
    double x = 0, y = 0;
    if (positions.x + config.box_half_width < config.interaction_cutoff)
        x = positions.x + config.box_half_width + config.box_half_width;
    if (positions.y + config.box_half_width < config.interaction_cutoff)
        y = positions.y + config.box_half_width + config.box_half_width;
    if (x == 0 && y == 0)
        return false;
    if (x > 0 && y == 0)
        y = positions.y;
    else if (x == 0 && y > 0)
        x = positions.x;
    output = {x, y};
    return true;
}
// Evaluate the attraction/repulsion force along a pair displacement.
inline Vector2 compute_pair_force(Vector2 displacement, double distance, double adhesion_strength,
                                  const SimulationConfig &config) {
    if (distance == 0)
        throw std::runtime_error("Coincident cells: upstream force undefined");
    const double force = (adhesion_strength / config.attraction_length) *
                             std::exp(-distance / config.attraction_length) -
                         (.25 * adhesion_strength / config.repulsion_length) *
                             std::exp(-distance / config.repulsion_length);
    return {force * (displacement.x / distance), force * (displacement.y / distance)};
}
// Accumulate a vector without changing the order of force additions.
inline void add_in_place(Vector2 &a, Vector2 b) {
    a.x += b.x;
    a.y += b.y;
}

// All candidate indices are ascending. Direct terms precede ghost terms;
// ghost terms are accumulated in upstream (p,k), forward/reverse order.
inline void compute_velocities(const SimulationState &state, const SimulationConfig &config,
                               const std::vector<std::vector<int>> &candidates,
                               std::vector<Vector2> &output,
                               std::vector<Vector2> *direct_cache = nullptr) {
    const int n = int(state.positions.size());
    output.assign(n, {});
    for (int j = 0; j < n; ++j)
        for (int k : candidates[j]) {
            Vector2 displacement{state.positions[k].x - state.positions[j].x,
                                 state.positions[k].y - state.positions[j].y};
            // Cheap bound only eliminates values certainly outside the cutoff.
            if (std::abs(displacement.x) >= config.interaction_cutoff ||
                std::abs(displacement.y) >= config.interaction_cutoff)
                continue;
            double distance = norm(displacement);
            if (distance < config.interaction_cutoff) {
                Vector2 force;
                if (direct_cache && k < j)
                    force = (*direct_cache)[size_t(j) * n + k];
                else {
                    force = compute_pair_force(
                        displacement, distance,
                        config.adhesion(state.cell_types[j], state.cell_types[k]), config);
                    if (direct_cache)
                        (*direct_cache)[size_t(k) * n + j] = {-force.x, -force.y};
                }
                add_in_place(output[j], force);
            }
        }
    for (int j = 0; j < n; ++j) {
        Vector2 ghost_position;
        if (!compute_ghost_position(state.positions[j], config, ghost_position))
            continue;
        for (int k : candidates[j]) {
            Vector2 displacement{state.positions[k].x - ghost_position.x,
                                 state.positions[k].y - ghost_position.y};
            if (std::abs(displacement.x) >= config.interaction_cutoff ||
                std::abs(displacement.y) >= config.interaction_cutoff)
                continue;
            double distance = norm(displacement);
            if (distance < config.interaction_cutoff) {
                Vector2 force = compute_pair_force(
                    displacement, distance,
                    config.adhesion(state.cell_types[j], state.cell_types[k]), config);
                add_in_place(output[j], force);
                add_in_place(output[k], {-force.x, -force.y});
            }
        }
    }
    for (int j = 0; j < n; ++j) {
        // MATLAB: dz = p; dz = dz + LJ_vec.
        output[j] = {state.polarities[j].x + output[j].x, state.polarities[j].y + output[j].y};
    }
}
// Conservative candidate lists for the unchanged direct/ghost interaction calculation.
class NeighborList {
    std::vector<Vector2> anchor_positions;

  public:
    std::vector<std::vector<int>> candidates;
    std::vector<Vector2> direct_cache;
    uint64_t rebuilds = 0;
    // Populate the reference candidate list in ascending cell order.
    void use_all_pairs(int n) {
        candidates.assign(n, {});
        for (int j = 0; j < n; ++j)
            for (int k = 0; k < n; ++k)
                if (j != k)
                    candidates[j].push_back(k);
    }
    // Rebuild when displacement reaches half the skin or the cell count changes.
    void update_if_needed(const SimulationState &state, const SimulationConfig &config) {
        bool rebuild = anchor_positions.size() != state.positions.size();
        if (!rebuild)
            for (size_t j = 0; j < state.positions.size(); ++j) {
                // Raw-coordinate displacement is conservative across wrapping.
                // Wrapping causes immediate rebuild rather than risking image ambiguity.
                if (norm({state.positions[j].x - anchor_positions[j].x,
                          state.positions[j].y - anchor_positions[j].y}) >=
                    config.neighbor_skin * .5) {
                    rebuild = true;
                    break;
                }
            }
        if (!rebuild)
            return;
        ++rebuilds;
        anchor_positions = state.positions;
        candidates.assign(state.positions.size(), {});
        const double side = 2 * config.box_half_width;
        // Small outward guard protects threshold cases from roundoff.
        const double bound = config.interaction_cutoff + config.neighbor_skin + 1e-10;
        for (size_t j = 0; j < state.positions.size(); ++j)
            for (size_t k = j + 1; k < state.positions.size(); ++k) {
                double x = state.positions[k].x - state.positions[j].x,
                       y = state.positions[k].y - state.positions[j].y;
                x -= side * std::round(x / side);
                y -= side * std::round(y / side);
                if (norm({x, y}) <= bound) {
                    candidates[j].push_back(int(k));
                    candidates[k].push_back(int(j));
                }
            }
        // Minimum-image distance ONLY produces a superset of candidates.
        // Actual interactions are still the original phantom algorithm above.
        for (auto &row : candidates)
            std::sort(row.begin(), row.end());
    }
};
// Advance one model update: polarity refresh, forces, Euler step and boundary wrapping.
inline void advance_simulation(SimulationState &state, const SimulationConfig &config,
                               RandomGenerator &rng, NeighborList &neighbors, bool optimized,
                               std::vector<Vector2> &velocity) {
    for (size_t j = 0; j < state.positions.size(); ++j)
        if (state.polarity_timers[j] % config.polarity_duration == 0)
            state.polarities[j] = rng.sample_direction(config.polarity_magnitude);
    if (optimized) {
        neighbors.update_if_needed(state, config);
        neighbors.direct_cache.resize(state.positions.size() * state.positions.size());
    }
    compute_velocities(state, config, neighbors.candidates, velocity,
                       optimized ? &neighbors.direct_cache : nullptr);
    for (size_t j = 0; j < state.positions.size(); ++j) {
        state.positions[j].x += velocity[j].x * config.time_step;
        state.positions[j].y += velocity[j].y * config.time_step;
        if (state.positions[j].x > config.box_half_width)
            state.positions[j].x =
                -config.box_half_width + (state.positions[j].x - config.box_half_width);
        else if (state.positions[j].x < -config.box_half_width)
            state.positions[j].x =
                config.box_half_width - std::abs(-config.box_half_width - state.positions[j].x);
        if (state.positions[j].y > config.box_half_width)
            state.positions[j].y =
                -config.box_half_width + (state.positions[j].y - config.box_half_width);
        else if (state.positions[j].y < -config.box_half_width)
            state.positions[j].y =
                config.box_half_width - std::abs(-config.box_half_width - state.positions[j].y);
        ++state.polarity_timers[j];
    }
}
} // namespace bhaskar
