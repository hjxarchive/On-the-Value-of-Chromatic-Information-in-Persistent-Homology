#include "engine.hpp"
#include <chrono>
#include <filesystem>
#include <iomanip>
#include <iostream>
#include <map>
#include <sstream>
using namespace bhaskar;
namespace fs = std::filesystem;

// Read and validate a restart state in the simulator's text format.
static SimulationState read_state(const std::string &path) {
    std::ifstream stream(path);
    int cell_count;
    if (!(stream >> cell_count) || cell_count < 1 || cell_count > 10000)
        throw std::runtime_error("Invalid state size");
    SimulationState state;
    state.positions.resize(cell_count);
    state.polarities.resize(cell_count);
    state.polarity_timers.resize(cell_count);
    state.cell_types.resize(cell_count);
    for (int cell_index = 0; cell_index < cell_count; ++cell_index) {
        if (!(stream >> state.positions[cell_index].x >> state.positions[cell_index].y >>
              state.polarities[cell_index].x >> state.polarities[cell_index].y >>
              state.polarity_timers[cell_index] >> state.cell_types[cell_index]))
            throw std::runtime_error("Incomplete state");
        if (!std::isfinite(state.positions[cell_index].x) ||
            !std::isfinite(state.positions[cell_index].y) ||
            !std::isfinite(state.polarities[cell_index].x) ||
            !std::isfinite(state.polarities[cell_index].y) ||
            state.polarity_timers[cell_index] < 0 ||
            (state.cell_types[cell_index] != 1 && state.cell_types[cell_index] != 2))
            throw std::runtime_error("Invalid state value");
    }
    return state;
}
// Save all restart variables with enough digits to round-trip doubles.
static void write_state(const fs::path &path, const SimulationState &state) {
    std::ofstream stream(path);
    stream.exceptions(std::ios::failbit | std::ios::badbit);
    stream << std::setprecision(17) << state.positions.size() << '\n';
    for (size_t cell_index = 0; cell_index < state.positions.size(); ++cell_index)
        stream << state.positions[cell_index].x << ' ' << state.positions[cell_index].y << ' '
               << state.polarities[cell_index].x << ' ' << state.polarities[cell_index].y << ' '
               << state.polarity_timers[cell_index] << ' ' << state.cell_types[cell_index] << '\n';
}
// Parse parameters, execute the chosen update count and write coordinates/provenance.
int main(int argc, char **argv) try {
    std::map<std::string, std::string> arguments;
    const std::vector<std::string> allowed = {"--out",
                                              "--seed",
                                              "--rr",
                                              "--rg",
                                              "--gg",
                                              "--steps",
                                              "--n",
                                              "--box",
                                              "--skin",
                                              "--mode",
                                              "--state",
                                              "--tape",
                                              "--max-init-attempts"};
    for (int i = 1; i < argc; ++i) {
        std::string option = argv[i];
        if (option == "--help") {
            std::cout << "bhaskar_abm --out NEW_DIRECTORY [--seed 1] [--rr .01 --rg .01 --gg .01]\n"
                         " [--steps 5000001] [--mode optimized|reference] [--skin .5]\n"
                         " [--state initial.state] [--tape uniforms.txt] [--max-init-attempts "
                         "10000000]\n";
            return 0;
        }
        if (std::find(allowed.begin(), allowed.end(), option) == allowed.end() || i + 1 >= argc ||
            arguments.count(option))
            throw std::runtime_error("Unknown, duplicate or missing argument: " + option);
        arguments[option] = argv[++i];
    }
    auto get = [&](const std::string &option, const std::string &d) {
        return arguments.count(option) ? arguments[option] : d;
    };
    if (!arguments.count("--out"))
        throw std::runtime_error("--out is required");
    SimulationConfig config;
    config.adhesion_rr = std::stod(get("--rr", ".01"));
    config.adhesion_rg = std::stod(get("--rg", ".01"));
    config.adhesion_gg = std::stod(get("--gg", ".01"));
    config.box_half_width = std::stod(get("--box", "10"));
    config.neighbor_skin = std::stod(get("--skin", ".5"));
    for (double x : {config.adhesion_rr, config.adhesion_rg, config.adhesion_gg,
                     config.box_half_width, config.neighbor_skin})
        if (!std::isfinite(x))
            throw std::runtime_error("Nonfinite parameter");
    if (config.adhesion_rr < 0 || config.adhesion_rg < 0 || config.adhesion_gg < 0 ||
        config.box_half_width <= 1.6 || config.neighbor_skin <= 0 ||
        config.interaction_cutoff + config.neighbor_skin >= config.box_half_width)
        throw std::runtime_error("Invalid parameters");
    long long steps = std::stoll(get("--steps", "5000001"));
    int cell_count = std::stoi(get("--n", "200"));
    long long seed_value = std::stoll(get("--seed", "1"));
    long long max_init = std::stoll(get("--max-init-attempts", "10000000"));
    if (steps < 0 || steps > 1000000000LL || cell_count < 1 || cell_count > 10000 ||
        seed_value < 0 || seed_value > 4294967295LL || max_init < 0)
        throw std::runtime_error("Invalid steps/n/seed/initialization limit");
    uint32_t seed = uint32_t(seed_value);
    std::string mode = get("--mode", "optimized");
    if (mode != "reference" && mode != "optimized")
        throw std::runtime_error("Invalid mode");
    fs::path out = arguments["--out"];
    if (fs::exists(out))
        throw std::runtime_error("Output exists; refusing overwrite");
    auto start = std::chrono::steady_clock::now();
    RandomGenerator rng(seed, get("--tape", ""));
    SimulationState state = arguments.count("--state")
                                ? read_state(arguments["--state"])
                                : initialize_state(cell_count, config, rng, uint64_t(max_init));
    for (Vector2 positions : state.positions)
        if (std::abs(positions.x) > config.box_half_width ||
            std::abs(positions.y) > config.box_half_width)
            throw std::runtime_error("State outside box");
    fs::create_directories(out);
    write_state(out / "initial.state", state);
    uint64_t init_draws = rng.draw_count;
    NeighborList neighbors;
    if (mode == "reference")
        neighbors.use_all_pairs(int(state.positions.size()));
    std::vector<Vector2> velocity(state.positions.size());
    auto sim_start = std::chrono::steady_clock::now();
    for (long long t = 0; t < steps; ++t) {
        advance_simulation(state, config, rng, neighbors, mode == "optimized", velocity);
        if ((t + 1) % 500000 == 0)
            std::cerr << "completed_updates " << t + 1 << '/' << steps << '\n';
    }
    double sim_seconds =
        std::chrono::duration<double>(std::chrono::steady_clock::now() - sim_start).count();
    write_state(out / "final.state", state);
    std::ofstream pos(out / "Pos_final.dat"), types(out / "Types.dat"),
        vel(out / "Velocity_final.dat");
    pos.exceptions(std::ios::failbit | std::ios::badbit);
    types.exceptions(std::ios::failbit | std::ios::badbit);
    vel.exceptions(std::ios::failbit | std::ios::badbit);
    pos << std::setprecision(17);
    vel << std::setprecision(17);
    for (size_t cell_index = 0; cell_index < state.positions.size(); ++cell_index) {
        if (!std::isfinite(state.positions[cell_index].x) ||
            !std::isfinite(state.positions[cell_index].y))
            throw std::runtime_error("Nonfinite final coordinates");
        pos << state.positions[cell_index].x << ',' << state.positions[cell_index].y << '\n';
        types << state.cell_types[cell_index] << '\n';
        vel << velocity[cell_index].x << ',' << velocity[cell_index].y << '\n';
    }
    pos.close();
    types.close();
    vel.close();
    double total = std::chrono::duration<double>(std::chrono::steady_clock::now() - start).count();
    std::ofstream meta(out / "engine.json");
    meta.exceptions(std::ios::failbit | std::ios::badbit);
    meta << std::setprecision(17) << "{\n  \"engine\": \"bhaskar_matlab_behavior_v1\",\n"
         << "  \"mode\": \"" << mode << "\",\n  \"seed\": " << seed
         << ",\n  \"n\": " << state.positions.size()
         << ",\n  \"box_half_width\": " << config.box_half_width << ",\n  \"adhesion\": ["
         << config.adhesion_rr << ',' << config.adhesion_rg << ',' << config.adhesion_gg << ']'
         << ",\n  \"updates\": " << steps << ",\n  \"skin\": " << config.neighbor_skin
         << ",\n  \"initialization_draws\": " << init_draws
         << ",\n  \"total_draws\": " << rng.draw_count
         << ",\n  \"neighbor_rebuilds\": " << neighbors.rebuilds
         << ",\n  \"simulation_seconds\": " << sim_seconds << ",\n  \"total_seconds\": " << total
         << "\n}\n";
    meta.close();
    std::cout << "completed " << steps << " updates in " << sim_seconds << " seconds\n";
    return 0;
} catch (const std::exception &e) {
    std::cerr << "ERROR: " << e.what() << '\n';
    return 1;
}
