// Per-edge cost of LEADS (Kiouche et al., Pattern Recognition 2021) measured on the code of leads-core itself.
//
// This driver is linked with the object files of leads-core (edge_stream, label_structure, embedding, model of the
// LEADS repository, unmodified) and replays, graph by graph and on one thread, the per-edge work of
// `leads-core detect` (core/main.cpp, cmd_detect):
//
//   update    : StreamingGraph::add_edge                                            (Algorithm 1, lines 2-31)
//   stagewise : add_edge, then, when the number of edges of the graph is a stage, embedding + classification by
//               the model of that stage (detect --stage-models)
//   original  : add_edge, then embedding + classification by the original model after every edge (detect --model)
//
// Every repetition streams the graph into a fresh StreamingGraph (as detect does for every test graph) twice: a
// plain loop timed as a whole (steady_clock) and a loop that reads the time-stamp counter (rdtsc, no fence) before
// and after the work of every edge; the per-edge counts are written as raw uint64 files, the statistics are
// computed by scripts/bench_leads_vs_isgad.py with the same code as for ISGAD.
//
//   bench_leads_core time   --edges TSV --gids FILE --prototypes FILE --model FILE --stage-models FILE
//                           --reps N --out-dir DIR
//   bench_leads_core memory --edges TSV --gid G --prototypes FILE --out FILE
//   bench_leads_core tsc    --out FILE
//
// memory: in a fresh process, the bytes held by malloc (mallinfo2: uordblks + hblkhd) before and after streaming
// the graph through one StreamingGraph (live state at the end of the graph, when it is largest), and the increase
// of the peak resident set while streaming (VmHWM reset through /proc/self/clear_refs before the graph).
#include <malloc.h>
#include <x86intrin.h>

#include <algorithm>
#include <chrono>
#include <cstdint>
#include <cstdio>
#include <fstream>
#include <iomanip>
#include <iostream>
#include <memory>
#include <sstream>
#include <stdexcept>
#include <string>
#include <unordered_map>
#include <vector>

#include "cli.hpp"
#include "edge_stream.hpp"
#include "embedding.hpp"
#include "label_structure.hpp"
#include "model.hpp"

using namespace leads;

namespace {

using Clock = std::chrono::steady_clock;
constexpr double kStageTolerance = 1e-9;  // as leads-core detect

std::uint64_t heap_in_use() {
    const struct mallinfo2 mi = mallinfo2();
    return static_cast<std::uint64_t>(mi.uordblks) + static_cast<std::uint64_t>(mi.hblkhd);
}

// VmRSS / VmHWM of this process in bytes.
std::uint64_t proc_status_kb(const std::string& key) {
    std::ifstream in("/proc/self/status");
    std::string line;
    while (std::getline(in, line)) {
        if (line.rfind(key + ":", 0) == 0) {
            std::istringstream ss(line.substr(key.size() + 1));
            std::uint64_t kb = 0;
            ss >> kb;
            return kb * 1024;
        }
    }
    return 0;
}

bool reset_peak_rss() {
    std::ofstream out("/proc/self/clear_refs");
    if (!out) return false;
    out << "5";
    return static_cast<bool>(out);
}

void write_ticks(const std::string& path, const std::vector<std::uint64_t>& ticks) {
    std::ofstream out(path, std::ios::binary);
    if (!out) throw std::runtime_error("cannot write '" + path + "'");
    out.write(reinterpret_cast<const char*>(ticks.data()), static_cast<std::streamsize>(ticks.size() * 8));
}

// Ticks of the time-stamp counter per nanosecond, against steady_clock over ~0.3 s of busy waiting.
double tsc_per_ns() {
    const auto t0 = Clock::now();
    const std::uint64_t c0 = __rdtsc();
    while (std::chrono::duration<double>(Clock::now() - t0).count() < 0.3) {
    }
    const std::uint64_t c1 = __rdtsc();
    const double ns = std::chrono::duration<double, std::nano>(Clock::now() - t0).count();
    return static_cast<double>(c1 - c0) / ns;
}

// Median ticks of an empty timed region (cost of the two rdtsc reads).
double tsc_overhead() {
    std::vector<std::uint64_t> t(200000);
    for (auto& x : t) {
        const std::uint64_t a = __rdtsc();
        x = __rdtsc() - a;
    }
    std::nth_element(t.begin(), t.begin() + t.size() / 2, t.end());
    return static_cast<double>(t[t.size() / 2]);
}

enum class Mode { Update, Stagewise, Original };
const char* mode_name(Mode m) { return m == Mode::Update ? "update" : m == Mode::Stagewise ? "stagewise" : "original"; }

struct Detector {
    const Prototypes* prototypes;
    const ClusterModel* model;
    const StageModels* stage_models;
};

// One pass over the edges of a graph. Returns the number of classifications; `ticks` (if not null) receives the
// rdtsc count of every edge. `checksum` accumulates the scores so that the compiler keeps the classifications.
std::uint64_t stream(const std::vector<Edge>& edges, const Detector& det, Mode mode, std::vector<std::uint64_t>* ticks,
                     double& checksum) {
    StreamingGraph g(*det.prototypes);
    std::vector<double> x;
    std::size_t next_stage = 0;
    const std::size_t num_stages = det.stage_models ? det.stage_models->stages.size() : 0;
    std::uint64_t classifications = 0;
    const std::size_t n = edges.size();
    for (std::size_t k = 0; k < n; ++k) {
        const std::uint64_t t0 = ticks ? __rdtsc() : 0;
        g.add_edge(edges[k]);
        const std::uint64_t seen = k + 1;
        if (mode == Mode::Original) {
            g.embedding(x);
            checksum += det.model->classify(x).score;
            ++classifications;
        } else if (mode == Mode::Stagewise && next_stage < num_stages && seen == det.stage_models->stages[next_stage]) {
            g.embedding(x);
            checksum += det.stage_models->model(next_stage++).classify(x, kStageTolerance).score;
            ++classifications;
        }
        if (ticks) (*ticks)[k] = __rdtsc() - t0;
    }
    return classifications;
}

std::string json_str(const std::string& s) { return "\"" + s + "\""; }

int cmd_time(const Args& args) {
    args.allow_only({"edges", "gids", "prototypes", "model", "stage-models", "reps", "out-dir"});
    const int reps = static_cast<int>(args.integer("reps", 5));
    const std::string out_dir = args.str("out-dir");
    LabelTable labels;
    const Prototypes prototypes = read_prototypes(args.str("prototypes"), labels);
    const ClusterModel model = ClusterModel::load(args.str("model"));
    const StageModels stage_models = StageModels::load(args.str("stage-models"));
    std::vector<std::uint32_t> gids;
    GidSet wanted;
    for (const auto& e : read_gid_list(args.str("gids"))) {
        gids.push_back(e.gid);
        wanted.insert(e.gid);
    }
    auto edges = load_graph_edges(args.str("edges"), wanted, labels);
    const Detector det{&prototypes, &model, &stage_models};
    const double tpn = tsc_per_ns();
    const double overhead = tsc_overhead();
    std::ofstream js(out_dir + "/leads_time.json");
    js << std::setprecision(17);
    js << "{\n \"num_prototypes\": " << prototypes.size() << ",\n \"tsc_per_ns\": " << tpn
       << ",\n \"tsc_overhead_ticks\": " << overhead << ",\n \"reps\": " << reps << ",\n \"graphs\": [";
    double checksum = 0.0;
    for (std::size_t gi = 0; gi < gids.size(); ++gi) {
        const auto& ev = edges.at(gids[gi]);
        const std::size_t n = ev.size();
        std::vector<std::uint64_t> ticks(n);
        // warm-up (instruction and data caches, allocator)
        stream(ev, det, Mode::Stagewise, nullptr, checksum);
        js << (gi ? "," : "") << "\n  {\"gid\": " << gids[gi] << ", \"edges\": " << n << ", \"modes\": {";
        const Mode modes[] = {Mode::Update, Mode::Stagewise, Mode::Original};
        for (int mi = 0; mi < 3; ++mi) {
            const Mode mode = modes[mi];
            js << (mi ? ", " : "") << json_str(mode_name(mode)) << ": {\"plain_seconds\": [";
            std::uint64_t classifications = 0;
            for (int r = 0; r < reps; ++r) {
                const auto t0 = Clock::now();
                classifications = stream(ev, det, mode, nullptr, checksum);
                const double s = std::chrono::duration<double>(Clock::now() - t0).count();
                js << (r ? ", " : "") << s;
            }
            js << "], \"timed_seconds\": [";
            for (int r = 0; r < reps; ++r) {
                const auto t0 = Clock::now();
                stream(ev, det, mode, &ticks, checksum);
                const double s = std::chrono::duration<double>(Clock::now() - t0).count();
                js << (r ? ", " : "") << s;
                write_ticks(out_dir + "/leads_" + mode_name(mode) + "_g" + std::to_string(gids[gi]) + "_r" +
                                std::to_string(r) + ".u64",
                            ticks);
            }
            js << "], \"classifications\": " << classifications << "}";
        }
        js << "}}";
        std::cerr << "[leads] g" << gids[gi] << " (" << n << " edges) done" << std::endl;
    }
    js << "\n ],\n \"checksum\": " << checksum << "\n}\n";
    return 0;
}

int cmd_memory(const Args& args) {
    args.allow_only({"edges", "gid", "prototypes", "out"});
    LabelTable labels;
    const Prototypes prototypes = read_prototypes(args.str("prototypes"), labels);
    const auto gid = static_cast<std::uint32_t>(args.integer("gid"));
    GidSet wanted;
    wanted.insert(gid);
    auto edges = load_graph_edges(args.str("edges"), wanted, labels);
    const auto& ev = edges.at(gid);
    malloc_trim(0);
    const bool reset = reset_peak_rss();
    const std::uint64_t rss0 = proc_status_kb("VmRSS");
    const std::uint64_t heap0 = heap_in_use();
    std::size_t vertices = 0;
    std::uint64_t heap1 = 0;
    {
        StreamingGraph g(prototypes);
        for (const Edge& e : ev) g.add_edge(e);
        heap1 = heap_in_use();
        vertices = g.num_vertices();
    }
    const std::uint64_t hwm = proc_status_kb("VmHWM");
    std::ofstream js(args.str("out"));
    js << "{\"gid\": " << gid << ", \"edges\": " << ev.size() << ", \"vertices\": " << vertices
       << ", \"num_prototypes\": " << prototypes.size() << ", \"live_bytes\": "
       << static_cast<long long>(heap1) - static_cast<long long>(heap0)
       << ", \"peak_rss_increase_bytes\": " << static_cast<long long>(hwm) - static_cast<long long>(rss0)
       << ", \"rss_before_bytes\": " << rss0 << ", \"hwm_reset\": " << (reset ? "true" : "false") << "}\n";
    return 0;
}

int cmd_tsc(const Args& args) {
    args.allow_only({"out"});
    std::ofstream js(args.str("out"));
    js << std::setprecision(17) << "{\"tsc_per_ns\": " << tsc_per_ns() << ", \"tsc_overhead_ticks\": " << tsc_overhead()
       << "}\n";
    return 0;
}

}  // namespace

int main(int argc, char** argv) {
    if (argc < 2) {
        std::cerr << "usage: bench_leads_core (time | memory | tsc) [options]\n";
        return 1;
    }
    try {
        const std::string cmd = argv[1];
        const Args args(argc, argv, 2);
        if (cmd == "time") return cmd_time(args);
        if (cmd == "memory") return cmd_memory(args);
        if (cmd == "tsc") return cmd_tsc(args);
        std::cerr << "unknown command '" << cmd << "'\n";
        return 2;
    } catch (const std::exception& ex) {
        std::cerr << "bench_leads_core: error: " << ex.what() << std::endl;
        return 1;
    }
}
