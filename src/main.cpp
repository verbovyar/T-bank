#include <algorithm>
#include <cerrno>
#include <cmath>
#include <cstdint>
#include <cstdlib>
#include <cstring>
#include <filesystem>
#include <fstream>
#include <iostream>
#include <limits>
#include <stdexcept>
#include <string>
#include <vector>

#include <fcntl.h>
#include <sys/mman.h>
#include <sys/stat.h>
#include <sys/types.h>
#include <unistd.h>

#ifdef _OPENMP
#include <omp.h>
#endif

struct EdgeRecord {
    uint32_t from;
    uint32_t to;
};

static_assert(sizeof(EdgeRecord) == 8, "EdgeRecord must be 8 bytes");

static void die(const std::string& msg) {
    throw std::runtime_error(msg);
}

static bool parse_edge_line(const std::string& line, uint32_t& from, uint32_t& to) {
    const char* s = line.c_str();
    char* end1 = nullptr;
    errno = 0;
    unsigned long long a = std::strtoull(s, &end1, 10);
    if (end1 == s || errno != 0) return false; // header or bad line

    while (*end1 == ' ' || *end1 == '\t') ++end1;
    if (*end1 != ',') return false;
    ++end1;
    while (*end1 == ' ' || *end1 == '\t') ++end1;

    char* end2 = nullptr;
    errno = 0;
    unsigned long long b = std::strtoull(end1, &end2, 10);
    if (end2 == end1 || errno != 0) return false;

    if (a > std::numeric_limits<uint32_t>::max() ||
        b > std::numeric_limits<uint32_t>::max()) {
        die("vertex id does not fit into uint32_t");
    }
    from = static_cast<uint32_t>(a);
    to = static_cast<uint32_t>(b);
    return true;
}

template <class T>
class MappedArray {
public:
    MappedArray() = default;

    MappedArray(const std::string& path, size_t count, bool create) {
        open(path, count, create);
    }

    MappedArray(const MappedArray&) = delete;
    MappedArray& operator=(const MappedArray&) = delete;

    MappedArray(MappedArray&& other) noexcept {
        move_from(other);
    }

    MappedArray& operator=(MappedArray&& other) noexcept {
        if (this != &other) {
            close();
            move_from(other);
        }
        return *this;
    }

    ~MappedArray() {
        close();
    }

    void open(const std::string& path, size_t count, bool create) {
        close();
        path_ = path;
        count_ = count;
        bytes_ = count * sizeof(T);

        int flags = O_RDWR;
        if (create) flags |= O_CREAT | O_TRUNC;
        fd_ = ::open(path.c_str(), flags, 0644);
        if (fd_ < 0) die("cannot open mmap file: " + path + ": " + std::strerror(errno));

        if (create) {
            if (::ftruncate(fd_, static_cast<off_t>(bytes_)) != 0) {
                die("cannot resize mmap file: " + path + ": " + std::strerror(errno));
            }
        } else {
            struct stat st{};
            if (::fstat(fd_, &st) != 0) die("cannot stat mmap file: " + path);
            if (static_cast<size_t>(st.st_size) < bytes_) die("mmap file is smaller than expected: " + path);
        }

        if (bytes_ == 0) {
            data_ = nullptr;
            return;
        }
        void* p = ::mmap(nullptr, bytes_, PROT_READ | PROT_WRITE, MAP_SHARED, fd_, 0);
        if (p == MAP_FAILED) die("mmap failed for " + path + ": " + std::strerror(errno));
        data_ = static_cast<T*>(p);
    }

    void close() {
        if (data_ != nullptr) {
            ::msync(data_, bytes_, MS_SYNC);
            ::munmap(data_, bytes_);
            data_ = nullptr;
        }
        if (fd_ >= 0) {
            ::close(fd_);
            fd_ = -1;
        }
        count_ = 0;
        bytes_ = 0;
        path_.clear();
    }

    T& operator[](size_t i) { return data_[i]; }
    const T& operator[](size_t i) const { return data_[i]; }
    T* data() { return data_; }
    const T* data() const { return data_; }
    size_t size() const { return count_; }

    void swap_with(MappedArray<T>& other) noexcept {
        std::swap(fd_, other.fd_);
        std::swap(data_, other.data_);
        std::swap(count_, other.count_);
        std::swap(bytes_, other.bytes_);
        std::swap(path_, other.path_);
    }

private:
    void move_from(MappedArray& other) noexcept {
        fd_ = other.fd_;
        data_ = other.data_;
        count_ = other.count_;
        bytes_ = other.bytes_;
        path_ = std::move(other.path_);
        other.fd_ = -1;
        other.data_ = nullptr;
        other.count_ = 0;
        other.bytes_ = 0;
    }

    int fd_ = -1;
    T* data_ = nullptr;
    size_t count_ = 0;
    size_t bytes_ = 0;
    std::string path_;
};

struct Config {
    std::string input = "edges.csv";
    std::string output = "pagerank.csv";
    std::string tmp_dir = "tmp_pr";
    int iterations = 20;
    double damping = 0.85;
    double tolerance = 1e-7;
    size_t block_vertices = 500000;
    int threads = 0;
};

static void print_usage(const char* prog) {
    std::cerr << "Usage: " << prog << " --input edges.csv --out pagerank.csv [options]\n"
              << "Options:\n"
              << "  --tmp DIR                 temporary directory, default tmp_pr\n"
              << "  --iters N                 PageRank iterations, default 20\n"
              << "  --damping X               damping factor, default 0.85\n"
              << "  --tol X                   stop if L1 difference < X, default 1e-7\n"
              << "  --block-vertices N        vertices per destination shard, default 500000\n"
              << "  --threads N               OpenMP threads, default all available\n";
}

static Config parse_args(int argc, char** argv) {
    Config cfg;
    for (int i = 1; i < argc; ++i) {
        std::string a = argv[i];
        auto need = [&](const std::string& name) -> std::string {
            if (i + 1 >= argc) die("missing value for " + name);
            return argv[++i];
        };
        if (a == "--input") cfg.input = need(a);
        else if (a == "--out") cfg.output = need(a);
        else if (a == "--tmp") cfg.tmp_dir = need(a);
        else if (a == "--iters") cfg.iterations = std::stoi(need(a));
        else if (a == "--damping") cfg.damping = std::stod(need(a));
        else if (a == "--tol") cfg.tolerance = std::stod(need(a));
        else if (a == "--block-vertices") cfg.block_vertices = static_cast<size_t>(std::stoull(need(a)));
        else if (a == "--threads") cfg.threads = std::stoi(need(a));
        else if (a == "--help" || a == "-h") { print_usage(argv[0]); std::exit(0); }
        else die("unknown argument: " + a);
    }
    if (cfg.block_vertices == 0) die("--block-vertices must be positive");
    if (cfg.iterations <= 0) die("--iters must be positive");
    if (!(cfg.damping > 0.0 && cfg.damping < 1.0)) die("--damping must be in (0, 1)");
    return cfg;
}

static std::string shard_path(const std::string& dir, size_t shard_id) {
    return dir + "/shard_" + std::to_string(shard_id) + ".bin";
}

struct GraphInfo {
    size_t vertex_slots = 0;   // max_id + 1
    size_t active_vertices = 0;
    size_t edge_count = 0;
    size_t shards = 0;
};

static GraphInfo preprocess(const Config& cfg) {
    std::filesystem::create_directories(cfg.tmp_dir);

    uint32_t from = 0, to = 0;
    uint32_t max_id = 0;
    size_t edges = 0;

    {
        std::ifstream in(cfg.input);
        if (!in) die("cannot open input file: " + cfg.input);
        std::string line;
        while (std::getline(in, line)) {
            if (!parse_edge_line(line, from, to)) continue;
            max_id = std::max(max_id, std::max(from, to));
            ++edges;
        }
    }

    if (edges == 0) die("no edges parsed from input file");

    GraphInfo info;
    info.vertex_slots = static_cast<size_t>(max_id) + 1;
    info.edge_count = edges;
    info.shards = (info.vertex_slots + cfg.block_vertices - 1) / cfg.block_vertices;

    std::cerr << "[preprocess] edges=" << info.edge_count
              << ", max_vertex_id=" << max_id
              << ", vertex_slots=" << info.vertex_slots
              << ", shards=" << info.shards << "\n";

    MappedArray<uint32_t> outdeg(cfg.tmp_dir + "/outdeg.bin", info.vertex_slots, true);
    MappedArray<uint8_t> active(cfg.tmp_dir + "/active.bin", info.vertex_slots, true);

    std::vector<std::ofstream> shards(info.shards);
    for (size_t s = 0; s < info.shards; ++s) {
        shards[s].open(shard_path(cfg.tmp_dir, s), std::ios::binary | std::ios::trunc);
        if (!shards[s]) die("cannot create shard file");
    }

    {
        std::ifstream in(cfg.input);
        if (!in) die("cannot open input file: " + cfg.input);
        std::string line;
        while (std::getline(in, line)) {
            if (!parse_edge_line(line, from, to)) continue;
            ++outdeg[from];
            active[from] = 1;
            active[to] = 1;
            EdgeRecord e{from, to};
            size_t sid = static_cast<size_t>(to) / cfg.block_vertices;
            shards[sid].write(reinterpret_cast<const char*>(&e), sizeof(e));
        }
    }

    for (auto& f : shards) f.close();

    size_t active_count = 0;
    for (size_t i = 0; i < info.vertex_slots; ++i) {
        if (active[i]) ++active_count;
    }
    info.active_vertices = active_count;
    std::cerr << "[preprocess] active_vertices=" << info.active_vertices << "\n";
    return info;
}

static void initialize_rank(const Config& cfg, const GraphInfo& info,
                            const MappedArray<uint8_t>& active,
                            MappedArray<double>& rank,
                            MappedArray<double>& next_rank) {
    const double initial = 1.0 / static_cast<double>(info.active_vertices);
    const size_t n = info.vertex_slots;
    #pragma omp parallel for schedule(static)
    for (long long i = 0; i < static_cast<long long>(n); ++i) {
        rank[static_cast<size_t>(i)] = active[static_cast<size_t>(i)] ? initial : 0.0;
        next_rank[static_cast<size_t>(i)] = 0.0;
    }
}

static double compute_dangling_mass(const GraphInfo& info,
                                    const MappedArray<uint8_t>& active,
                                    const MappedArray<uint32_t>& outdeg,
                                    const MappedArray<double>& rank) {
    double dangling = 0.0;
    const size_t n = info.vertex_slots;
    #pragma omp parallel for reduction(+:dangling) schedule(static)
    for (long long i = 0; i < static_cast<long long>(n); ++i) {
        size_t v = static_cast<size_t>(i);
        if (active[v] && outdeg[v] == 0) dangling += rank[v];
    }
    return dangling;
}

static void run_pagerank(const Config& cfg, const GraphInfo& info) {
    MappedArray<uint32_t> outdeg(cfg.tmp_dir + "/outdeg.bin", info.vertex_slots, false);
    MappedArray<uint8_t> active(cfg.tmp_dir + "/active.bin", info.vertex_slots, false);
    MappedArray<double> rank(cfg.tmp_dir + "/rank.bin", info.vertex_slots, true);
    MappedArray<double> next_rank(cfg.tmp_dir + "/next_rank.bin", info.vertex_slots, true);

    initialize_rank(cfg, info, active, rank, next_rank);

    for (int iter = 1; iter <= cfg.iterations; ++iter) {
        double dangling = compute_dangling_mass(info, active, outdeg, rank);
        const double base = (1.0 - cfg.damping) / static_cast<double>(info.active_vertices)
                          + cfg.damping * dangling / static_cast<double>(info.active_vertices);

        double l1 = 0.0;

        #pragma omp parallel for reduction(+:l1) schedule(dynamic)
        for (long long shard_ll = 0; shard_ll < static_cast<long long>(info.shards); ++shard_ll) {
            const size_t shard = static_cast<size_t>(shard_ll);
            const size_t lo = shard * cfg.block_vertices;
            const size_t hi = std::min(info.vertex_slots, lo + cfg.block_vertices);
            const size_t len = hi - lo;

            std::vector<double> accum(len, 0.0);
            std::ifstream sf(shard_path(cfg.tmp_dir, shard), std::ios::binary);
            if (!sf) die("cannot open shard file during PageRank");

            constexpr size_t BUF_EDGES = 1 << 20;
            std::vector<EdgeRecord> buf(BUF_EDGES);
            while (sf) {
                sf.read(reinterpret_cast<char*>(buf.data()), static_cast<std::streamsize>(buf.size() * sizeof(EdgeRecord)));
                size_t got = static_cast<size_t>(sf.gcount()) / sizeof(EdgeRecord);
                for (size_t i = 0; i < got; ++i) {
                    const EdgeRecord& e = buf[i];
                    uint32_t deg = outdeg[e.from];
                    if (deg != 0) {
                        accum[static_cast<size_t>(e.to) - lo] += rank[e.from] / static_cast<double>(deg);
                    }
                }
            }

            for (size_t off = 0; off < len; ++off) {
                size_t v = lo + off;
                double value = active[v] ? (base + cfg.damping * accum[off]) : 0.0;
                next_rank[v] = value;
                l1 += std::abs(value - rank[v]);
            }
        }

        std::cerr << "[pagerank] iter=" << iter << ", dangling=" << dangling << ", L1=" << l1 << "\n";
        rank.swap_with(next_rank);
        if (l1 < cfg.tolerance) {
            std::cerr << "[pagerank] converged by tolerance\n";
            break;
        }
    }

    std::ofstream out(cfg.output);
    if (!out) die("cannot open output file: " + cfg.output);
    out << "vertex,rank\n";
    out.setf(std::ios::fixed);
    out.precision(12);
    for (size_t v = 0; v < info.vertex_slots; ++v) {
        if (active[v]) out << v << "," << rank[v] << "\n";
    }
    std::cerr << "[output] written to " << cfg.output << "\n";
}

int main(int argc, char** argv) {
    try {
        Config cfg = parse_args(argc, argv);
        #ifdef _OPENMP
        if (cfg.threads > 0) omp_set_num_threads(cfg.threads);
        std::cerr << "[config] OpenMP threads=" << omp_get_max_threads() << "\n";
        #else
        if (cfg.threads > 1) std::cerr << "[warning] compiled without OpenMP, running single-threaded\n";
        #endif

        std::cerr << "[config] input=" << cfg.input
                  << ", output=" << cfg.output
                  << ", tmp=" << cfg.tmp_dir
                  << ", iterations=" << cfg.iterations
                  << ", damping=" << cfg.damping
                  << ", block_vertices=" << cfg.block_vertices << "\n";

        GraphInfo info = preprocess(cfg);
        run_pagerank(cfg, info);
        return 0;
    } catch (const std::exception& e) {
        std::cerr << "error: " << e.what() << "\n";
        print_usage(argv[0]);
        return 1;
    }
}
