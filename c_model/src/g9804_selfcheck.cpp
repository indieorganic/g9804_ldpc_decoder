
#ifndef G9804_HAVE_FLOAT_WRAPPER
#define G9804_HAVE_FLOAT_WRAPPER 0
#endif


// g9804_selfcheck.cpp
// Self-check + GOLDEN debugger + map save/load + TX/decoded dumps
// UPDATED: add --fixed to use a hardware-style fixed-point layered LDPC decoder.
//          Fixed-point knobs: --fx-bits --fx-frac --fx-beta --fx-mode oms|nms
//                             --fx-alpha-num --fx-alpha-den --fx-llr-scale
//
// Build:
//   add_executable(g9804_selfcheck g9804_selfcheck.cpp)
//   target_link_libraries(g9804_selfcheck PRIVATE g9804_ldpc aff3ct::aff3ct)
//
// Examples:
//   # Float (baseline AFF3CT wrapper), write TX and DECODED codewords
//   ./g9804_selfcheck g9804.qc --frames 5 --cw-out tx.txt --dec-out dec.txt
//
//   # Fixed-point OMS Q5.3 on int16 core (\u03b2=1), auto-scale LLRs from |LLR|=5 to full range
//   ./g9804_selfcheck g9804.qc --fixed --fx-bits 8 --fx-frac 3 --fx-beta 1 --mag 5 \
//       --frames 20 --snr-start 3 --snr-end 5 --snr-step 1
//
//   # Feed encoder from file and dump decoder output (full 17664b per frame)
//   ./g9804_selfcheck g9804.qc --enc-in payloads.txt --dec-out hard.txt --fixed
//
// Notes:
//   \u2022 --cw-out writes 17280 bits/frame (1080 hex words = 912 data + 168 parity, last 384 parity dropped).
//   \u2022 --dec-out writes full 17664 bits/frame (1104 hex words = 912 data + 192 parity).
//   \u2022 --enc-in supplies 14592 bits/frame (912 words) to encoder, replacing random/golden payload.
//   \u2022 GOLDEN tools (map discover/emit) unchanged and reused for serialization ordering.
//   \u2022 Fixed-point core quantizes internally and uses saturating arithmetic in a layered OMS/NMS loop.

#include <algorithm>
#include <cctype>
#include <cmath>
#include <cstdint>
#include <fstream>
#include <iostream>
#include <random>
#include <sstream>
#include <stdexcept>
#include <string>
#include <tuple>
#include <utility>
#include <vector>
#include <iomanip>
#include <sstream>


#include "g9804_ldpc.hpp" // provides float wrapper + LDPCDecoderFixed

// AFF3CT
#include "Tools/Algo/Matrix/Matrix.hpp"
#include "Tools/Algo/Matrix/Sparse_matrix/Sparse_matrix.hpp"
#include "Tools/Code/LDPC/Matrix_handler/LDPC_matrix_handler.hpp"

#include <ostream>

#include <fstream>
#include <stdexcept>



// Dump one index per line
static void dump_idx_list_txt(const std::vector<int>& idx,
                              const std::string& path)
{
  std::ofstream f(path);
  if (!f) throw std::runtime_error("cannot open output: " + path);
  for (auto v : idx) f << v << '\n';
  if (!f) throw std::runtime_error("write failed: " + path);
}




static void dump_info_pos_txt(const std::vector<unsigned>& info_pos,
                              const std::string&           path,
                              int                          N)
{
  std::ofstream f(path);
  if (!f) throw std::runtime_error("cannot open --dump-info-pos file: " + path);

  // Basic sanity: range & duplicates
  std::vector<char> seen(N, 0);
  for (auto p : info_pos)
  {
    if ((int)p < 0 || (int)p >= N)
      throw std::runtime_error("info_pos entry out of range: " + std::to_string(p));
    if (seen[p])
      std::cerr << "[warn] duplicate info_pos index: " << p << "\n";
    seen[p] = 1;
    f << p << '\n';
  }
  if (!f) throw std::runtime_error("write failed: " + path);
}



// Generic: works with std::vector<int>, std::vector<unsigned char>, etc.
template<class BitsVec>
static inline void bits_to_hex(std::ostream& os, const BitsVec& bits, bool msb_first)
{
  static const char* HEX = "0123456789abcdef";
  const size_t M = bits.size();
  size_t i = 0;
  while (i < M)
  {
    // pack 4 bits into one hex nibble
    uint8_t n = 0;
    const uint8_t b0 = (i+0 < M && bits[i+0] != 0) ? 1u : 0u;
    const uint8_t b1 = (i+1 < M && bits[i+1] != 0) ? 1u : 0u;
    const uint8_t b2 = (i+2 < M && bits[i+2] != 0) ? 1u : 0u;
    const uint8_t b3 = (i+3 < M && bits[i+3] != 0) ? 1u : 0u;
    if (msb_first)
      n = (b0<<3) | (b1<<2) | (b2<<1) | (b3<<0);
    else
      n = (b0<<0) | (b1<<1) | (b2<<2) | (b3<<3);
    os.put(HEX[n & 0xF]);  // ONE hex digit for 4 bits
    i += 4;
  }
}

// Emit one frame in decoder/H-column order, truncating the last punct_tail bits.
template<class BitsVec>
static inline void cwout_write_frame(std::ostream& os,
                                     int frame_idx,
                                     const BitsVec& cw_bits_colmaj, // size N, 0/1 ints
                                     int punct_tail,                // 384 for G.9804
                                     bool hex_msb_first)
{
  const int N = (int)cw_bits_colmaj.size();
  const int M = std::max(0, N - punct_tail); // 17280
  os << "#frame " << frame_idx << "\n";
  // stream only the first M bits
  struct Sub { const BitsVec& v; int M; auto operator[](size_t i) const { return v[i]; } size_t size() const { return (size_t)M; } };
  bits_to_hex(os, Sub{cw_bits_colmaj, M}, hex_msb_first);
  os << "\n";
}

// Helper: build parity positions as complement of info_pos
static inline void build_par_pos(const std::vector<unsigned>& info_pos, int N,
                                 std::vector<unsigned>& par_pos)
{
  std::vector<char> tag(N, 0);
  for (auto p: info_pos) if ((int)p < N) tag[p] = 1;
  par_pos.clear(); par_pos.reserve(N - (int)info_pos.size());
  for (int i = 0; i < N; ++i) if (!tag[i]) par_pos.push_back(i);
}

// Emit in **systematic order**: [K source | N\u2212K parity], then drop punct_tail
static inline void cwout_write_systematic(std::ostream& os, int frame_idx,
                                          const std::vector<int>& src_bits_K,    // K ints (0/1)
                                          const std::vector<int>& cw_bits_colmaj,// N ints (0/1) in decoder order
                                          const std::vector<unsigned>& info_pos, // K positions in codeword
                                          int punct_tail, bool hex_msb_first)
{
  const int N = (int)cw_bits_colmaj.size();
  const int K = (int)src_bits_K.size();
  std::vector<unsigned> par_pos; build_par_pos(info_pos, N, par_pos);

  // Assemble [src | parity] into a lightweight view (no big copy)
  struct SysView {
    const std::vector<int>& src;
    const std::vector<int>& cw;
    const std::vector<unsigned>& info_pos;
    const std::vector<unsigned>& par_pos;
    size_t size() const { return src.size() + par_pos.size(); }
    int operator[](size_t i) const {
      if (i < src.size()) return src[i];
      return cw[ par_pos[i - src.size()] ];
    }
  } sys{src_bits_K, cw_bits_colmaj, info_pos, par_pos};

  const int M = std::max(0, N - punct_tail); // 17280
  os << "#frame " << frame_idx << "\n";
  struct Sub { const SysView& v; int M; auto operator[](size_t i) const { return v[i]; } size_t size() const { return (size_t)M; } };
  bits_to_hex(os, Sub{sys, M}, hex_msb_first);
  os << "\n";
}




namespace at   = aff3ct;
namespace tool = aff3ct::tools;

// ---------- math / channel ----------
static inline double Qfunc(double x) { return 0.5 * std::erfc(x * M_SQRT1_2); }
// Map Eb/N0(dB) -> BSC flip probability p = Q(sqrt(2 * Eb/N0))
static inline double snrdb_to_p(double snr_db)
{
  const double ebn0 = std::pow(10.0, snr_db / 10.0);
  return Qfunc(std::sqrt(2.0 * ebn0));
}
static inline int bsc_flip(int bit, float p, std::mt19937& rng, std::uniform_real_distribution<float>& U)
{ return (U(rng) < p) ? (bit ^ 1) : bit; }

// ---------- matrix & encoder helpers ----------
static void normalize_G_rows_or_throw(tool::Sparse_matrix& G, int K, int N)
{
  int Gr = (int)G.get_n_rows(), Gc = (int)G.get_n_cols();
  if      (Gr == K && Gc == N) { /* ok */ }
  else if (Gr == N && Gc == K)  { G = G.transpose(); }
  else throw std::runtime_error("G dims not KxN or NxK.");
  G = G.turn(tool::Matrix::Way::HORIZONTAL);
}

static void encode_with_G_rowwise(const tool::Sparse_matrix& G_in,
                                  int K, int N,
                                  const std::vector<int>& u,
                                  std::vector<int>& x)
{
  if ((int)u.size() != K) throw std::runtime_error("encode_with_G_rowwise: u.size()!=K");
  tool::Sparse_matrix G = G_in; normalize_G_rows_or_throw(G, K, N);
  x.assign(N, 0);
  for (int r = 0; r < K; ++r)
  {
    if ((u[(size_t)r] & 1) == 0) continue;
    for (auto c_raw : G.get_cols_from_row((size_t)r))
    {
      const int c = (int)c_raw;
      if (c < 0 || c >= N) throw std::runtime_error("encode_with_G_rowwise: col OOB");
      x[(size_t)c] ^= 1;
    }
  }
}

static void load_qc_build_H_G_and_sizes(const std::string& qc_path,
                                        tool::Sparse_matrix& H,
                                        tool::Sparse_matrix& G,
                                        std::vector<unsigned>& info_pos,
                                        int& K, int& N)
{
  H = tool::LDPC_matrix_handler::read(qc_path, nullptr, nullptr).turn(tool::Matrix::Way::HORIZONTAL);
  const int M = (int)H.get_n_rows(); (void)M; // expect 3072
  N = (int)H.get_n_cols();           // 17664
  K = N - M;                         // 14592
  G = tool::LDPC_matrix_handler::transform_H_to_G_identity(H, info_pos); // systematic, with info_pos
}

// Build parity position list = complement(info_pos), in ascending codeword index order.
static void build_parity_positions_from_info(const std::vector<unsigned>& info_pos,
                                             int N,
                                             std::vector<int>& par_pos_sorted)
{
  std::vector<uint8_t> is_info((size_t)N, 0);
  for (auto p : info_pos)
  {
    if ((int)p < 0 || (int)p >= N) throw std::runtime_error("info_pos entry OOB");
    is_info[(size_t)p] = 1;
  }
  par_pos_sorted.clear();
  par_pos_sorted.reserve(N - (int)info_pos.size());
  for (int i = 0; i < N; ++i)
    if (!is_info[(size_t)i]) par_pos_sorted.push_back(i);
}

static void build_puncture_mask_from_parity(const std::vector<int>& par_pos_sorted,
                                            int N,
                                            int puncture_bits,
                                            std::vector<uint8_t>& masked)
{
  masked.assign((size_t)N, 0);
  if (puncture_bits <= 0) return;
  if (puncture_bits > (int)par_pos_sorted.size())
    throw std::runtime_error("puncture_bits > number of parity bits");
  size_t start = par_pos_sorted.size() - (size_t)puncture_bits;
  for (size_t i = start; i < par_pos_sorted.size(); ++i)
    masked[(size_t)par_pos_sorted[i]] = 1;
}

// ---------- golden payload (payload MSB/LSB selectable) ----------
static void build_golden_payload_bits(std::vector<int>& u_bits, bool data_lsb)
{
  // 912 words: 0x0001..0x0390 => 912 * 16 = 14592 bits
  u_bits.assign(14592, 0);
  int idx = 0;
  for (int w = 1; w <= 0x0390; ++w)
  {
    if (!data_lsb) {
      // MSB-first inside each 16-bit word
      for (int b = 15; b >= 0; --b) {
        if (idx >= 14592) throw std::runtime_error("golden payload overflow");
        u_bits[(size_t)idx++] = (w >> b) & 1;
      }
    } else {
      // LSB-first inside each 16-bit word
      for (int b = 0; b < 16; ++b) {
        if (idx >= 14592) throw std::runtime_error("golden payload overflow");
        u_bits[(size_t)idx++] = (w >> b) & 1;
      }
    }
  }
  if (idx != 14592) throw std::runtime_error("golden payload size mismatch");
}

// ---------- test payload (payload MSB/LSB selectable) ----------
static void build_test_payload_bits(std::vector<int>& u_bits, bool data_lsb, int pat_num)
{
  // 912 words: 0x0001..0x0390 => 912 * 16 = 14592 bits
  u_bits.assign(14592, 0);
  int idx = 0;
  int pat_16;
  for (int w = 1; w <= 0x0390; ++w)
  {
    if (pat_num == 0) {
       
       if (w==17) pat_16 = 0x2222;
       else if (w==33) pat_16 = 0x3333;
       else pat_16 = 0;
    } 
    if (!data_lsb) {
      // MSB-first inside each 16-bit word
      for (int b = 15; b >= 0; --b) {
        if (idx >= 14592) throw std::runtime_error("golden payload overflow");
        u_bits[(size_t)idx++] = (pat_16 >> b) & 1;
      }
    } else {
      // LSB-first inside each 16-bit word
      for (int b = 0; b < 16; ++b) {
        if (idx >= 14592) throw std::runtime_error("golden payload overflow");
        u_bits[(size_t)idx++] = (pat_16 >> b) & 1;
      }
    }
  }
  if (idx != 14592) throw std::runtime_error("golden payload size mismatch");
}




// ---------- hex word helpers ----------
static void bits_to_words16_msb_first(const std::vector<int>& bits, std::vector<uint16_t>& w16)
{
  if (bits.size() % 16 != 0) throw std::runtime_error("bits_to_words16_msb_first: bits%16!=0");
  w16.clear(); w16.reserve(bits.size() / 16);
  for (size_t i = 0; i < bits.size(); i += 16)
  {
    uint16_t w = 0;
    for (int b = 0; b < 16; ++b) {
      //  std::cout<<"msb "<< bits[i+b] <<":"<<i<<":"<<b<<"\n" ;
        w = (uint16_t)((w << 1) | (bits[i + b] & 1));
    }    
    w16.push_back(w);
  }
}
static void bits_to_words16_lsb_first(const std::vector<int>& bits, std::vector<uint16_t>& w16)
{
  if (bits.size() % 16 != 0) throw std::runtime_error("bits_to_words16_lsb_first: bits%16!=0");
  w16.clear(); w16.reserve(bits.size() / 16);
  for (size_t i = 0; i < bits.size(); i += 16)
  {
    uint16_t w = 0;
    for (int b = 0; b < 16; ++b) {
      // std::cout<<"lsb "<< bits[i+b] <<":"<<i<<":"<<b<<"\n" ;
       w = (uint16_t)(w | ((bits[i + b] & 1) << b));
    }   
    w16.push_back(w);
  }
}
static void print_words_as_cpp_array(const char* name, const std::vector<uint16_t>& v)
{
  std::cout << "constexpr uint16_t " << name << "[" << v.size() << "] = {\n  ";
  for (size_t i = 0; i < v.size(); ++i)
  {
    std::cout << "0x" << std::hex << std::uppercase << v[i] << std::nouppercase << std::dec;
    if (i + 1 != v.size()) std::cout << ", ";
    if ((i + 1) % 8 == 0 && i + 1 != v.size()) std::cout << "\n  ";
  }
  std::cout << "\n};\n";
}
static void write_hex_words_stream(std::ostream& os,
                                   const std::vector<uint16_t>& v,
                                   int words_per_line = 8)
{
  for (size_t i=0;i<v.size();++i)
  {
    os << std::uppercase << std::hex << std::setw(4) << std::setfill('0') << v[i]
       << std::nouppercase << std::dec;
    if (i + 1 != v.size())
      os << ((words_per_line > 0 && ((i+1) % (size_t)words_per_line) == 0) ? "\n" : " ");
  }
  os << "\n";
}

// Load a flat list of 16-bit hex words; ignore lines starting with '#'.
static bool load_words16_list(const std::string& path, std::vector<uint16_t>& out)
{
  out.clear();
  std::ifstream ifs(path);
  if (!ifs) return false;
  std::string line;
  while (std::getline(ifs, line))
  {
    if (!line.empty() && line[0] == '#') continue;
    std::istringstream is(line);
    std::string tok;
    while (is >> tok)
    {
      std::string acc; for (char c: tok) if (std::isxdigit((unsigned char)c)) acc.push_back(c);
      if (acc.empty()) continue;
      uint16_t v = (uint16_t)std::stoul(acc, nullptr, 16);
      out.push_back(v);
    }
  }
  return !out.empty();
}
static void words16_to_bits_msb_first(const std::vector<uint16_t>& w16, std::vector<int>& bits)
{
  bits.clear(); bits.reserve(w16.size() * 16);
  for (auto w : w16)
    for (int b = 15; b >= 0; --b) bits.push_back((w >> b) & 1);
}
static void words16_to_bits_lsb_first(const std::vector<uint16_t>& w16, std::vector<int>& bits)
{
  bits.clear(); bits.reserve(w16.size() * 16);
  for (auto w : w16)
    for (int b = 0; b < 16; ++b) bits.push_back((w >> b) & 1);
}

// ---------- GOLDEN debugger: base [A|B] parity via GF(2) ----------
struct ParityGroup { int id; std::vector<int> bits; }; // 256 bits each

static std::vector<uint16_t>
pack_words16(const std::vector<int> &bits, bool msb_first_in_word)
{
  std::vector<uint16_t> out(bits.size()/16, 0);
  for (size_t w = 0; w < out.size(); ++w) {
    uint16_t val = 0;
    for (int b = 0; b < 16; ++b) {
      int bit = bits[w*16 + b] & 1;
      if (msb_first_in_word) val |= (bit ? (uint16_t)(1u << (15 - b)) : 0);
      else                   val |= (bit ? (uint16_t)(1u << b)        : 0);
    }
    out[w] = val;
  }
  return out;
}

// Build 12 parity groups by base split H=[A|B] (A: first K cols, B: last M cols).
// Solve B*p = A*u over GF(2), return p split into 12 groups of Z bits, group ids 57..68.
static std::vector<ParityGroup>
build_parity_groups_from_base_split(const tool::Sparse_matrix& H, int Z, const std::vector<int>& u_bits)
{
  const int M = (int)H.get_n_rows();          // 3072
  const int N = (int)H.get_n_cols();          // 17664
  const int K = N - M;                         // 14592
  if ((int)u_bits.size() != K) throw std::runtime_error("golden base-split: u_bits size != K");
  if (N % Z) throw std::runtime_error("golden base-split: N not multiple of Z");
  const int Gc = N / Z;                        // 69
  const int data_groups = K / Z;               // 57
  const int par_groups  = M / Z;               // 12
  if (data_groups + par_groups != Gc) throw std::runtime_error("golden base-split: group counts mismatch");

  // Build RHS y = A*u (size M) over GF(2)
  std::vector<uint8_t> y((size_t)M, 0);
  for (int r = 0; r < M; ++r)
  {
    const auto& row = H.get_cols_from_row((size_t)r);
    uint8_t acc = 0;
    for (auto c_raw : row)
    {
      int c = (int)c_raw;
      if (c < K) acc ^= (uint8_t)(u_bits[(size_t)c] & 1); // A*u
    }
    y[(size_t)r] = acc & 1;
  }

  // Build dense GF(2) augmented matrix [B | y] with width M+1
  const int W = M + 1;
  const int W64 = (W + 63) / 64;
  std::vector< std::vector<uint64_t> > Aaug((size_t)M, std::vector<uint64_t>((size_t)W64, 0));
  auto setbit = [&](std::vector<uint64_t>& row, int j){
    row[(size_t)(j >> 6)] |= (uint64_t)1 << (j & 63);
  };
  auto getbit = [&](const std::vector<uint64_t>& row, int j)->int{
    return (int)((row[(size_t)(j >> 6)] >> (j & 63)) & 1ull);
  };
  auto xorrow = [&](std::vector<uint64_t>& dst, const std::vector<uint64_t>& src){
    for (int w=0; w<W64; ++w) dst[(size_t)w] ^= src[(size_t)w];
  };

  // Fill B (cols K..N-1 => local 0..M-1)
  for (int r = 0; r < M; ++r)
  {
    const auto& row = H.get_cols_from_row((size_t)r);
    for (auto c_raw : row)
    {
      int c = (int)c_raw;
      if (c >= K) {
        int j = c - K; // col in B
        setbit(Aaug[(size_t)r], j);
      }
    }
    if (y[(size_t)r]) setbit(Aaug[(size_t)r], M); // append RHS in last column
  }

  // Gauss-Jordan over GF(2) to solve [B|y] -> [I|p]
  int pivot_row = 0;
  for (int col = 0; col < M; ++col)
  {
    int pr = -1;
    for (int r = pivot_row; r < M; ++r)
      if (getbit(Aaug[(size_t)r], col)) { pr = r; break; }
    if (pr < 0) throw std::runtime_error("golden base-split: B is singular at col " + std::to_string(col));
    if (pr != pivot_row) std::swap(Aaug[(size_t)pr], Aaug[(size_t)pivot_row]);

    for (int r = 0; r < M; ++r)
    {
      if (r == pivot_row) continue;
      if (getbit(Aaug[(size_t)r], col))
        xorrow(Aaug[(size_t)r], Aaug[(size_t)pivot_row]);
    }
    ++pivot_row;
  }

  // Extract solution p from last column
  std::vector<int> p((size_t)M, 0);
  for (int r = 0; r < M; ++r)
    p[(size_t)r] = getbit(Aaug[(size_t)r], M);

  // Split p into 12 groups of Z bits, corresponding to group ids 57..68
  std::vector<ParityGroup> out;
  out.reserve((size_t)par_groups);
  for (int g = 0; g < par_groups; ++g)
  {
    ParityGroup PG;
    PG.id = data_groups + g; // 57..68
    PG.bits.assign(p.begin() + g*Z, p.begin() + (g+1)*Z);
    out.push_back(std::move(PG));
  }
  return out;
}

// ---------- GOLDEN debugger mapping discovery ----------
struct GoldenMapping {
  bool found = false;
  bool msb_first = true;
  std::vector<int> order10;      // 10 full groups (ids)
  std::vector<int> order10_rev;  // 0=forward,1=reverse per group
  int half_group = -1;           // 11th group id (first 8 words)
  int half_rev   = 0;            // 0=forward,1=reverse
};

static std::vector<uint16_t>
pack_group_words16(const ParityGroup& G, bool msb_first, bool rev)
{
  std::vector<int> bits = G.bits;
  if (rev) std::reverse(bits.begin(), bits.end());
  return pack_words16(bits, msb_first);
}

static std::vector<uint16_t>
pack_group_words16_prefix8(const ParityGroup& G, bool msb_first, bool rev)
{
  auto all = pack_group_words16(G, msb_first, rev);
  return std::vector<uint16_t>(all.begin(), all.begin()+8);
}

static GoldenMapping
discover_parity_order(const std::vector<ParityGroup> &groupsZ,
                      const std::vector<uint16_t> &golden_168w)
{
  // Try both msb_first = 0/1, both rev per group, exact sequence: 10 full groups + first 8 words of one group
  for (int msb=0; msb<2; ++msb) {
    // Pre-render both revs for speed
    struct Rend { uint16_t w[16]; };
    std::vector<std::array<Rend,2>> R(groupsZ.size());
    for (size_t gi=0; gi<groupsZ.size(); ++gi) {
      for (int rb=0; rb<2; ++rb) {
        auto words = pack_group_words16(groupsZ[gi], /*msb_first=*/msb==1, /*rev=*/rb==1);
        for (int i=0;i<16;i++) R[gi][rb].w[i] = words[(size_t)i];
      }
    }
    auto match16 = [&](const Rend& r, size_t off){
      for (int i=0;i<16;i++) if (r.w[i] != golden_168w[off + (size_t)i]) return false; return true; };
    auto match8 = [&](const Rend& r, size_t off){
      for (int i=0;i<8;i++) if (r.w[i] != golden_168w[off + (size_t)i]) return false; return true; };

    // candidates for first group
    std::vector<std::pair<int,int>> first;
    for (size_t g=0; g<groupsZ.size(); ++g)
      for (int rb=0; rb<2; ++rb)
        if (match16(R[g][rb], 0)) first.emplace_back((int)g, rb);

    for (auto [g0, rb0] : first) {
      std::vector<char> used(groupsZ.size(), 0);
      used[(size_t)g0] = 1;
      GoldenMapping M; M.found=true; M.msb_first=(msb==1);
      M.order10.clear(); M.order10_rev.clear();
      M.order10.push_back(groupsZ[(size_t)g0].id); M.order10_rev.push_back(rb0);
      size_t off = 16;

      bool ok_path = true;
      for (int step=1; step<10 && ok_path; ++step) {
        bool found=false;
        for (size_t g=0; g<groupsZ.size() && !found; ++g) if (!used[g]) {
          for (int rb=0; rb<2 && !found; ++rb)
            if (match16(R[g][rb], off)) {
              found=true; used[g]=1; M.order10.push_back(groupsZ[g].id); M.order10_rev.push_back(rb);
            }
        }
        ok_path = found; off += 16;
      }
      if (!ok_path) continue;

      // half group (first 8 words)
      int ghalf=-1, rbh=-1;
      for (size_t g=0; g<groupsZ.size() && ghalf<0; ++g) if (!used[g]) {
        for (int rb=0; rb<2; ++rb)
          if (match8(R[g][rb], off)) { ghalf=(int)g; rbh=rb; break; }
      }
      if (ghalf<0) continue;

      M.half_group = groupsZ[(size_t)ghalf].id;
      M.half_rev   = rbh;
      return M;
    }
  }
  GoldenMapping M; M.found=false; return M;
}

// ---------- save/load discovered mapping ----------
static void save_golden_map(const std::string& path,
                            const GoldenMapping& M,
                            int N, int K, int Z)
{
  std::ofstream ofs(path);
  if (!ofs) throw std::runtime_error("cannot open --golden-map-save file");
  ofs << "#G9804_MAP v1\n";
  ofs << "N " << N << " K " << K << " Z " << Z << "\n";
  ofs << "MSB " << (M.msb_first ? 1 : 0) << "\n";
  ofs << "ORDER ";
  for (size_t i=0;i<M.order10.size();++i) ofs << M.order10[i] << " ";
  ofs << "| " << M.half_group << "\n";
  ofs << "REV ";
  for (size_t i=0;i<M.order10_rev.size();++i) ofs << M.order10_rev[i] << " ";
  ofs << "| " << M.half_rev << "\n";
}

static GoldenMapping load_golden_map(const std::string& path,
                                     int& N_m, int& K_m, int& Z_m)
{
  std::ifstream ifs(path);
  if (!ifs) throw std::runtime_error("cannot open --golden-map-load file");

  std::string line;
  if (!std::getline(ifs, line)) throw std::runtime_error("empty map file");
  if (line.rfind("#G9804_MAP", 0) != 0) throw std::runtime_error("bad golden map header");

  GoldenMapping M; M.found = true;

  if (!std::getline(ifs, line)) throw std::runtime_error("bad map file (NKZ)");
  {
    std::istringstream is(line);
    std::string k1,k2,k3;
    is >> k1 >> N_m >> k2 >> K_m >> k3 >> Z_m;
  }
  if (!std::getline(ifs, line)) throw std::runtime_error("bad map file (MSB)");
  {
    std::istringstream is(line);
    std::string k; int v=1; is >> k >> v; M.msb_first = (v != 0);
  }
  if (!std::getline(ifs, line)) throw std::runtime_error("bad map file (ORDER)");
  {
    std::istringstream is(line);
    std::string key; is >> key;
    M.order10.clear();
    for (int i=0;i<10;i++){ int v; is >> v; M.order10.push_back(v); }
    char pipe; is >> pipe; is >> M.half_group;
  }
  if (!std::getline(ifs, line)) throw std::runtime_error("bad map file (REV)");
  {
    std::istringstream is(line);
    std::string key; is >> key;
    M.order10_rev.clear();
    for (int i=0;i<10;i++){ int v; is >> v; M.order10_rev.push_back(v); }
    char pipe; is >> pipe; is >> M.half_rev;
  }
  return M;
}

// ---------- parity words serializers ----------
static void build_parity_words_168(const std::vector<ParityGroup>& par_groups,
                                   const GoldenMapping& M,
                                   std::vector<uint16_t>& words168)
{
  // Map: group id -> index
  std::vector<int> id2idx(70, -1);
  for (size_t gi=0; gi<par_groups.size(); ++gi) id2idx[(size_t)par_groups[gi].id] = (int)gi;

  words168.clear(); words168.reserve(168);
  // 10 full groups
  for (size_t i=0;i<M.order10.size();++i) {
    int gid = M.order10[i];
    int rev = M.order10_rev[i];
    auto w16 = pack_group_words16(par_groups[(size_t)id2idx[(size_t)gid]], M.msb_first, rev!=0);
    words168.insert(words168.end(), w16.begin(), w16.end());
  }
  // half group (first 8 words)
  {
    int gid = M.half_group;
    int rev = M.half_rev;
    auto w8 = pack_group_words16_prefix8(par_groups[(size_t)id2idx[(size_t)gid]], M.msb_first, rev!=0);
    words168.insert(words168.end(), w8.begin(), w8.end());
  }
}

// FULL 192 parity words: first 10 groups per mapping, then FULL half_group (all 16 words),
// then any remaining groups (typically just 68) in ascending id with rev=0.
static void build_parity_words_192(const std::vector<ParityGroup>& par_groups,
                                   const GoldenMapping& M,
                                   std::vector<uint16_t>& words192)
{
  std::vector<int> id2idx(70, -1);
  for (size_t gi=0; gi<par_groups.size(); ++gi) id2idx[(size_t)par_groups[gi].id] = (int)gi;

  words192.clear(); words192.reserve(192);
  std::vector<char> used(70, 0);

  // 10 full groups
  for (size_t i=0;i<M.order10.size();++i) {
    int gid = M.order10[i];
    int rev = M.order10_rev[i];
    auto w16 = pack_group_words16(par_groups[(size_t)id2idx[(size_t)gid]], M.msb_first, rev!=0);
    words192.insert(words192.end(), w16.begin(), w16.end());
    used[(size_t)gid] = 1;
  }
  // full half-group
  {
    int gid = M.half_group;
    int rev = M.half_rev;
    auto w16 = pack_group_words16(par_groups[(size_t)id2idx[(size_t)gid]], M.msb_first, rev!=0);
    words192.insert(words192.end(), w16.begin(), w16.end());
    used[(size_t)gid] = 1;
  }
  // remaining groups (e.g., just id=68), forward rev=0
  for (const auto& PG : par_groups) {
    int gid = PG.id;
    if (!used[(size_t)gid]) {
      auto w16 = pack_group_words16(PG, M.msb_first, /*rev=*/false);
      words192.insert(words192.end(), w16.begin(), w16.end());
      used[(size_t)gid] = 1;
    }
  }
  if (words192.size() != 192)
    throw std::runtime_error("build_parity_words_192: size != 192");
}

// Canonical Annex-IV mapping if none loaded/found.
static GoldenMapping default_canonical_map()
{
  GoldenMapping M;
  M.found     = true;
  M.msb_first = true; // MSB-first words
  M.order10   = {57,58,59,60,61,62,63,64,65,66};
  M.order10_rev.assign(10, 0); // forward
  M.half_group = 67;
  M.half_rev   = 0;
  return M;
}

// ---------- CLI ----------
static void usage(const char* argv0)
{
  std::cerr
    << "Usage:\n"
    << "  " << argv0 << " \n"
    << "      [--frames 50] [--mag 127] [--algo OMS] [--ite 10]\n"
    << "      [--p-start 0.02] [--p-end 0.000] [--p-step 0.002]\n"
    << "      [--snr-start 3.6<dB>] [--snr-end 5.6<dB>] [--snr-step 0.2<dB>]\n"
    << "      [--golden] [--golden-data-format msb|lsb]\n"
    << "      [--golden-compare <file>] [--golden-debug]\n"
    << "      [--golden-map-save <file>] [--golden-map-load <file>]\n"
    << "      [--emit-golden-const] [--Z 256]\n"
    << "      [--cw-out <file>] [--cw-data-format msb|lsb]\n"
    << "      [--dec-out <file>]\n"
    << "      [--enc-in <file>] [--enc-in-data-format msb|lsb]\n"
    << "      [--fx-bits 8] [--fx-frac 3] [--fx-beta N]\n"
    << "      [--fx-mode oms|nms] [--fx-alpha-num 220] [--fx-alpha-den 256]\n"
    << "      [--fx-llr-scale F]\n"
    << "      [--pattern  <pattern number with --golden>]\n";
}

// ---------- main ----------
int main(int argc, char** argv)
{
  if (argc < 2) { usage(argv[0]); return 1; }

  std::string qc_path = "g9804.qc"; //argv[1];
  int   frames  = 1;
  int   n_ite   = 1;
  float mag     = 255.0f;
  std::string algo = "NMS";

  // p-sweep
  float  p_start = 0.005f, p_end = 0.005f, p_step = 0.002f;
  // SNR(dB)-sweep (disabled unless any --snr-* provided)
  double snr_start = 3.6, snr_end = 5.6, snr_step = 0.2;
  bool use_snr = false;

  bool use_golden = false, emit_golden_const = false, golden_debug=false;
  std::string golden_data_format = "msb"; // payload words MSB-first by default
  std::string golden_compare_path;
  std::string map_load_path, map_save_path;
  int Z = 256;

  // codeword write / decode write options
  std::string cw_out_path = "test.enc";
  std::string cw_data_format = "msb";
  int cw_wpl = 16;
  std::string dec_out_path = "test.dec";
  std::string dec_in_path = "test.in";

  // encoder input options
  std::string enc_in_path;
  std::string enc_in_data_format = "msb"; // default; can override

  // Fixed-point decoder options
  bool use_fixed = true;
  g9804::QuantCfg qcfg;
  qcfg.bits = 13;
  qcfg.frac = 3;  // not-used
  qcfg.beta = 2;
  qcfg.use_oms = false;      // default OMS
  qcfg.alpha_num = 55;       // used if NMS (3/4)
  qcfg.alpha_den = 64;
  qcfg.llr_scale_hint = -1; // auto-compute if <0
  bool fx_llr_scale_user = true;
  
  //dbg dump
  std::string dump_dir = "dbg";         // empty = disabled
  bool        dump_enable = false;
  std::string dump_prefix_opt = "i_";  // if user sets --dump-prefix, we\u2019ll keep it

  bool cw_hex_msb_first = true; // default matches cw2bits_mem.py default
  
  std::string dump_info_pos_path;
  std::string dump_par_pos_path;   // all parity indices (ascending decoder order)
  std::string dump_punct_pos_path; // optional: last P parity indices (punctured set)
  int punct_P = 384;               // G.9804 default

  bool use_pat = false;
  int  pat_num = 0;
  bool bypass_bsc = false;
  bool no_punct = false;

  for (int i = 1; i < argc; ++i)
  {
    std::string a = argv[i];
    auto grabf = [&](float  &d){ if (i+1 < argc) d = std::stof(argv[++i]); };
    auto grabd = [&](double &d){ if (i+1 < argc) d = std::stod(argv[++i]); };
    auto grabi = [&](int    &d){ if (i+1 < argc) d = std::stoi(argv[++i]); };
    auto grabs = [&](std::string &s){ if (i+1 < argc) s = argv[++i]; };

    if (a == "--cw-out-endian" && i+1 < argc)
    {
      std::string v = argv[++i];
      if      (v == "msb") cw_hex_msb_first = true;
      else if (v == "lsb") cw_hex_msb_first = false;
      else { std::cerr << "Invalid --cw-out-endian (msb|lsb)\n"; /* keep default */ }
    }
    else if (a == "--dump-par-pos"   && i+1 < argc) dump_par_pos_path   = argv[++i];
    else if (a == "--dump-punct-pos" && i+1 < argc) dump_punct_pos_path = argv[++i];
    else if (a == "--punct-P"   && i+1 < argc) punct_P = std::stoi(argv[++i]);
    else if (a == "--dump-info-pos" && i+1 < argc) { dump_info_pos_path = argv[++i]; } 
    else if (a == "--dump-dir")   grabs(dump_dir); 
    else if (a == "--dump-enable") dump_enable = true;
    else if (a == "--use-snr") use_snr  = true; 
    else if (a == "--dump-prefix") grabs(dump_prefix_opt);
    else if (a == "--frames") grabi(frames);
    else if (a == "--mag")    grabf(mag);
//    else if (a == "--algo")   grabs(algo);
    else if (a == "--ite")    grabi(n_ite);

    else if (a == "--p-start") grabf(p_start);
    else if (a == "--p-end")   grabf(p_end);
    else if (a == "--p-step")  grabf(p_step);

    else if (a == "--snr-start") { grabd(snr_start); use_snr = true; }
    else if (a == "--snr-end")   { grabd(snr_end);   use_snr = true; }
    else if (a == "--snr-step")  { grabd(snr_step);  use_snr = true; }

    else if (a == "--golden")             use_golden = true;
    else if (a == "--golden-data-format") grabs(golden_data_format);
    else if (a == "--golden-compare")     grabs(golden_compare_path);
    else if (a == "--golden-debug")       golden_debug = true;
    else if (a == "--golden-map-save")    grabs(map_save_path);
    else if (a == "--golden-map-load")    grabs(map_load_path);
    else if (a == "--emit-golden-const")  emit_golden_const = true;
    else if (a == "--Z")                  grabi(Z);
    else if (a == "--pattern")            {grabi(pat_num); use_pat=true;} 
    else if (a == "--bypass-bsc")         { bypass_bsc=true; p_end=p_start; frames=1; n_ite=1;}
    else if (a == "--no-punct")           { no_punct=true;}
    
    else if (a == "--cw-out")             grabs(cw_out_path);
    else if (a == "--cw-data-format")     grabs(cw_data_format);
    else if (a == "--cw-wpl")             grabi(cw_wpl);
    else if (a == "--dec-out")            grabs(dec_out_path);
    else if (a == "--dec-in")             grabs(dec_in_path);

    else if (a == "--enc-in")             grabs(enc_in_path);
    else if (a == "--enc-in-data-format") grabs(enc_in_data_format);

    else if (a == "--fixed")              use_fixed = true;
    else if (a == "--fx-bits")            grabi(qcfg.bits);
//    else if (a == "--fx-frac")            grabi(qcfg.frac);
    else if (a == "--fx-beta")            grabi(qcfg.beta);
    else if (a == "--fx-mode")            { std::string m; grabs(m); qcfg.use_oms = (m!="nms"); }
    else if (a == "--fx-alpha-num")       grabi(qcfg.alpha_num);
    else if (a == "--fx-alpha-den")       grabi(qcfg.alpha_den);
    else if (a == "--fx-llr-scale")       { grabf(qcfg.llr_scale_hint); fx_llr_scale_user = true; }

    else { std::cerr << "Unknown option: " << a << "\n"; usage(argv[0]); return 1; }
  }


  try {
    // H, G, info positions
    tool::Sparse_matrix H, G;
    std::vector<unsigned> info_pos;
    int K=0, N=0;
    load_qc_build_H_G_and_sizes(qc_path, H, G, info_pos, K, N);
    
    // You already have: std::vector<unsigned> info_pos;  int N = 17664;
if (!dump_info_pos_path.empty())
{
  dump_info_pos_txt(info_pos, dump_info_pos_path, /*N=*/N);
  std::cerr << "[ok] wrote info_pos to " << dump_info_pos_path
            << " (" << info_pos.size() << " lines)\n";
}


    // Parity positions & puncturing mask (last 384 parity bits)
    std::vector<int> par_pos;
    build_parity_positions_from_info(info_pos, N, par_pos);
    if ((int)par_pos.size() != N - K) throw std::runtime_error("par_pos size mismatch");
    const int puncture_bits = 384;
    std::vector<uint8_t> masked;
    build_puncture_mask_from_parity(par_pos, N, puncture_bits, masked);

if (!dump_par_pos_path.empty())
{
  dump_idx_list_txt(par_pos, dump_par_pos_path);
  std::cerr << "[ok] wrote parity positions (" << par_pos.size()
            << ") to " << dump_par_pos_path << "\n";
}

// Dump punctured set (by convention: *last P* parity positions in decoder order)
if (!dump_punct_pos_path.empty())
{
  if (punct_P > (int)par_pos.size()) punct_P = (int)par_pos.size();
  std::vector<int> punct_idx(par_pos.end() - punct_P, par_pos.end());
  dump_idx_list_txt(punct_idx, dump_punct_pos_path);
  std::cerr << "[ok] wrote punctured parity positions (" << punct_idx.size()
            << ") to " << dump_punct_pos_path << "\n";
}



    // Decoders
    #if G9804_HAVE_FLOAT_WRAPPER
    g9804::LDPCDecoder<int,float> float_dec(qc_path, n_ite, algo, /*offset*/0.5f, /*norm*/1.0f);
    #endif 

    // Prepare fixed-point decoder if requested
    g9804::LDPCDecoderFixed<int,int16_t>* fixed_dec = nullptr;
    std::unique_ptr<g9804::LDPCDecoderFixed<int,int16_t>> fixed_holder;
    if (use_fixed)
    {
      if (!fx_llr_scale_user) {
        // Auto-scale: map |LLR|=mag to near ±Qmax after quantization.
        // Quant pipeline: x * llr_scale_hint * (1<<frac) -> clip to QMAX
        const int QMAX = (1 << (qcfg.bits - 1)) - 1;
        const float denom = (mag > 0.f) ? (mag * (float)(1 << qcfg.frac)) : (float)(1 << qcfg.frac);
        qcfg.llr_scale_hint = (denom > 0.f) ? (float)QMAX / denom : 1.f;
      }
      fixed_holder.reset(new g9804::LDPCDecoderFixed<int,int16_t>(qc_path, n_ite, qcfg));
      fixed_dec = fixed_holder.get();

      std::cout << "# FIXED enabled: bits="<<qcfg.bits    //<<" frac="<<qcfg.frac
                << " mode="<<(qcfg.use_oms?"OMS":"NMS")
                << (qcfg.use_oms? (" beta="+std::to_string(qcfg.beta))
                                 : (" alpha="+std::to_string(qcfg.alpha_num)+"/"+std::to_string(qcfg.alpha_den)))
                <<"\n";                 
              //  << " llr_scale="<< qcfg.llr_scale_hint << "\n";
    }
    
    
     // ---- Fixed-decoder dumps: enable & point to a directory ----
    if (dump_enable)
    {
      fixed_dec->set_dump_enable(true);
      fixed_dec->set_dump_dir(dump_dir);
      if (!dump_prefix_opt.empty())
        fixed_dec->set_dump_prefix(dump_prefix_opt);   // user-provided static prefix
      
      std::cout << "# Dump Enabled Dir=" << dump_dir <<", prefix="<< dump_prefix_opt << "\n";
    }  
    else
    {
      fixed_dec->set_dump_enable(false); // leaves your runtime unchanged if not enabled
    }


    // RNG & buffers
    std::mt19937 rng(0xDEADBEEF);
    std::uniform_int_distribution<int> bit01(0,1);
    std::uniform_real_distribution<float> U(0.f,1.f);

    std::vector<int>  u(K), v(N), rx(N), dec_bits;
    std::vector<float> llr(N);

    // Mapping to use for SERIALIZING parity (golden order) during this run
    GoldenMapping runtime_map = default_canonical_map(); // default
    if (!map_load_path.empty())
    {
      int N_m=0, K_m=0, Z_m=Z;
      runtime_map = load_golden_map(map_load_path, N_m, K_m, Z_m);
      if (N_m && (N_m != N || K_m != K || Z_m != Z))
        std::cerr << "# WARNING: map NKZ mismatch (map: N="<<N_m<<" K="<<K_m<<" Z="<<Z_m
                  <<", run: N="<<N<<" K="<<K<<" Z="<<Z<<") \u2014 continuing.\n";
    }

    // GOLDEN payload & debugger / emit constants (OPTIONAL)
    if (use_golden)
    {
      const bool payload_lsb = (golden_data_format == "lsb");
      if(!use_pat) build_golden_payload_bits(u, payload_lsb);
      else build_test_payload_bits(u, payload_lsb, pat_num);
      
      encode_with_G_rowwise(G, K, N, u, v);

      // Systematic sanity
      for (int r = 0; r < K; ++r)
      {
        const unsigned pos = info_pos[(size_t)r];
        if ((int)pos >= N) throw std::runtime_error("info_pos OOB");
        if ((v[(size_t)pos] & 1) != (u[(size_t)r] & 1))
          throw std::runtime_error("Systematic mismatch at info_pos[" + std::to_string(r) + "]");
      }

      // GOLDEN-DEBUG
      if (golden_debug)
      {
        if (golden_compare_path.empty())
          throw std::runtime_error("--golden-debug requires --golden-compare <file>");

        std::vector<uint16_t> doc168;
        if (!load_words16_list(golden_compare_path, doc168) || (int)doc168.size() < 168)
          throw std::runtime_error("Failed to load 168 words from --golden-compare file");

        auto par_groups_base = build_parity_groups_from_base_split(H, Z, u);
        GoldenMapping M = discover_parity_order(par_groups_base, doc168);

        if (!M.found) {
          std::cout << "# golden-debug: no mapping matched the provided 168 words.\n";
        } else {
          std::cout << "# golden-debug: MATCH FOUND\n";
          std::cout << "#   word packing: " << (M.msb_first ? "MSB-first" : "LSB-first") << "\n";
          std::cout << "#   parity group order (10 full groups + 1 half), F=forward, R=reverse:\n#     ";
          for (size_t i=0;i<M.order10.size();++i)
            std::cout << M.order10[i] << (M.order10_rev[i] ? "R":"F") << (i+1==M.order10.size()? "":" , ");
          std::cout << " | " << M.half_group << (M.half_rev ? "R":"F") << " (first 8 words)\n";

          if (!map_save_path.empty())
            save_golden_map(map_save_path, M, N, K, Z);

          runtime_map = M;

          // (optional) emit the matched 168 words
          if (emit_golden_const) {
            std::vector<uint16_t> g168;
            build_parity_words_168(par_groups_base, runtime_map, g168);
            std::cout << "# Golden parity (DISCOVERED mapping)\n";
            print_words_as_cpp_array("kGoldenParityWords168_tx_discovered", g168);
          }
        }
      }

      // Emit parity constants without re-discovery (optional)
      if (emit_golden_const && !golden_debug)
      {
        auto par_groups = build_parity_groups_from_base_split(H, Z, u);
        std::vector<uint16_t> words168;
        build_parity_words_168(par_groups, runtime_map, words168);

        std::cout << "# Golden parity ("
                  << (!map_load_path.empty() ? "USING LOADED MAP: " + map_load_path : "DEFAULT CANONICAL MAP")
                  << ")\n";
        print_words_as_cpp_array("kGoldenParityWords168_tx", words168);
      }
    }

    // Prepare encoder input frames from file (if provided)
    std::vector<std::vector<int>> enc_in_frames_bits; // each is K bits
    if (!enc_in_path.empty())
    {
      std::vector<uint16_t> all_words;
      if (!load_words16_list(enc_in_path, all_words))
        throw std::runtime_error("Failed to load --enc-in file");
      const size_t WORDS_PER_FRAME = (size_t)(K/16); // 912
      size_t total_frames = all_words.size() / WORDS_PER_FRAME;
      if (total_frames == 0)
        throw std::runtime_error("--enc-in does not contain a full frame (912 words)");
      enc_in_frames_bits.reserve(total_frames);
      for (size_t f = 0; f < total_frames; ++f)
      {
        std::vector<uint16_t> frame_w(all_words.begin() + f*WORDS_PER_FRAME,
                                      all_words.begin() + (f+1)*WORDS_PER_FRAME);
        std::vector<int> bits;
        if (enc_in_data_format == "lsb") words16_to_bits_lsb_first(frame_w, bits);
        else                             words16_to_bits_msb_first(frame_w, bits);
        if ((int)bits.size() != K) throw std::runtime_error("--enc-in frame size != K");
        enc_in_frames_bits.push_back(std::move(bits));
      }
      std::cout << "# Loaded " << enc_in_frames_bits.size() << " encoder input frame(s) from " << enc_in_path << "\n";
    }

    // If cw-out is requested, open file (truncate) and write per frame as we go
    std::ofstream cw_ofs;
    //if (!cw_out_path.empty())
    //{
     // cw_ofs.open(cw_out_path, std::ios::out | std::ios::trunc);
     // if (!cw_ofs) throw std::runtime_error("cannot open --cw-out file for writing");
     // std::cout << "# Writing TX codewords (golden order) to " << cw_out_path
     //           << " \u2014 per-frame 1080 words (912 data + 168 parity)\n";
   // }




    // If dec-out is requested, open file (truncate) and write per frame decoded codeword (1104 words)
    std::ofstream dec_ofs;
    if (!dec_out_path.empty())
    {
      dec_ofs.open(dec_out_path, std::ios::out | std::ios::trunc);
      if (!dec_ofs) throw std::runtime_error("cannot open --dec-out file for writing");
      std::cout << "# Writing DECODED codewords (golden order) to " << dec_out_path
                << " \u2014 per-frame 1104 words (912 data + 192 parity)\n";
    }

    auto write_tx_codeword_if_requested = [&](int frame_idx, const std::vector<int>& u_bits)
    {
      if (!cw_ofs) return; // not requested

      // Data words: MSB/LSB per --cw-data-format
      const bool cw_payload_msb = (cw_data_format != "lsb");
      std::vector<uint16_t> payload_words;
      if (cw_payload_msb) bits_to_words16_msb_first(u_bits, payload_words);
      else                bits_to_words16_lsb_first(u_bits, payload_words); // 912 words

      // Parity words (168 kept) using base-split groups + runtime mapping
      auto par_groups = build_parity_groups_from_base_split(H, Z, u_bits);
      std::vector<uint16_t> parity168;
      build_parity_words_168(par_groups, runtime_map, parity168); // 168 words

      // Concatenate: 1080 words (17280 bits)
      std::vector<uint16_t> cw_words;
      cw_words.reserve(payload_words.size() + parity168.size());
      cw_words.insert(cw_words.end(), payload_words.begin(), payload_words.end());
      cw_words.insert(cw_words.end(), parity168.begin(),   parity168.end());

      cw_ofs << "# frame " << frame_idx << "\n";
      write_hex_words_stream(cw_ofs, cw_words, cw_wpl);
      cw_ofs << "\n";
    };

    auto write_dec_codeword_if_requested = [&](int frame_idx, const std::vector<int>& u_hat_bits)
    {
      if (!dec_ofs) return; // not requested

      // Data words: MSB/LSB per --cw-data-format (same "format" as cw-out)
      const bool cw_payload_msb = (cw_data_format != "lsb");
      std::vector<uint16_t> payload_words;
      if (cw_payload_msb) bits_to_words16_msb_first(u_hat_bits, payload_words);
      else                bits_to_words16_lsb_first(u_hat_bits, payload_words); // 912 words

      // Parity words (FULL 192) using base-split groups + runtime mapping
      auto par_groups = build_parity_groups_from_base_split(H, Z, u_hat_bits);
      std::vector<uint16_t> parity192;
      build_parity_words_192(par_groups, runtime_map, parity192); // 192 words

      // Concatenate: 1104 words (17664 bits)
      std::vector<uint16_t> cw_words;
      cw_words.reserve(payload_words.size() + parity192.size());
      cw_words.insert(cw_words.end(), payload_words.begin(), payload_words.end());
      cw_words.insert(cw_words.end(), parity192.begin(),   parity192.end());

      dec_ofs << "# frame " << frame_idx << "\n";
      write_hex_words_stream(dec_ofs, cw_words, cw_wpl);
      //write_hex_words_stream(dec_ofs, payload_words, cw_wpl);
      dec_ofs << "\n";
    };

    // Header banner
    std::cout << "# N="<<N<<" K="<<K<<" decoder="<<(use_fixed? "FIXED":"FLOAT")
              << " algo="<< (use_fixed? (qcfg.use_oms? "OMS":"NMS") : algo)
              << " ite="<<n_ite<<" |LLR|="<<mag
              << (use_snr? " (SNR sweep)":" (p sweep)") << "\n";
    if (use_snr)
      std::cout << "SNR_dB, p, BER_in_no_punct, BER_in_with_punct, BER_out\n";
    else
      std::cout << "p, BER_in_no_punct, BER_in_with_punct, BER_out\n";

    int run_time= 0;
    
    
    bool cw_append = false;
    std::unique_ptr<std::ofstream> cw_out;
if (!cw_out_path.empty()) {
  std::ios::openmode mode = std::ios::out | (cw_append ? std::ios::app : std::ios::trunc);
  cw_out = std::make_unique<std::ofstream>(cw_out_path, mode);
  if (!*cw_out) throw std::runtime_error("cannot open --cw-out file: " + cw_out_path);
}
    

    
    std::unique_ptr<std::ofstream> dec_in;
if (!dec_in_path.empty()) {
  std::ios::openmode mode = std::ios::out | (cw_append ? std::ios::app : std::ios::trunc);
  dec_in = std::make_unique<std::ofstream>(dec_in_path, mode);
  if (!*dec_in) throw std::runtime_error("cannot open --dec_in file: " + dec_in_path);
}
        

    auto run_point = [&](double p, double snr_db_opt, bool print_snr)
    {
      uint64_t err_in_no_punct=0, tot_in_no_punct=0, err_out=0, tot_out=0;
      double   err_in_with_punct=0.0;
      uint64_t tot_in_with_punct=0;

      for (int f_id = 0; f_id < frames; ++f_id)
      {
      
      
      

      
      
      
      
      
        // Source (golden / enc-in / random)
        if (use_golden) {
          // keep u as built earlier
        } else if (!enc_in_frames_bits.empty() && (size_t)f_id < enc_in_frames_bits.size()) {
          u = enc_in_frames_bits[(size_t)f_id];
        } else {
          for (int i = 0; i < K; ++i) u[(size_t)i] = bit01(rng);
        }

        //std::cout<<"u: ";
        //for (int i = 0; i < 16; ++i) std::cout<<u[(size_t)i];
        //std::cout<<"\n";
        
        
        // Encode to codeword v (for channel + metrics)
        encode_with_G_rowwise(G, K, N, u, v);

      
if (!cw_out_path.empty() & run_time==0)
{
  // Build the frame\u2019s codeword bits in decoder order (col-major).
  // If you already have that order, just assign; otherwise remap from row-major.
  //std::vector<uint8_t> cw_colmaj; // size N (Z*C)
  //const bool your_bits_are_rowmajor = false; // set true if your buffer uses idx = z*C + col
  //to_decoder_colmajor(v, cw_colmaj, /*Z=*/ Z, /*C=*/ N/Z, your_bits_are_rowmajor);

  // Append to file with #frame headers
  //std::ofstream f(cw_out_path, std::ios::app);
  //if (!f) throw std::runtime_error("cannot open --cw-out file: " + cw_out_path);

  cwout_write_frame(*cw_out,
                    /*frame_idx=*/f_id,
                    /*cw_bits_colmaj=*/ v,  //cw_colmaj,
                    /*punct_tail =*/0,
                    /*hex_msb_first=*/cw_hex_msb_first);
                    
  // write_tx_codeword_if_requested(f_id, v);                 
}

      

      

        // --- Write TX codeword of THIS frame (golden order, 17280 bits) ---
        //write_tx_codeword_if_requested(f, v);

        // Channel (BSC)
        rx = v;
        
        if(!bypass_bsc) {
            for (int i = 0; i < N; ++i) {
               rx[(size_t)i] = bsc_flip(v[(size_t)i], (float)p, rng, U);                
            }
        }

      
if (!dec_in_path.empty() & run_time==0)
{
  
  cwout_write_frame(*dec_in,
                    /*frame_idx=*/f_id,
                    /*cw_bits_colmaj=*/ rx,  //cw_colmaj,
                    /*punct_tail =*/0,
                    /*hex_msb_first=*/cw_hex_msb_first);
                    
  // write_tx_codeword_if_requested(dec_in, rx);                  
}


         //std::cout<<"v: ";
         //for (int i = 0; i < 16; ++i) std::cout<<v[(size_t)i];
         //std::cout<<"\n";
        
         //std::cout<<"rx:";
         //for (int i = 0; i < 16; ++i) std::cout<<rx[(size_t)i];
         //std::cout<<"\n";
        
        // Input BERs (without/with puncturing)
        uint64_t e_un=0, t_un=0;
        for (int i = 0; i < N; ++i)
          if (!masked[(size_t)i]) { if (rx[(size_t)i] != v[(size_t)i]) ++e_un; ++t_un; }
        err_in_no_punct += e_un;  tot_in_no_punct += t_un;
        err_in_with_punct += double(e_un) + 0.5 * double(puncture_bits);
        tot_in_with_punct += (uint64_t)N;
        
        
        //dump init
        if (dump_enable && !dump_dir.empty() && dump_prefix_opt.empty())
        {
            std::ostringstream os;
            os << 'f' << std::setfill('0') << std::setw(4) << f_id << '_';  // e.g., f0007_
            fixed_dec->set_dump_prefix(os.str());
        }
        
        
        
        int m_cnt = 0;
        // LLRs (punctured = 0)
        
          for (int i = 0; i < N; ++i) {
           
           if(!no_punct) llr[(size_t)i] = masked[(size_t)i] ? 0.0f : (rx[(size_t)i] ? -mag : +mag);
           else llr[(size_t)i] = rx[(size_t)i] ? -mag : +mag;
           
          }
           
         //std::cout<<"llr:";
         //for (int i = 0; i < 16; ++i) std::cout<<llr[(size_t)i]<<" ";
         //std::cout<<"\n";
         // std::cout<<"----------------------------------------------\n";                           

        // Decode (choose path)
        dec_bits.clear();
        if (use_fixed) {
          fixed_dec->decode(llr, dec_bits); // int hard bits (K)
        } else {
          //(void)float_dec.decode(llr, dec_bits); // int hard bits (K)
        }

        // Output BER on K information bits (u vs dec_bits)
        if ((int)dec_bits.size() != K)
          throw std::runtime_error("Decoder returned K' != K.");
        for (int i = 0; i < K; ++i)
          if ((dec_bits[(size_t)i] & 1) != (u[(size_t)i] & 1)) ++err_out;
        tot_out += (uint64_t)K;

        // --- Write DECODED codeword of THIS frame (golden order, FULL parity, 17664 bits) ---
        write_dec_codeword_if_requested(f_id, dec_bits);
      }

      run_time++;
 
      const double ber_in_no_punct   = tot_in_no_punct   ? double(err_in_no_punct)/double(tot_in_no_punct) : 0.0;
      const double ber_in_with_punct = tot_in_with_punct ?        (err_in_with_punct)/double(tot_in_with_punct) : 0.0;
      const double ber_out           = tot_out           ? double(err_out)/double(tot_out) : 0.0;

      if (print_snr)
        std::cout << snr_db_opt << ", " << p << ", " << ber_in_no_punct << ", " << ber_in_with_punct << ", " << ber_out << "\n";
      else
        std::cout << p << ", " << ber_in_no_punct << ", " << ber_in_with_punct << ", " << ber_out << "\n";
    };

    // Sweep
    if (use_snr)
    {
      const bool forward = (snr_start <= snr_end);
      auto done = [&](double s){ return forward ? (s > snr_end + 1e-12) : (s < snr_end - 1e-12); };
      const double step = forward ? snr_step : -snr_step;

      for (double snr_db = snr_start; !done(snr_db); snr_db += step)
      {
        double p = snrdb_to_p(snr_db);
        if (p < 0.0) p = 0.0; if (p > 0.5) p = 0.5;
        run_point(p, snr_db, /*print_snr=*/true);
      }
    }
    else
    {
      const bool forward = (p_start <= p_end);
      auto done = [&](double p){ return forward ? (p > p_end + 1e-12) : (p < p_end - 1e-12); };
      const double step = forward ? p_step : -p_step;

      for (double p = p_start; !done(p); p += step)
      {
        if (p < 0.0) p = 0.0; if (p > 0.5) p = 0.5;
        run_point(p, /*snr_db_opt=*/0.0, /*print_snr=*/false);
      }
    }
  }
  catch (const std::exception& e) {
    std::cerr << "ERROR: " << e.what() << "\n";
    return 2;
  }
  return 0;
}
