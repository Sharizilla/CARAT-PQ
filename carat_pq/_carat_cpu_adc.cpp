// Pure C++17 AVX2/FMA/F16C + OpenMP CPU kernel for CARAT-PQ Single-Table Bilinear ADC.
// Supports both FP32 and hardware F16C FP16 static norm tables plus zero-overhead stage profiling.

#include <algorithm>
#include <cmath>
#include <cstdint>
#include <cstring>
#if defined(__F16C__)
#include <immintrin.h>
#endif
#include <utility>
#include <vector>
#include <omp.h>

namespace {

inline float load_norm_val(const float* ptr, int idx) {
    return ptr[idx];
}

inline float load_norm_val(const uint16_t* ptr, int idx) {
#if defined(__F16C__)
    return _cvtsh_ss(ptr[idx]);
#else
    const uint16_t h = ptr[idx];
    const uint32_t sign = static_cast<uint32_t>(h & 0x8000u) << 16;
    const uint32_t exp = (h >> 10) & 0x1Fu;
    const uint32_t mant = h & 0x03FFu;
    uint32_t f_bits = 0;
    if (exp == 0) {
        if (mant == 0) {
            f_bits = sign;
        } else {
            float sub = static_cast<float>(mant) * (1.0f / 16777216.0f);
            return (sign != 0) ? -sub : sub;
        }
    } else if (exp == 31) {
        f_bits = sign | 0x7F800000u | (mant << 13);
    } else {
        f_bits = sign | ((exp + 112u) << 23) | (mant << 13);
    }
    float out = 0.0f;
    std::memcpy(&out, &f_bits, sizeof(float));
    return out;
#endif
}

template <typename NormT, bool ProfileStages>
void carat_cpu_search_impl(
    const float* __restrict__ q1,
    const float* __restrict__ nu_native,
    const float* __restrict__ h_cells,
    const float* __restrict__ W_glob_rot,
    const float* __restrict__ pq_cb,
    const NormT* __restrict__ S_lut,
    const int64_t* __restrict__ cell_offsets,
    const int64_t* __restrict__ flat_ids,
    const uint8_t* __restrict__ flat_codes,
    int nq,
    int d0,
    int d1,
    int Kc,
    int M,
    int nprobe,
    int topk,
    float norm_eps,
    int num_threads,
    float* __restrict__ out_scores,
    int64_t* __restrict__ out_ids,
    double* __restrict__ stage_accum // [3]: route_s, table_s, scan_s (thread-summed)
) {
    if (nq <= 0 || topk <= 0 || d0 <= 0 || d1 <= 0 || Kc <= 0 || M <= 0 || (d0 % M != 0)) {
        return;
    }
    const int B_pq = 256;
    const int d_sub = d0 / M;
    const int nprobe_eff = std::max(1, std::min(nprobe, Kc));
    const int lut_stride = M * B_pq;
    const int eff_threads = (num_threads > 0) ? num_threads : omp_get_max_threads();

    double sum_route = 0.0;
    double sum_table = 0.0;
    double sum_scan = 0.0;

    #pragma omp parallel num_threads(eff_threads) reduction(+:sum_route, sum_table, sum_scan)
    {
        std::vector<std::pair<float, int>> cell_scores(Kc);
        std::vector<float> u_glob(d0);
        std::vector<float> lut_res(lut_stride);
        // Min-heap comparator: worse candidate (smaller score, or larger doc ID on tie) stays at heap_buf.front()
        auto min_cmp = [](const std::pair<float, int64_t>& a, const std::pair<float, int64_t>& b) {
            return (a.first != b.first) ? (a.first > b.first) : (a.second < b.second);
        };
        std::vector<std::pair<float, int64_t>> heap_buf;
        heap_buf.reserve(topk + 1);

        #pragma omp for schedule(dynamic, 4)
        for (int qi = 0; qi < nq; ++qi) {
            double t0 = 0.0, t1 = 0.0, t2 = 0.0;
            if constexpr (ProfileStages) {
                t0 = omp_get_wtime();
            }
            const float* q = q1 + static_cast<size_t>(qi) * d1;

            // 1. Native R^{d1} Coarse Voronoi Routing
            for (int c = 0; c < Kc; ++c) {
                const float* nu = nu_native + static_cast<size_t>(c) * d1;
                float acc = 0.0f;
                #pragma omp simd reduction(+:acc)
                for (int j = 0; j < d1; ++j) {
                    acc += q[j] * nu[j];
                }
                cell_scores[c] = {acc, c};
            }
            if (nprobe_eff < Kc) {
                std::nth_element(
                    cell_scores.begin(),
                    cell_scores.begin() + nprobe_eff,
                    cell_scores.end(),
                    [](const std::pair<float, int>& a, const std::pair<float, int>& b) {
                        return (a.first != b.first) ? (a.first > b.first) : (a.second < b.second);
                    }
                );
            }
            if constexpr (ProfileStages) {
                t1 = omp_get_wtime();
                sum_route += (t1 - t0);
            }

            // 2. Compute u_glob = q @ W_glob_rot & ONE Single M x 256 Residual ADC Table
            std::fill(u_glob.begin(), u_glob.end(), 0.0f);
            for (int j = 0; j < d1; ++j) {
                const float qj = q[j];
                const float* w_row = W_glob_rot + static_cast<size_t>(j) * d0;
                #pragma omp simd
                for (int k = 0; k < d0; ++k) {
                    u_glob[k] += qj * w_row[k];
                }
            }
            for (int m = 0; m < M; ++m) {
                const float* u_sub = u_glob.data() + m * d_sub;
                const float* cb_m = pq_cb + static_cast<size_t>(m) * (B_pq * d_sub);
                float* lut_m = lut_res.data() + m * B_pq;
                for (int b = 0; b < B_pq; ++b) {
                    const float* e_mb = cb_m + b * d_sub;
                    float s = 0.0f;
                    #pragma omp simd reduction(+:s)
                    for (int r = 0; r < d_sub; ++r) {
                        s += u_sub[r] * e_mb[r];
                    }
                    lut_m[b] = s;
                }
            }
            if constexpr (ProfileStages) {
                t2 = omp_get_wtime();
                sum_table += (t2 - t1);
            }

            // 3. Scan Probed Inverted Lists with L2-Cached Dual Table Lookup
            heap_buf.clear();
            float kth_floor = -1e30f;
            int64_t kth_id = -1;

            for (int pi = 0; pi < nprobe_eff; ++pi) {
                const int cid = cell_scores[pi].second;
                const int64_t st = cell_offsets[cid];
                const int64_t ed = cell_offsets[cid + 1];
                if (ed <= st) continue;

                const float* hc = h_cells + static_cast<size_t>(cid) * d1;
                float base_dot = 0.0f;
                #pragma omp simd reduction(+:base_dot)
                for (int j = 0; j < d1; ++j) {
                    base_dot += q[j] * hc[j];
                }

                const NormT* S_c = (S_lut != nullptr) ? (S_lut + static_cast<size_t>(cid) * lut_stride) : nullptr;

                for (int64_t pos = st; pos < ed; ++pos) {
                    const uint8_t* code = flat_codes + pos * M;
                    float num = base_dot;
                    float sc;
                    if (S_c != nullptr) {
                        float norm2 = 0.0f;
                        for (int m = 0; m < M; ++m) {
                            const int idx = m * B_pq + static_cast<int>(code[m]);
                            num += lut_res[idx];
                            norm2 += load_norm_val(S_c, idx);
                        }
                        sc = num / std::sqrt(norm2 > norm_eps ? norm2 : norm_eps);
                    } else {
                        for (int m = 0; m < M; ++m) {
                            num += lut_res[m * B_pq + static_cast<int>(code[m])];
                        }
                        sc = num;
                    }

                    const int64_t doc_id = flat_ids[pos];
                    if (static_cast<int>(heap_buf.size()) < topk) {
                        heap_buf.emplace_back(sc, doc_id);
                        if (static_cast<int>(heap_buf.size()) == topk) {
                            std::make_heap(heap_buf.begin(), heap_buf.end(), min_cmp);
                            kth_floor = heap_buf.front().first;
                            kth_id = heap_buf.front().second;
                        }
                    } else if ((sc > kth_floor) || (sc == kth_floor && doc_id < kth_id)) {
                        std::pop_heap(heap_buf.begin(), heap_buf.end(), min_cmp);
                        heap_buf.back() = {sc, doc_id};
                        std::push_heap(heap_buf.begin(), heap_buf.end(), min_cmp);
                        kth_floor = heap_buf.front().first;
                        kth_id = heap_buf.front().second;
                    }
                }
            }

            std::sort(
                heap_buf.begin(),
                heap_buf.end(),
                [](const std::pair<float, int64_t>& a, const std::pair<float, int64_t>& b) {
                    return (a.first != b.first) ? (a.first > b.first) : (a.second < b.second);
                }
            );
            float* os_row = out_scores + static_cast<size_t>(qi) * topk;
            int64_t* oi_row = out_ids + static_cast<size_t>(qi) * topk;
            const int filled = static_cast<int>(heap_buf.size());
            for (int k = 0; k < filled; ++k) {
                os_row[k] = heap_buf[k].first;
                oi_row[k] = heap_buf[k].second;
            }
            for (int k = filled; k < topk; ++k) {
                os_row[k] = -1e9f;
                oi_row[k] = -1;
            }
            if constexpr (ProfileStages) {
                sum_scan += (omp_get_wtime() - t2);
            }
        }
    }

    if constexpr (ProfileStages) {
        if (stage_accum != nullptr) {
            stage_accum[0] = sum_route;
            stage_accum[1] = sum_table;
            stage_accum[2] = sum_scan;
        }
    }
}

}  // namespace

extern "C" {

void carat_cpu_search_single_table(
    const float* __restrict__ q1,
    const float* __restrict__ nu_native,
    const float* __restrict__ h_cells,
    const float* __restrict__ W_glob_rot,
    const float* __restrict__ pq_cb,
    const float* __restrict__ S_lut,
    const int64_t* __restrict__ cell_offsets,
    const int64_t* __restrict__ flat_ids,
    const uint8_t* __restrict__ flat_codes,
    int nq, int d0, int d1, int Kc, int M, int nprobe, int topk, float norm_eps, int num_threads,
    float* __restrict__ out_scores,
    int64_t* __restrict__ out_ids
) {
    carat_cpu_search_impl<float, false>(
        q1, nu_native, h_cells, W_glob_rot, pq_cb, S_lut,
        cell_offsets, flat_ids, flat_codes,
        nq, d0, d1, Kc, M, nprobe, topk, norm_eps, num_threads,
        out_scores, out_ids, nullptr
    );
}

void carat_cpu_search_single_table_fp16(
    const float* __restrict__ q1,
    const float* __restrict__ nu_native,
    const float* __restrict__ h_cells,
    const float* __restrict__ W_glob_rot,
    const float* __restrict__ pq_cb,
    const uint16_t* __restrict__ S_lut_fp16,
    const int64_t* __restrict__ cell_offsets,
    const int64_t* __restrict__ flat_ids,
    const uint8_t* __restrict__ flat_codes,
    int nq, int d0, int d1, int Kc, int M, int nprobe, int topk, float norm_eps, int num_threads,
    float* __restrict__ out_scores,
    int64_t* __restrict__ out_ids
) {
    carat_cpu_search_impl<uint16_t, false>(
        q1, nu_native, h_cells, W_glob_rot, pq_cb, S_lut_fp16,
        cell_offsets, flat_ids, flat_codes,
        nq, d0, d1, Kc, M, nprobe, topk, norm_eps, num_threads,
        out_scores, out_ids, nullptr
    );
}

void carat_cpu_profile_single_table(
    const float* __restrict__ q1,
    const float* __restrict__ nu_native,
    const float* __restrict__ h_cells,
    const float* __restrict__ W_glob_rot,
    const float* __restrict__ pq_cb,
    const float* __restrict__ S_lut,
    const int64_t* __restrict__ cell_offsets,
    const int64_t* __restrict__ flat_ids,
    const uint8_t* __restrict__ flat_codes,
    int nq, int d0, int d1, int Kc, int M, int nprobe, int topk, float norm_eps, int num_threads,
    float* __restrict__ out_scores,
    int64_t* __restrict__ out_ids,
    double* __restrict__ stage_accum
) {
    carat_cpu_search_impl<float, true>(
        q1, nu_native, h_cells, W_glob_rot, pq_cb, S_lut,
        cell_offsets, flat_ids, flat_codes,
        nq, d0, d1, Kc, M, nprobe, topk, norm_eps, num_threads,
        out_scores, out_ids, stage_accum
    );
}

void carat_cpu_profile_single_table_fp16(
    const float* __restrict__ q1,
    const float* __restrict__ nu_native,
    const float* __restrict__ h_cells,
    const float* __restrict__ W_glob_rot,
    const float* __restrict__ pq_cb,
    const uint16_t* __restrict__ S_lut_fp16,
    const int64_t* __restrict__ cell_offsets,
    const int64_t* __restrict__ flat_ids,
    const uint8_t* __restrict__ flat_codes,
    int nq, int d0, int d1, int Kc, int M, int nprobe, int topk, float norm_eps, int num_threads,
    float* __restrict__ out_scores,
    int64_t* __restrict__ out_ids,
    double* __restrict__ stage_accum
) {
    carat_cpu_search_impl<uint16_t, true>(
        q1, nu_native, h_cells, W_glob_rot, pq_cb, S_lut_fp16,
        cell_offsets, flat_ids, flat_codes,
        nq, d0, d1, Kc, M, nprobe, topk, norm_eps, num_threads,
        out_scores, out_ids, stage_accum
    );
}

}  // extern "C"
