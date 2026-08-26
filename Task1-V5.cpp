// Muhammad Adeel
// 23i-0739
//Assignmnet#2
// Part D

#include <iostream>
#include <vector>
#include <fstream>
#include <algorithm>
#include <sstream>
#include <chrono>
#include <immintrin.h>
#include <omp.h>
using namespace std;

long long find_common_nodes_sortedlists(
    const vector<int>& A, int start_A,
    const vector<int>& B, int start_B)
{
    long long count = 0;
    int i = start_A;
    int j = start_B;
    int size_A = (int)A.size();
    int size_B = (int)B.size();

    while (i + 8 <= size_A && j + 8 <= size_B)
    {
        __m256i va = _mm256_loadu_si256((__m256i*)&A[i]);
        __m256i vb = _mm256_loadu_si256((__m256i*)&B[j]);
        __m256i vb_swap = _mm256_permute2x128_si256(vb, vb, 0x01);

        __m256i cmp0 = _mm256_cmpeq_epi32(va, vb);
        __m256i rot1 = _mm256_alignr_epi8(vb_swap, vb, 4);
        __m256i cmp1 = _mm256_cmpeq_epi32(va, rot1);
        __m256i rot2 = _mm256_alignr_epi8(vb_swap, vb, 8);
        __m256i cmp2 = _mm256_cmpeq_epi32(va, rot2);
        __m256i rot3 = _mm256_alignr_epi8(vb_swap, vb, 12);
        __m256i cmp3 = _mm256_cmpeq_epi32(va, rot3);
        __m256i cmp4 = _mm256_cmpeq_epi32(va, vb_swap);
        __m256i rot5 = _mm256_alignr_epi8(vb, vb_swap, 4);
        __m256i cmp5 = _mm256_cmpeq_epi32(va, rot5);
        __m256i rot6 = _mm256_alignr_epi8(vb, vb_swap, 8);
        __m256i cmp6 = _mm256_cmpeq_epi32(va, rot6);
        __m256i rot7 = _mm256_alignr_epi8(vb, vb_swap, 12);
        __m256i cmp7 = _mm256_cmpeq_epi32(va, rot7);

        __m256i tmp1 = _mm256_or_si256(cmp0, cmp1);
        __m256i tmp2 = _mm256_or_si256(cmp2, cmp3);
        __m256i tmp3 = _mm256_or_si256(cmp4, cmp5);
        __m256i tmp4 = _mm256_or_si256(cmp6, cmp7);
        __m256i final_mask =
            _mm256_or_si256(_mm256_or_si256(tmp1, tmp2),
                            _mm256_or_si256(tmp3, tmp4));

        int mask = _mm256_movemask_epi8(final_mask);
        count += __builtin_popcount((unsigned)mask) / 4;

        int last_A = A[i + 7];
        int last_B = B[j + 7];

        if (last_A <= last_B) i += 8;
        if (last_A >= last_B) j += 8;
    }

    while (i < size_A && j < size_B)
    {
        if (A[i] < B[j]) i++;
        else if (A[i] > B[j]) j++;
        else { count++; i++; j++; }
    }

    return count;
}

void run_dataset(string filename, int num_threads)
{
    ifstream file(filename.c_str());
    if (!file) {
        cout << "Error opening " << filename << endl;
        return;
    }

    vector<pair<int,int> > edges;
    int u, v;
    int maximum_node = 0;
    string line;

    while (getline(file, line)) {
        if (line.empty() || line[0] == '#') continue;
        stringstream ss(line);
        ss >> u >> v;
        if (u == v) continue;
        if (u > v) swap(u, v);
        edges.push_back(make_pair(u, v));
        maximum_node = max(maximum_node, max(u, v));
    }
    file.close();

    int n = maximum_node + 1;

    sort(edges.begin(), edges.end());
    edges.erase(unique(edges.begin(), edges.end()), edges.end());
    int size_edge = edges.size();

    vector<vector<int> > adj(n);
    for (int i = 0; i < size_edge; i++) {
        adj[edges[i].first].push_back(edges[i].second);
        adj[edges[i].second].push_back(edges[i].first);
    }
    for (int i = 0; i < n; i++)
        sort(adj[i].begin(), adj[i].end());

    omp_set_num_threads(num_threads);

    cout << "======================================" << endl;
    cout << "Dataset : " << filename << endl;
    cout << "Threads : " << num_threads << endl;
    cout << "Nodes   : " << n << endl;
    cout << "Edges   : " << size_edge << endl;

    // --- Combination 1 ---
    long long count1 = 0;
    chrono::high_resolution_clock::time_point t1 =
        chrono::high_resolution_clock::now();

    #pragma omp parallel for schedule(dynamic,16) reduction(+:count1)
    for (int u = 0; u < n; u++) {
        for (int i = 0; i < (int)adj[u].size(); i++) {
            int v = adj[u][i];
            if (v <= u) continue;

            int startU =
                upper_bound(adj[u].begin(), adj[u].end(), v)
                - adj[u].begin();

            int startV =
                upper_bound(adj[v].begin(), adj[v].end(), u)
                - adj[v].begin();

            count1 += find_common_nodes_sortedlists(
                        adj[u], startU,
                        adj[v], startV);
        }
    }

    chrono::high_resolution_clock::time_point t2 =
        chrono::high_resolution_clock::now();
    chrono::duration<double> d1 = t2 - t1;

    cout << "\nCombination 1: AVX2 + OpenMP Threads" << endl;
    cout << "Triangles: " << count1 << endl;
    cout << "Time (s): " << d1.count() << endl;

    // --- Combination 2 ---
    long long count2 = 0;
    chrono::high_resolution_clock::time_point t3 =
        chrono::high_resolution_clock::now();

    #pragma omp parallel reduction(+:count2)
    {
        vector<int> mark(n, 0);

        #pragma omp for schedule(dynamic,16)
        for (int u = 0; u < n; u++) {

            for (int i = 0; i < (int)adj[u].size(); i++)
                if (adj[u][i] > u)
                    mark[adj[u][i]] = 1;

            for (int i = 0; i < (int)adj[u].size(); i++) {
                int v = adj[u][i];
                if (v <= u) continue;

                int start_k =
                    upper_bound(adj[v].begin(), adj[v].end(), v)
                    - adj[v].begin();

                long long temp = 0;
                const int* nb = adj[v].data();
                int sz = (int)adj[v].size();

                #pragma omp simd reduction(+:temp)
                for (int k = start_k; k < sz; k++)
                    temp += mark[nb[k]];

                count2 += temp;
            }

            for (int i = 0; i < (int)adj[u].size(); i++)
                mark[adj[u][i]] = 0;
        }
    }

    chrono::high_resolution_clock::time_point t4 =
        chrono::high_resolution_clock::now();
    chrono::duration<double> d2 = t4 - t3;

    cout << "\nCombination 2: OpenMP SIMD + Threads" << endl;
    cout << "Triangles: " << count2 << endl;
    cout << "Time (s): " << d2.count() << endl;

    cout << "======================================\n\n";
}

int main()
{
    vector<string> datasets;
    datasets.push_back("email-Eu-core.txt");
    datasets.push_back("facebook_combined.txt");
    datasets.push_back("com-lj.ungraph.txt");

    int num_threads = 8;

    for (size_t i = 0; i < datasets.size(); i++)
        run_dataset(datasets[i], num_threads);

    return 0;
}