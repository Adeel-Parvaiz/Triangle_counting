// Muhammad Adeel
// 23i-0739
// Assignmnet#2
// Part A - Simd Version
#include <iostream>
#include <vector>
#include <fstream>
#include <algorithm>
#include <sstream>
#include <chrono>
#include <immintrin.h>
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
            _mm256_or_si256(
                _mm256_or_si256(tmp1, tmp2),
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

void run_dataset(string filename)
{
    ifstream file(filename.c_str());
    if (!file) {
        cout << "Error!" << filename << endl;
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
        int a = edges[i].first;
        int b = edges[i].second;
        adj[a].push_back(b);
        adj[b].push_back(a);
    }

    for (int i = 0; i < n; i++)
        sort(adj[i].begin(), adj[i].end());

    long long triangle_count = 0;

    chrono::high_resolution_clock::time_point start =
        chrono::high_resolution_clock::now();

    for (int u = 0; u < n; u++) {
        for (int i = 0; i < (int)adj[u].size(); i++) {

            int v = adj[u][i];
            if (v <= u) continue;
            int startU =upper_bound(adj[u].begin(), adj[u].end(), v)- adj[u].begin();
            int startV =upper_bound(adj[v].begin(), adj[v].end(), u) - adj[v].begin();
            triangle_count +=find_common_nodes_sortedlists(adj[u], startU,adj[v], startV);
        }
    }

    chrono::high_resolution_clock::time_point end =
        chrono::high_resolution_clock::now();

    chrono::duration<double> duration = end - start;

    cout << "==============================" << endl;
    cout << "Dataset: " << filename << endl;
    cout << "Nodes   : " << n << endl;
    cout << "Edges   : " << size_edge << endl;
    cout << "Triangles: " << triangle_count << endl;
    cout << "Time (s): " << duration.count() << endl;
    cout << "==============================" << endl << endl;
}

int main()
{
    vector<string> datasets;

    datasets.push_back("email-Eu-core.txt");
    datasets.push_back("facebook_combined.txt");
    datasets.push_back("com-lj.ungraph.txt");

    for (size_t i = 0; i < datasets.size(); i++) {
        run_dataset(datasets[i]);
    }

    return 0;
}