// Muhammad Adeel
// 23i-0739
// Assignment3
// Part B
#include <iostream>
#include <vector>
#include <fstream>
#include <algorithm>
#include <sstream>
#include <chrono>
#include <omp.h>
using namespace std;

void run_dataset(string filename)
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
        int a = edges[i].first;
        int b = edges[i].second;
        adj[a].push_back(b);
        adj[b].push_back(a);
    }

    for (int i = 0; i < n; i++)
        sort(adj[i].begin(), adj[i].end());

    vector<int> mark(n, 0);
    long long triangle_count = 0;

    chrono::high_resolution_clock::time_point start =
        chrono::high_resolution_clock::now();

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

            const int* nb = adj[v].data();
            int sz = (int)adj[v].size();
            long long temp_count = 0;
// pragma clause
            #pragma omp simd reduction(+:temp_count)
            for (int k = start_k; k < sz; k++)
                temp_count += mark[nb[k]];

            triangle_count += temp_count;
        }
        for (int i = 0; i < (int)adj[u].size(); i++)
            mark[adj[u][i]] = 0;
    }

    chrono::high_resolution_clock::time_point end =
        chrono::high_resolution_clock::now();

    chrono::duration<double> duration = end - start;

    cout << "==============================" << endl;
    cout << "Dataset : " << filename << endl;
    cout <<"OpenMP SIMD (#pragma omp simd)" << endl;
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