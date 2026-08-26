// Muhammad Adeel
// 23i-0739
// Assignment#2
// Part C 
#include <iostream>
#include <vector>
#include <fstream>
#include <algorithm>
#include <sstream>
#include <chrono>
#include <numeric>
#include <omp.h>
using namespace std;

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
    vector<int> order(n);
    iota(order.begin(), order.end(), 0);

    sort(order.begin(), order.end(),
         [&](int a, int b){
             return adj[a].size() < adj[b].size();
         });

    vector<int> new_id(n);
    for (int i = 0; i < n; i++)
        new_id[order[i]] = i;

    vector<vector<int> > new_adj(n);
    for (int u = 0; u < n; u++)
        for (int j = 0; j < (int)adj[u].size(); j++)
            new_adj[new_id[u]].push_back(new_id[adj[u][j]]);

    for (int i = 0; i < n; i++)
        sort(new_adj[i].begin(), new_adj[i].end());

    adj = new_adj;

    omp_set_num_threads(num_threads);

    long long triangle_count = 0;

    chrono::high_resolution_clock::time_point start =
        chrono::high_resolution_clock::now();
//
    #pragma omp parallel reduction(+:triangle_count)
    {
        vector<int> mark(n, 0);
//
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

                for (int k = start_k; k < (int)adj[v].size(); k++)
                    triangle_count += mark[adj[v][k]];
            }

            for (int i = 0; i < (int)adj[u].size(); i++)
                mark[adj[u][i]] = 0;
        }
    }

    chrono::high_resolution_clock::time_point end =
        chrono::high_resolution_clock::now();

    chrono::duration<double> duration = end - start;

    cout << "==============================" << endl;
    cout << "Dataset : " << filename << endl;
    cout << "Mode    : OpenMP Threads" << endl;
    cout << "Threads : " << num_threads << endl;
    cout << "Schedule: dynamic(16)" << endl;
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

    int num_threads = 8; 

    for (size_t i = 0; i < datasets.size(); i++) {
        run_dataset(datasets[i], num_threads);
    }

    return 0;
}