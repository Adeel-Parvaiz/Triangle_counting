// Muhammad Adeel
// 23i-0739
// Assignment#2
// Serial V1 

#include <iostream>
#include <vector>
#include <fstream>
#include <algorithm>
#include <sstream>
#include <chrono>
using namespace std;

void run_dataset(string filename) {

    ifstream file(filename);
    if (!file) {
        cout << "Error !" << filename << endl;
        return;
    }

    vector<pair<int,int>> edges;
    int u, v;
    int maximum_node = 0;
    string line;

    while (getline(file, line)) {
        if (line.empty() || line[0] == '#') continue;

        stringstream ss(line);
        ss >> u >> v;

        if (u == v) continue;

        if (u > v) swap(u, v);

        edges.push_back({u, v});
        maximum_node = max(maximum_node, max(u, v));
    }
    file.close();

    int n = maximum_node + 1;

    sort(edges.begin(), edges.end());
    edges.erase(unique(edges.begin(), edges.end()), edges.end());

    int size_edge = edges.size();

    vector<vector<int>> adj(n);

    for (auto &e : edges) {
        adj[e.first].push_back(e.second);
        adj[e.second].push_back(e.first);
    }

    for (int i = 0; i < n; i++)
        sort(adj[i].begin(), adj[i].end());

    long long triangle_count = 0;

    auto start = chrono::high_resolution_clock::now();

    for (int u = 0; u < n; u++) {
        for (int i = 0; i < adj[u].size(); i++) {

            int v = adj[u][i];
            if (v <= u) continue;

            int count1 = 0, count2 = 0;

            while (count1 < adj[u].size() && count2 < adj[v].size()) {

                int a = adj[u][count1];
                int b = adj[v][count2];

                if (a <= v) {
                    count1++;
                    continue;
                }

                if (a == b) {
                    triangle_count++;
                    count1++;
                    count2++;
                }
                else if (a < b)
                    count1++;
                else
                    count2++;
            }
        }
    }

    auto end = chrono::high_resolution_clock::now();
    chrono::duration<double> duration = end - start;

    cout << "\nDataset: " << filename << endl;
    cout << "-----------------------------------" << endl;
    cout << "No of nodes: " << n << endl;
    cout << "Number of edges: " << size_edge << endl;
    cout << "Total triangles: " << triangle_count << endl;
    cout << "Execution Time (seconds): " << duration.count() << endl;
}

int main() {

    vector<string> datasets = {
        "email-Eu-core.txt",
        "facebook_combined.txt",
        "com-lj.ungraph.txt"
    };

    for (size_t i = 0; i < datasets.size(); i++) {
    run_dataset(datasets[i]);
}

    return 0;
}