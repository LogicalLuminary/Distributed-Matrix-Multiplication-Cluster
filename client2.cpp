#include <iostream>
#include <vector>
#include <chrono>
#include <fstream>
#include <winsock2.h>
#include <ws2tcpip.h>

#pragma comment(lib, "ws2_32.lib")
using namespace std;

// FULLY STABILIZED: 64KB Chunks to match the Master & Worker perfectly
int send_all(SOCKET s, const char* d, size_t sz) {
    size_t total = 0;
    while (total < sz) {
        int to_send = (int)min((size_t)65536, sz - total); 
        int n = send(s, d + total, to_send, 0);
        if (n <= 0) return -1;
        total += n;
    }
    return 1;
}

int recv_all(SOCKET s, char* d, size_t sz) {
    size_t total = 0;
    while (total < sz) {
        int to_recv = (int)min((size_t)65536, sz - total); 
        int n = recv(s, d + total, to_recv, 0);
        if (n <= 0) return -1;
        total += n;
    }
    return 1;
}

void validate_result(const vector<float>& A, const vector<float>& B, const vector<float>& C, int N, int samples = 5) {
    cout << "[VALIDATION] Checking " << samples << " random coordinates via CPU Brute-Force:\n";
    bool passed = true;
    
    for (int s = 0; s < samples; ++s) {
        int row = rand() % N;
        int col = rand() % N;
        
        float expected = 0.0f;
        for (int k = 0; k < N; ++k) {
            expected += A[row * N + k] * B[k * N + col];
        }
        
        float actual = C[row * N + col];
        
        if (abs(expected - actual) > 0.01f) {
            cout << "  [X] Mismatch at (" << row << "," << col << "): Expected " << expected << ", Got " << actual << "\n";
            passed = false;
        } else {
            cout << "  [+] Match at (" << row << "," << col << "): " << actual << " == " << expected << "\n";
        }
    }
    
    if (passed) cout << ">>> CLUSTER VALIDATION PASSED! <<<\n";
    else cout << ">>> CLUSTER VALIDATION FAILED! <<<\n";
}

int main() {
    WSADATA wsa; WSAStartup(MAKEWORD(2, 2), &wsa);
    
    const char* MASTER_IP = "192.168.137.1"; // Verify this is your Master's IP!
    const int MASTER_PORT = 8082;
    
    // --- BENCHMARK CONFIGURATION ---
    const int LOW_N = 512;
    const int HIGH_N = 8192; // Go up to 8192 if you want to test the upper limits!
    const int JUMP = 256;
    
    vector<pair<int, double>> benchmark_results;

    cout << "=================================================\n";
    cout << "[SYS] STARTING CLUSTER BENCHMARK (" << LOW_N << " to " << HIGH_N << ")\n";
    cout << "=================================================\n";

    for (int N = LOW_N; N <= HIGH_N; N += JUMP) {
        cout << "\n-------------------------------------------------\n";
        cout << "[JOB] Executing Matrix Size: " << N << "x" << N << "\n";

        SOCKET sock = socket(AF_INET, SOCK_STREAM, 0);
        sockaddr_in serv{ AF_INET, htons(MASTER_PORT) };
        inet_pton(AF_INET, MASTER_IP, &serv.sin_addr);

        if (connect(sock, (sockaddr*)&serv, sizeof(serv)) == SOCKET_ERROR) {
            cout << "[ERR] Failed to connect to Master Node.\n"; 
            return 1;
        }

        size_t mat_sz = (size_t)N * N;
        vector<float> A(mat_sz), B(mat_sz), C(mat_sz);

        cout << "[SYS] Generating Random Matrices...\n";
        for(size_t i = 0; i < mat_sz; i++) {
            A[i] = (float)(rand() % 10);
            B[i] = (float)(rand() % 10);
        }

        cout << "[NET] Uploading Data to Master Cluster...\n";
        if (send_all(sock, (char*)&N, sizeof(int)) <= 0) return 1;
        if (send_all(sock, (char*)A.data(), mat_sz * sizeof(float)) <= 0) return 1;
        if (send_all(sock, (char*)B.data(), mat_sz * sizeof(float)) <= 0) return 1;

        cout << "[WAIT] Waiting for Cluster Processing...\n";
        
        auto start_time = chrono::high_resolution_clock::now();
        
        if (recv_all(sock, (char*)C.data(), mat_sz * sizeof(float)) <= 0) {
            cout << "[ERR] Disconnected during reception.\n";
            return 1;
        }
        
        auto end_time = chrono::high_resolution_clock::now();
        chrono::duration<double> elapsed = end_time - start_time;
        
        cout << "[SYS] Matrix C received! Time taken: " << elapsed.count() << "s\n";
        
        benchmark_results.push_back({N, elapsed.count()});
        validate_result(A, B, C, N, 3);

        closesocket(sock); 
        
        // Small delay to let the OS clean up TCP sockets before the next loop
        Sleep(500); 
    }

    WSACleanup();

    // --- SAVE TO CSV AND PLOT ---
    cout << "\n[SYS] Benchmark complete. Saving results to CSV...\n";
    ofstream outfile("results.csv");
    outfile << "N,Time\n";
    for (const auto& res : benchmark_results) {
        outfile << res.first << "," << res.second << "\n";
    }
    outfile.close();

    cout << "[SYS] Launching Matplotlib Python script...\n";
    
    // Windows fallback: If "python" fails, try "py"
    if (system("python plot.py") != 0) {
        cout << "[WARN] 'python' command failed. Trying 'py plot.py'...\n";
        system("py plot.py");
    }

    return 0;
}