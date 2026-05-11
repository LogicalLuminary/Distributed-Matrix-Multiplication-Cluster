#include <iostream>
#include <vector>
#include <thread>
#include <mutex>
#include <condition_variable>
#include <queue>
#include <atomic>
#include <map>         
#include <immintrin.h> 
#include <winsock2.h>
#include <ws2tcpip.h>

#pragma comment(lib, "ws2_32.lib")
using namespace std;

// --- CONFIGURATION ---
const int SOCK_BUFFER_SIZE = 64 * 1024 * 1024; // 64MB buffer

// FASTER: Using raw float pointers to avoid std::vector zero-initialization overhead
struct TaskPkg { int id, start, rows; float* A_rows; };
struct ResPkg  { int id, start, rows; float* C_rows; };

template<typename T>
class SafeQueue {
    queue<T*> q; mutex m; condition_variable cv;
public:
    void push(T* item) { lock_guard<mutex> lock(m); q.push(item); cv.notify_one(); }
    T* pop(atomic<bool>& running) {
        unique_lock<mutex> lock(m);
        cv.wait(lock, [&] { return !q.empty() || !running; });
        if (!running && q.empty()) return nullptr;
        T* item = q.front(); q.pop(); return item;
    }
};

SafeQueue<TaskPkg> in_q;
SafeQueue<ResPkg> out_q;
atomic<bool> running{true};
vector<float> BT; 

void apply_socket_optimizations(SOCKET s) {
    int nodelay = 1;
    setsockopt(s, IPPROTO_TCP, TCP_NODELAY, (const char*)&nodelay, sizeof(int));
    int buf_size = SOCK_BUFFER_SIZE;
    setsockopt(s, SOL_SOCKET, SO_SNDBUF, (const char*)&buf_size, sizeof(int));
    setsockopt(s, SOL_SOCKET, SO_RCVBUF, (const char*)&buf_size, sizeof(int));
}

int recv_all(SOCKET s, char* buf, size_t len) {
    size_t total = 0; 
    while (total < len) {
        int to_recv = (int)min((size_t)65536, len - total);
        int n = recv(s, buf + total, to_recv, 0);
        if (n <= 0) return -1; 
        total += n;
    } 
    return 1;
}

int send_all(SOCKET s, const char* buf, size_t len) {
    size_t total = 0; 
    while (total < len) {
        int to_send = (int)min((size_t)65536, len - total);
        int n = send(s, buf + total, to_send, 0);
        if (n <= 0) return -1; 
        total += n;
    } 
    return 1;
}

// --- HARDWARE OPTIMIZED COMPUTE THREAD ---
void compute_worker(int N) {
    while (running) {
        TaskPkg* pkg = in_q.pop(running);
        if (!pkg) break;

        // Instant allocation without zeroing memory
        ResPkg* res = new ResPkg{ pkg->id, pkg->start, pkg->rows, new float[(size_t)pkg->rows * N] };

        for (int i = 0; i < pkg->rows; ++i) {
            for (int j = 0; j < N; ++j) {
                __m256 v_sum = _mm256_setzero_ps(); 
                size_t a_off = (size_t)i * N;
                size_t b_off = (size_t)j * N;
                
                int k = 0;
                for (; k <= N - 8; k += 8) {
                    __m256 v_a = _mm256_loadu_ps(&pkg->A_rows[a_off + k]);
                    __m256 v_b = _mm256_loadu_ps(&BT[b_off + k]); 
                    v_sum = _mm256_fmadd_ps(v_a, v_b, v_sum); 
                }

                float temp[8];
                _mm256_storeu_ps(temp, v_sum);
                float sum = temp[0] + temp[1] + temp[2] + temp[3] + temp[4] + temp[5] + temp[6] + temp[7];

                for (; k < N; ++k) {
                    sum += pkg->A_rows[a_off + k] * BT[b_off + k];
                }
                res->C_rows[a_off + j] = sum;
            }
        }
        
        // Clean up raw pointers
        delete[] pkg->A_rows; 
        delete pkg;
        
        out_q.push(res);
    }
}

// --- SENDER WITH REORDER BUFFER ---
void sender_worker(SOCKET sock, int N) {
    int expected_id = 0;
    map<int, ResPkg*> out_buffer; 

    while (running) {
        ResPkg* r = out_q.pop(running);
        if (!r) break;

        out_buffer[r->id] = r; 

        while (out_buffer.count(expected_id)) {
            ResPkg* to_send = out_buffer[expected_id];
            size_t sz = (size_t)to_send->rows * N * sizeof(float);
            
            if (send_all(sock, (char*)to_send->C_rows, sz) <= 0) running = false;
            cout << "[PIPE]  Result Uploaded: Rows " << to_send->start << "-" << to_send->start + to_send->rows - 1 << " (ID: " << to_send->id << ")\n";
            
            // Clean up raw pointers
            delete[] to_send->C_rows;
            delete to_send;
            
            out_buffer.erase(expected_id);
            expected_id++; 
        }
    }
}

int main() {
    WSADATA wsa; WSAStartup(MAKEWORD(2, 2), &wsa);
    const char* MASTER_IP = "10.74.53.191"; 

    unsigned int num_cores = thread::hardware_concurrency();
    if (num_cores == 0) num_cores = 4; 

    cout << "=================================================\n";
    cout << "[SYS]   WORKER NODE INITIALIZED (AVX2 ENABLED)\n";
    cout << "[SYS]   THREADS ALLOCATED: " << num_cores << "\n";
    cout << "=================================================\n";

    while (true) { 
        SOCKET sock = socket(AF_INET, SOCK_STREAM, 0);
        apply_socket_optimizations(sock); 
        
        sockaddr_in serv{ AF_INET, htons(8080) };
        inet_pton(AF_INET, MASTER_IP, &serv.sin_addr);

        cout << "[NET]   Connecting to Master (" << MASTER_IP << ")...\n";
        if (connect(sock, (sockaddr*)&serv, sizeof(serv)) == SOCKET_ERROR) {
            closesocket(sock); Sleep(2000); continue;
        }

        int N; if (recv_all(sock, (char*)&N, sizeof(int)) <= 0) break;
        
        char needs_b = (BT.size() == (size_t)N * N) ? 'N' : 'Y';
        send_all(sock, &needs_b, 1);
        
        if (needs_b == 'Y') {
            cout << "[SYNC]  Downloading Matrix B (" << N << "x" << N << ")...\n";
            vector<float> temp((size_t)N * N);
            recv_all(sock, (char*)temp.data(), (size_t)N * N * sizeof(float));
            
            cout << "[SYNC]  Transposing B for Cache Alignment...\n";
            BT.assign((size_t)N * N, 0);
            for (int i = 0; i < N; ++i) 
                for (int j = 0; j < N; ++j) 
                    BT[(size_t)j * N + i] = temp[(size_t)i * N + j];
        }

        running = true;
        int task_counter = 0; 

        vector<thread> pool;
        for (unsigned int i = 0; i < num_cores; ++i) {
            pool.push_back(thread(compute_worker, N));
        }
        thread s_thread(sender_worker, sock, N);

        cout << "[SYS]   Pipeline active. Awaiting tasks...\n";
        while (running) {
            int start, rows;
            if (recv_all(sock, (char*)&start, sizeof(int)) <= 0) break;
            if (start == -1) { 
                cout << "[SYS]   Master signaled completion. Shutting down.\n"; 
                break; 
            }
            recv_all(sock, (char*)&rows, sizeof(int));

            // FAST ALLOCATION: Raw float pointer bypasses vector zeroing overhead
            TaskPkg* p = new TaskPkg{ task_counter++, start, rows, new float[(size_t)rows * N] };
            
            if (recv_all(sock, (char*)p->A_rows, (size_t)rows * N * sizeof(float)) <= 0) {
                delete[] p->A_rows; delete p; break;
            }
            in_q.push(p);
        }

        running = false;
        
        for (unsigned int i = 0; i < num_cores; ++i) in_q.push(nullptr); 
        out_q.push(nullptr);
        
        for (auto& t : pool) if (t.joinable()) t.join();
        if (s_thread.joinable()) s_thread.join();
        
        closesocket(sock);
        cout << "[NET]   Disconnected. Reconnecting in 3s...\n\n";
        Sleep(1000);
    }
    WSACleanup(); return 0;
}


// #include <iostream>
// #include <vector>
// #include <thread>
// #include <mutex>
// #include <condition_variable>
// #include <queue>
// #include <atomic>
// #include <map>         
// #include <immintrin.h> 
// #include <winsock2.h>
// #include <ws2tcpip.h>

// #pragma comment(lib, "ws2_32.lib")
// using namespace std;

// // --- CONFIGURATION ---
// const int SOCK_BUFFER_SIZE = 64 * 1024 * 1024; // 64MB buffer

// struct TaskPkg { int id, start, rows; vector<float> A_rows; };
// struct ResPkg  { int id, start, rows; vector<float> C_rows; };

// template<typename T>
// class SafeQueue {
//     queue<T*> q; mutex m; condition_variable cv;
// public:
//     void push(T* item) { lock_guard<mutex> lock(m); q.push(item); cv.notify_one(); }
//     T* pop(atomic<bool>& running) {
//         unique_lock<mutex> lock(m);
//         cv.wait(lock, [&] { return !q.empty() || !running; });
//         if (!running && q.empty()) return nullptr;
//         T* item = q.front(); q.pop(); return item;
//     }
// };

// SafeQueue<TaskPkg> in_q;
// SafeQueue<ResPkg> out_q;
// atomic<bool> running{true};
// vector<float> BT; 

// // OPTIMIZED: Applied OS-level bypasses for high throughput
// void apply_socket_optimizations(SOCKET s) {
//     int nodelay = 1;
//     setsockopt(s, IPPROTO_TCP, TCP_NODELAY, (const char*)&nodelay, sizeof(int));
//     int buf_size = SOCK_BUFFER_SIZE;
//     setsockopt(s, SOL_SOCKET, SO_SNDBUF, (const char*)&buf_size, sizeof(int));
//     setsockopt(s, SOL_SOCKET, SO_RCVBUF, (const char*)&buf_size, sizeof(int));
// }

// // OPTIMIZED: 64KB Window Chunks to match Master
// int recv_all(SOCKET s, char* buf, size_t len) {
//     size_t total = 0; 
//     while (total < len) {
//         int to_recv = (int)min((size_t)65536, len - total);
//         int n = recv(s, buf + total, to_recv, 0);
//         if (n <= 0) return -1; 
//         total += n;
//     } 
//     return 1;
// }

// int send_all(SOCKET s, const char* buf, size_t len) {
//     size_t total = 0; 
//     while (total < len) {
//         int to_send = (int)min((size_t)65536, len - total);
//         int n = send(s, buf + total, to_send, 0);
//         if (n <= 0) return -1; 
//         total += n;
//     } 
//     return 1;
// }

// // --- HARDWARE OPTIMIZED COMPUTE THREAD ---
// void compute_worker(int N) {
//     while (running) {
//         TaskPkg* pkg = in_q.pop(running);
//         if (!pkg) break;

//         ResPkg* res = new ResPkg{ pkg->id, pkg->start, pkg->rows, vector<float>((size_t)pkg->rows * N) };

//         for (int i = 0; i < pkg->rows; ++i) {
//             for (int j = 0; j < N; ++j) {
//                 __m256 v_sum = _mm256_setzero_ps(); 
//                 size_t a_off = (size_t)i * N;
//                 size_t b_off = (size_t)j * N;
                
//                 int k = 0;
//                 for (; k <= N - 8; k += 8) {
//                     __m256 v_a = _mm256_loadu_ps(&pkg->A_rows[a_off + k]);
//                     __m256 v_b = _mm256_loadu_ps(&BT[b_off + k]); 
//                     v_sum = _mm256_fmadd_ps(v_a, v_b, v_sum); 
//                 }

//                 float temp[8];
//                 _mm256_storeu_ps(temp, v_sum);
//                 float sum = temp[0] + temp[1] + temp[2] + temp[3] + temp[4] + temp[5] + temp[6] + temp[7];

//                 for (; k < N; ++k) {
//                     sum += pkg->A_rows[a_off + k] * BT[b_off + k];
//                 }
//                 res->C_rows[a_off + j] = sum;
//             }
//         }
//         delete pkg;
//         out_q.push(res);
//     }
// }

// // --- SENDER WITH REORDER BUFFER ---
// void sender_worker(SOCKET sock, int N) {
//     int expected_id = 0;
//     map<int, ResPkg*> out_buffer; 

//     while (running) {
//         ResPkg* r = out_q.pop(running);
//         if (!r) break;

//         out_buffer[r->id] = r; 

//         while (out_buffer.count(expected_id)) {
//             ResPkg* to_send = out_buffer[expected_id];
//             size_t sz = (size_t)to_send->rows * N * sizeof(float);
            
//             if (send_all(sock, (char*)to_send->C_rows.data(), sz) <= 0) running = false;
//             cout << "[PIPE]  Result Uploaded: Rows " << to_send->start << "-" << to_send->start + to_send->rows - 1 << " (ID: " << to_send->id << ")\n";
            
//             delete to_send;
//             out_buffer.erase(expected_id);
//             expected_id++; 
//         }
//     }
// }

// int main() {
//     WSADATA wsa; WSAStartup(MAKEWORD(2, 2), &wsa);
//     const char* MASTER_IP = "192.168.137.1"; 

//     unsigned int num_cores = thread::hardware_concurrency();
//     if (num_cores == 0) num_cores = 4; 

//     cout << "=================================================\n";
//     cout << "[SYS]   WORKER NODE INITIALIZED (AVX2 ENABLED)\n";
//     cout << "[SYS]   THREADS ALLOCATED: " << num_cores << "\n";
//     cout << "=================================================\n";

//     while (true) { 
//         SOCKET sock = socket(AF_INET, SOCK_STREAM, 0);
//         apply_socket_optimizations(sock); // Apply 64MB buffers and TCP_NODELAY
        
//         sockaddr_in serv{ AF_INET, htons(8080) };
//         inet_pton(AF_INET, MASTER_IP, &serv.sin_addr);

//         cout << "[NET]   Connecting to Master (" << MASTER_IP << ")...\n";
//         if (connect(sock, (sockaddr*)&serv, sizeof(serv)) == SOCKET_ERROR) {
//             closesocket(sock); Sleep(2000); continue;
//         }

//         int N; if (recv_all(sock, (char*)&N, sizeof(int)) <= 0) break;
        
//         char needs_b = (BT.size() == (size_t)N * N) ? 'N' : 'Y';
//         send_all(sock, &needs_b, 1);
        
//         if (needs_b == 'Y') {
//             cout << "[SYNC]  Downloading Matrix B (" << N << "x" << N << ")...\n";
//             vector<float> temp((size_t)N * N);
//             recv_all(sock, (char*)temp.data(), (size_t)N * N * sizeof(float));
            
//             cout << "[SYNC]  Transposing B for Cache Alignment...\n";
//             BT.assign((size_t)N * N, 0);
//             for (int i = 0; i < N; ++i) 
//                 for (int j = 0; j < N; ++j) 
//                     BT[(size_t)j * N + i] = temp[(size_t)i * N + j];
//         }

//         running = true;
//         int task_counter = 0; 

//         vector<thread> pool;
//         for (unsigned int i = 0; i < num_cores; ++i) {
//             pool.push_back(thread(compute_worker, N));
//         }
//         thread s_thread(sender_worker, sock, N);

//         cout << "[SYS]   Pipeline active. Awaiting tasks...\n";
//         while (running) {
//             int start, rows;
//             if (recv_all(sock, (char*)&start, sizeof(int)) <= 0) break;
//             if (start == -1) { 
//                 cout << "[SYS]   Master signaled completion. Shutting down.\n"; 
//                 break; 
//             }
//             recv_all(sock, (char*)&rows, sizeof(int));

//             TaskPkg* p = new TaskPkg{ task_counter++, start, rows, vector<float>((size_t)rows * N) };
//             if (recv_all(sock, (char*)p->A_rows.data(), (size_t)rows * N * sizeof(float)) <= 0) {
//                 delete p; break;
//             }
//             in_q.push(p);
//         }

//         running = false;
        
//         for (unsigned int i = 0; i < num_cores; ++i) in_q.push(nullptr); 
//         out_q.push(nullptr);
        
//         for (auto& t : pool) if (t.joinable()) t.join();
//         if (s_thread.joinable()) s_thread.join();
        
//         closesocket(sock);
//         cout << "[NET]   Disconnected. Reconnecting in 3s...\n\n";
//         Sleep(3000);
//     }
//     WSACleanup(); return 0;
// }

// // #include <iostream>
// // #include <vector>
// // #include <thread>
// // #include <mutex>
// // #include <condition_variable>
// // #include <queue>
// // #include <atomic>
// // #include <map>         // <-- ADDED FOR REORDER BUFFER
// // #include <immintrin.h> // REQUIRED FOR AVX2 / FMA
// // #include <winsock2.h>
// // #include <ws2tcpip.h>

// // #pragma comment(lib, "ws2_32.lib")
// // using namespace std;

// // // ADDED 'id' to track execution order
// // struct TaskPkg { int id, start, rows; vector<float> A_rows; };
// // struct ResPkg  { int id, start, rows; vector<float> C_rows; };

// // template<typename T>
// // class SafeQueue {
// //     queue<T*> q; mutex m; condition_variable cv;
// // public:
// //     void push(T* item) { lock_guard<mutex> lock(m); q.push(item); cv.notify_one(); }
// //     T* pop(atomic<bool>& running) {
// //         unique_lock<mutex> lock(m);
// //         cv.wait(lock, [&] { return !q.empty() || !running; });
// //         if (!running && q.empty()) return nullptr;
// //         T* item = q.front(); q.pop(); return item;
// //     }
// // };

// // SafeQueue<TaskPkg> in_q;
// // SafeQueue<ResPkg> out_q;
// // atomic<bool> running{true};
// // vector<float> BT; // Transposed B

// // int recv_all(SOCKET s, char* buf, int len) {
// //     int total = 0; while (total < len) {
// //         int n = recv(s, buf + total, len - total, 0);
// //         if (n <= 0) return -1; total += n;
// //     } return total;
// // }

// // int send_all(SOCKET s, const char* buf, int len) {
// //     int total = 0; while (total < len) {
// //         int n = send(s, buf + total, len - total, 0);
// //         if (n <= 0) return -1; total += n;
// //     } return total;
// // }

// // // --- HARDWARE OPTIMIZED COMPUTE THREAD (MULTIPLE WILL RUN) ---
// // void compute_worker(int N) {
// //     while (running) {
// //         TaskPkg* pkg = in_q.pop(running);
// //         if (!pkg) break;

// //         ResPkg* res = new ResPkg{ pkg->id, pkg->start, pkg->rows, vector<float>(pkg->rows * N) };

// //         for (int i = 0; i < pkg->rows; ++i) {
// //             for (int j = 0; j < N; ++j) {
// //                 __m256 v_sum = _mm256_setzero_ps(); // AVX register holding 8 zeros
// //                 int a_off = i * N;
// //                 int b_off = j * N;
                
// //                 int k = 0;
// //                 // Process 8 floats at a time
// //                 for (; k <= N - 8; k += 8) {
// //                     __m256 v_a = _mm256_loadu_ps(&pkg->A_rows[a_off + k]);
// //                     __m256 v_b = _mm256_loadu_ps(&BT[b_off + k]); 
// //                     v_sum = _mm256_fmadd_ps(v_a, v_b, v_sum); // Fused Multiply-Add
// //                 }

// //                 // Horizontal sum the 8 elements in the AVX register
// //                 float temp[8];
// //                 _mm256_storeu_ps(temp, v_sum);
// //                 float sum = temp[0] + temp[1] + temp[2] + temp[3] + temp[4] + temp[5] + temp[6] + temp[7];

// //                 // Handle any leftover columns (if N isn't divisible by 8)
// //                 for (; k < N; ++k) {
// //                     sum += pkg->A_rows[a_off + k] * BT[b_off + k];
// //                 }
// //                 res->C_rows[a_off + j] = sum;
// //             }
// //         }
// //         delete pkg;
// //         out_q.push(res);
// //     }
// // }

// // // --- SENDER WITH REORDER BUFFER ---
// // void sender_worker(SOCKET sock, int N) {
// //     int expected_id = 0;
// //     map<int, ResPkg*> out_buffer; // Temporarily holds tasks that finished early

// //     while (running) {
// //         ResPkg* r = out_q.pop(running);
// //         if (!r) break;

// //         out_buffer[r->id] = r; // Store the result

// //         // If we have the exact package the Master is waiting for next, send it!
// //         while (out_buffer.count(expected_id)) {
// //             ResPkg* to_send = out_buffer[expected_id];
// //             int sz = to_send->rows * N * sizeof(float);
            
// //             if (send_all(sock, (char*)to_send->C_rows.data(), sz) <= 0) running = false;
// //             cout << "[PIPE]  Result Uploaded: Rows " << to_send->start << "-" << to_send->start + to_send->rows - 1 << " (ID: " << to_send->id << ")\n";
            
// //             delete to_send;
// //             out_buffer.erase(expected_id);
// //             expected_id++; // Look for the next one in sequence
// //         }
// //     }
// // }

// // int main() {
// //     WSADATA wsa; WSAStartup(MAKEWORD(2, 2), &wsa);
// //     const char* MASTER_IP = "192.168.137.1"; // Change this if master is on another PC

// //     // 1. DYNAMICALLY DETECT CPU CORES
// //     unsigned int num_cores = thread::hardware_concurrency();
// //     if (num_cores == 0) num_cores = 4; // Fallback

// //     cout << "=================================================\n";
// //     cout << "[SYS]   WORKER NODE INITIALIZED (AVX2 ENABLED)\n";
// //     cout << "[SYS]   THREADS ALLOCATED: " << num_cores << "\n";
// //     cout << "=================================================\n";

// //     while (true) { 
// //         SOCKET sock = socket(AF_INET, SOCK_STREAM, 0);
// //         sockaddr_in serv{ AF_INET, htons(8080) };
// //         inet_pton(AF_INET, MASTER_IP, &serv.sin_addr);

// //         cout << "[NET]   Connecting to Master (" << MASTER_IP << ")...\n";
// //         if (connect(sock, (sockaddr*)&serv, sizeof(serv)) == SOCKET_ERROR) {
// //             closesocket(sock); Sleep(2000); continue;
// //         }

// //         int N; if (recv_all(sock, (char*)&N, sizeof(int)) <= 0) break;
        
// //         char needs_b = (BT.size() == (size_t)N * N) ? 'N' : 'Y';
// //         send_all(sock, &needs_b, 1);
// //         if (needs_b == 'Y') {
// //             cout << "[SYNC]  Downloading Matrix B (" << N << "x" << N << ")...\n";
// //             vector<float> temp(N * N);
// //             recv_all(sock, (char*)temp.data(), N * N * sizeof(float));
            
// //             cout << "[SYNC]  Transposing B for Cache Alignment...\n";
// //             BT.assign(N * N, 0);
// //             for (int i = 0; i < N; ++i) 
// //                 for (int j = 0; j < N; ++j) 
// //                     BT[j * N + i] = temp[i * N + j];
// //         }

// //         running = true;
// //         int task_counter = 0; // Assigns ID to guarantee order

// //         // 2. LAUNCH THREAD POOL
// //         vector<thread> pool;
// //         for (unsigned int i = 0; i < num_cores; ++i) {
// //             pool.push_back(thread(compute_worker, N));
// //         }
// //         thread s_thread(sender_worker, sock, N);

// //         cout << "[SYS]   Pipeline active. Awaiting tasks...\n";
// //         while (running) {
// //             int start, rows;
// //             if (recv_all(sock, (char*)&start, sizeof(int)) <= 0) break;
// //             if (start == -1) { 
// //                 cout << "[SYS]   Master signaled completion. Shutting down.\n"; 
// //                 break; 
// //             }
// //             recv_all(sock, (char*)&rows, sizeof(int));

// //             // Assign the sequential task_counter ID here
// //             TaskPkg* p = new TaskPkg{ task_counter++, start, rows, vector<float>(rows * N) };
// //             if (recv_all(sock, (char*)p->A_rows.data(), rows * N * sizeof(float)) <= 0) {
// //                 delete p; break;
// //             }
// //             in_q.push(p);
// //         }

// //         running = false;
        
// //         // 3. SHUTDOWN ALL CORES PROPERLY
// //         for (unsigned int i = 0; i < num_cores; ++i) in_q.push(nullptr); 
// //         out_q.push(nullptr);
        
// //         for (auto& t : pool) if (t.joinable()) t.join();
// //         if (s_thread.joinable()) s_thread.join();
        
// //         closesocket(sock);
// //         cout << "[NET]   Disconnected. Reconnecting in 3s...\n\n";
// //         Sleep(3000);
// //     }
// //     WSACleanup(); return 0;
// // }