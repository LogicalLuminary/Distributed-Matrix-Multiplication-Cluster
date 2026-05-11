#include <iostream>
#include <vector>
#include <thread>
#include <mutex>
#include <queue>
#include <atomic>
#include <chrono>
#include <iomanip>
#include <condition_variable>
#include <winsock2.h>
#include <ws2tcpip.h>

#pragma comment(lib, "ws2_32.lib")
using namespace std;

// --- MASTER CONFIGURATION ---
const int WORKER_PORT = 8080;
const int CLIENT_PORT = 8082;
const int CHUNK_SIZE = 512;
const int WINDOW_SIZE = 2;
const int SOCK_BUFFER_SIZE = 64 * 1024 * 1024; 

struct Task {
    int id, start_row, num_rows;
    bool assigned = false, completed = false;
};

// Global Job State
mutex mtx_job;
mutex mtx_pool;
condition_variable cv_job_start;
condition_variable cv_job_done;

atomic<bool> is_job_active{ false };
int current_N = 0;
atomic<int> tasks_remaining{ 0 }; // MADE ATOMIC FOR SAFETY

vector<Task> task_pool;
queue<int> pending_tasks; 
vector<float> A, B, C;

string current_time() {
    auto now = chrono::system_clock::now();
    time_t time = chrono::system_clock::to_time_t(now);
    struct tm tm_info;
    localtime_s(&tm_info, &time);
    char buffer[20];
    strftime(buffer, sizeof(buffer), "%H:%M:%S", &tm_info);
    return "[" + string(buffer) + "] ";
}

void apply_socket_optimizations(SOCKET s) {
    int nodelay = 1;
    setsockopt(s, IPPROTO_TCP, TCP_NODELAY, (const char*)&nodelay, sizeof(int));
    int buf_size = SOCK_BUFFER_SIZE;
    setsockopt(s, SOL_SOCKET, SO_SNDBUF, (const char*)&buf_size, sizeof(int));
    setsockopt(s, SOL_SOCKET, SO_RCVBUF, (const char*)&buf_size, sizeof(int));
}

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

// --- WORKER HANDLER ---
void handle_worker(SOCKET client_sock, string ip) {
    apply_socket_optimizations(client_sock); 
    cout << current_time() << "[NET]   Worker connected from " << ip << "\n";
    queue<int> in_flight;

    try {
        unique_lock<mutex> lk(mtx_pool);
        cv_job_start.wait(lk, [] { return is_job_active.load(); });
        int N = current_N;
        lk.unlock(); 

        if (send_all(client_sock, (char*)&N, sizeof(N)) <= 0) throw runtime_error("Net Error");

        char worker_needs_b;
        if (recv_all(client_sock, &worker_needs_b, 1) <= 0) throw runtime_error("Net Error");

        if (worker_needs_b == 'Y') {
            cout << current_time() << "[SYNC]  Sending Matrix B to " << ip << "...\n";
            if (send_all(client_sock, (char*)B.data(), (size_t)N * N * sizeof(float)) <= 0) throw runtime_error("Net Error");
            cout << current_time() << "[SYNC]  Matrix B completely sent to " << ip << ". Ready for tasks!\n"; 
        }

        while (true) {
            // 1. Fill Pipeline rapidly
            while (in_flight.size() < WINDOW_SIZE) {
                int task_idx = -1;
                {
                    lock_guard<mutex> lock(mtx_pool);
                    if (!is_job_active) break;
                    if (!pending_tasks.empty()) {
                        task_idx = pending_tasks.front();
                        pending_tasks.pop();
                        task_pool[task_idx].assigned = true;
                    }
                }
                if (task_idx == -1) break;

                Task& t = task_pool[task_idx];
                cout << current_time() << "[TASK]  Dispatching Task " << t.id << " to " << ip << "\n";
                if (send_all(client_sock, (char*)&t.start_row, sizeof(int)) <= 0) throw runtime_error("Disconnect");
                if (send_all(client_sock, (char*)&t.num_rows, sizeof(int)) <= 0) throw runtime_error("Disconnect");
                if (send_all(client_sock, (char*)(A.data() + (size_t)t.start_row * N), (size_t)t.num_rows * N * sizeof(float)) <= 0) throw runtime_error("Disconnect");
                
                in_flight.push(task_idx);
            }

            // [FIX APPLIED HERE] Prevents idle workers from disconnecting and spamming
            if (in_flight.empty()) {
                if (tasks_remaining.load() > 0 && is_job_active.load()) {
                    // Other workers are still computing. Wait quietly.
                    this_thread::sleep_for(chrono::milliseconds(100));
                    continue; 
                } else {
                    break; // Job is fully completed globally. Safe to exit loop.
                }
            }

            // 2. Receive Result
            int current_idx = in_flight.front();
            Task& t = task_pool[current_idx];
            if (recv_all(client_sock, (char*)(C.data() + (size_t)t.start_row * N), (size_t)t.num_rows * N * sizeof(float)) <= 0)
                throw runtime_error("Disconnect");

            // 3. Complete Task
            {
                lock_guard<mutex> lock(mtx_pool);
                task_pool[current_idx].completed = true;
                tasks_remaining--;
                in_flight.pop();
                cout << current_time() << "[DONE]  Task " << t.id << " from " << ip << " | Remaining: " << tasks_remaining << "\n";
                if (tasks_remaining == 0) cv_job_done.notify_all();
            }
        }
        
        int kill_signal = -1;
        send_all(client_sock, (char*)&kill_signal, sizeof(int));
        cout << current_time() << "[NET]   Worker " << ip << " dismissed properly.\n";

    }
    catch (...) {
        cout << current_time() << "[WARN]  Worker " << ip << " lost! Reclaiming tasks.\n";
        lock_guard<mutex> lock(mtx_pool);
        while (!in_flight.empty()) {
            int reclaimed_idx = in_flight.front();
            task_pool[reclaimed_idx].assigned = false; 
            pending_tasks.push(reclaimed_idx); 
            in_flight.pop();
        }
    }
    closesocket(client_sock);
}

// --- CLIENT HANDLER ---
void handle_client(SOCKET client_sock) {
    apply_socket_optimizations(client_sock);
    lock_guard<mutex> job_lock(mtx_job);

    int N;
    if (recv_all(client_sock, (char*)&N, sizeof(int)) <= 0) { closesocket(client_sock); return; }

    cout << "\n=================================================\n";
    cout << current_time() << "[CLIENT] JOB RECEIVED | Matrix Size: " << N << "x" << N << "\n";
    
    size_t mat_sz = (size_t)N * N;
    
    try {
        A.resize(mat_sz); B.resize(mat_sz); C.assign(mat_sz, 0.0f);
    } catch (const bad_alloc&) {
        cout << "[FATAL] Memory Allocation Failed! Compile as 64-bit (x64)!\n";
        closesocket(client_sock);
        return;
    }

    cout << current_time() << "[CLIENT] Downloading Matrix A & B...\n";
    recv_all(client_sock, (char*)A.data(), mat_sz * sizeof(float));
    recv_all(client_sock, (char*)B.data(), mat_sz * sizeof(float));

    // Setup Tasks
    task_pool.clear();
    while(!pending_tasks.empty()) pending_tasks.pop(); 

    int id_counter = 0;
    for (int i = 0; i < N; i += CHUNK_SIZE) {
        task_pool.push_back({ id_counter, i, min(CHUNK_SIZE, N - i), false, false });
        pending_tasks.push(id_counter); 
        id_counter++;
    }

    auto start_time = chrono::high_resolution_clock::now();

    {
        lock_guard<mutex> lk(mtx_pool);
        tasks_remaining = (int)task_pool.size();
        current_N = N;
        is_job_active = true;
    }
    cv_job_start.notify_all(); 

    {
        unique_lock<mutex> lk(mtx_pool);
        cv_job_done.wait(lk, [] { return tasks_remaining.load() == 0; });
        is_job_active = false;
    }

    auto end_time = chrono::high_resolution_clock::now();
    chrono::duration<double> elapsed = end_time - start_time;

    cout << current_time() << "[SUCCESS] ALL TASKS COMPLETED! Time: " << fixed << setprecision(3) << elapsed.count() << "s\n";
    cout << current_time() << "[CLIENT] Sending Matrix C back...\n";
    
    send_all(client_sock, (char*)C.data(), mat_sz * sizeof(float));
    closesocket(client_sock);
    
    cout << current_time() << "[CLIENT] Disconnected. Ready for next job.\n";
    cout << "=================================================\n";
}

int main() {
    WSADATA wsa; WSAStartup(MAKEWORD(2, 2), &wsa);

    thread worker_listener([]() {
        SOCKET server = socket(AF_INET, SOCK_STREAM, 0);
        apply_socket_optimizations(server);
        sockaddr_in addr{ AF_INET, htons(WORKER_PORT) };
        addr.sin_addr.s_addr = INADDR_ANY;
        bind(server, (sockaddr*)&addr, sizeof(addr));
        listen(server, SOMAXCONN);
        
        while (true) {
            sockaddr_in caddr; int clen = sizeof(caddr);
            SOCKET client = accept(server, (sockaddr*)&caddr, &clen);
            char ip[INET_ADDRSTRLEN]; inet_ntop(AF_INET, &caddr.sin_addr, ip, INET_ADDRSTRLEN);
            thread(handle_worker, client, string(ip)).detach();
        }
    });
    worker_listener.detach();

    SOCKET client_server = socket(AF_INET, SOCK_STREAM, 0);
    apply_socket_optimizations(client_server);
    sockaddr_in c_addr{ AF_INET, htons(CLIENT_PORT) };
    c_addr.sin_addr.s_addr = INADDR_ANY;
    bind(client_server, (sockaddr*)&c_addr, sizeof(c_addr));
    listen(client_server, SOMAXCONN);

    cout << "=================================================\n";
    cout << "[SYS] MASTER CLUSTER CONTROLLER LIVE (v2 Optimized)\n";
    cout << "[SYS] Listening for WORKERS on Port " << WORKER_PORT << "\n";
    cout << "[SYS] Listening for CLIENTS on Port " << CLIENT_PORT << "\n";
    cout << "=================================================\n";

    while (true) {
        sockaddr_in caddr; int clen = sizeof(caddr);
        SOCKET client = accept(client_server, (sockaddr*)&caddr, &clen);
        thread(handle_client, client).detach();
    }

    WSACleanup(); return 0;
}

// #include <iostream>
// #include <vector>
// #include <thread>
// #include <mutex>
// #include <queue>
// #include <atomic>
// #include <chrono>
// #include <iomanip>
// #include <condition_variable>
// #include <winsock2.h>
// #include <ws2tcpip.h>

// #pragma comment(lib, "ws2_32.lib")
// using namespace std;

// // --- MASTER CONFIGURATION ---
// const int WORKER_PORT = 8080;
// const int CLIENT_PORT = 8082;
// const int CHUNK_SIZE = 512;
// const int WINDOW_SIZE = 2;
// const int SOCK_BUFFER_SIZE = 64 * 1024 * 1024; // 64MB buffer

// struct Task {
//     int id, start_row, num_rows;
//     bool assigned = false, completed = false;
// };

// // Global Job State
// mutex mtx_job;
// mutex mtx_pool;
// condition_variable cv_job_start;
// condition_variable cv_job_done;

// atomic<bool> is_job_active{ false };
// int current_N = 0;
// int tasks_remaining = 0;

// vector<Task> task_pool;
// queue<int> pending_tasks; 
// vector<float> A, B, C;

// string current_time() {
//     auto now = chrono::system_clock::now();
//     time_t time = chrono::system_clock::to_time_t(now);
//     struct tm tm_info;
//     localtime_s(&tm_info, &time);
//     char buffer[20];
//     strftime(buffer, sizeof(buffer), "%H:%M:%S", &tm_info);
//     return "[" + string(buffer) + "] ";
// }

// // Applies TCP optimizations to prevent OS from throttling data streams
// void apply_socket_optimizations(SOCKET s) {
//     int nodelay = 1;
//     setsockopt(s, IPPROTO_TCP, TCP_NODELAY, (const char*)&nodelay, sizeof(int));
//     int buf_size = SOCK_BUFFER_SIZE;
//     setsockopt(s, SOL_SOCKET, SO_SNDBUF, (const char*)&buf_size, sizeof(int));
//     setsockopt(s, SOL_SOCKET, SO_RCVBUF, (const char*)&buf_size, sizeof(int));
// }

// // OPTIMIZED: 64KB TCP Window Chunks to prevent WSAENOBUFS network crashes
// int send_all(SOCKET s, const char* d, size_t sz) {
//     size_t total = 0;
//     while (total < sz) {
//         int to_send = (int)min((size_t)65536, sz - total); 
//         int n = send(s, d + total, to_send, 0);
//         if (n <= 0) return -1;
//         total += n;
//     }
//     return 1;
// }

// int recv_all(SOCKET s, char* d, size_t sz) {
//     size_t total = 0;
//     while (total < sz) {
//         int to_recv = (int)min((size_t)65536, sz - total); 
//         int n = recv(s, d + total, to_recv, 0);
//         if (n <= 0) return -1;
//         total += n;
//     }
//     return 1;
// }

// // --- WORKER HANDLER ---
// void handle_worker(SOCKET client_sock, string ip) {
//     apply_socket_optimizations(client_sock); // Maximize per-worker throughput
//     cout << current_time() << "[NET]   Worker connected from " << ip << "\n";
//     queue<int> in_flight;

//     try {
//         unique_lock<mutex> lk(mtx_pool);
//         cv_job_start.wait(lk, [] { return is_job_active.load(); });
//         int N = current_N;
//         lk.unlock(); // THREADS UNLOCK HERE: They proceed independently from this point forward

//         if (send_all(client_sock, (char*)&N, sizeof(N)) <= 0) throw runtime_error("Net Error");

//         char worker_needs_b;
//         if (recv_all(client_sock, &worker_needs_b, 1) <= 0) throw runtime_error("Net Error");

//         if (worker_needs_b == 'Y') {
//             cout << current_time() << "[SYNC]  Sending Matrix B to " << ip << "...\n";
//             if (send_all(client_sock, (char*)B.data(), (size_t)N * N * sizeof(float)) <= 0) throw runtime_error("Net Error");
            
//             // EXPLICIT LOG: Confirms exactly when THIS worker finishes B and moves to tasks
//             cout << current_time() << "[SYNC]  Matrix B completely sent to " << ip << ". Ready for tasks!\n"; 
//         }

//         while (true) {
//             // 1. Fill Pipeline rapidly using O(1) Queue
//             while (in_flight.size() < WINDOW_SIZE) {
//                 int task_idx = -1;
//                 {
//                     lock_guard<mutex> lock(mtx_pool);
//                     if (!is_job_active) break;
//                     if (!pending_tasks.empty()) {
//                         task_idx = pending_tasks.front();
//                         pending_tasks.pop();
//                         task_pool[task_idx].assigned = true;
//                     }
//                 }
//                 if (task_idx == -1) break;

//                 Task& t = task_pool[task_idx];
//                 cout << current_time() << "[TASK]  Dispatching Task " << t.id << " to " << ip << "\n";
//                 if (send_all(client_sock, (char*)&t.start_row, sizeof(int)) <= 0) throw runtime_error("Disconnect");
//                 if (send_all(client_sock, (char*)&t.num_rows, sizeof(int)) <= 0) throw runtime_error("Disconnect");
//                 if (send_all(client_sock, (char*)(A.data() + (size_t)t.start_row * N), (size_t)t.num_rows * N * sizeof(float)) <= 0) throw runtime_error("Disconnect");
                
//                 in_flight.push(task_idx);
//             }

//             if (in_flight.empty()) break; 

//             // 2. Receive Result
//             int current_idx = in_flight.front();
//             Task& t = task_pool[current_idx];
//             if (recv_all(client_sock, (char*)(C.data() + (size_t)t.start_row * N), (size_t)t.num_rows * N * sizeof(float)) <= 0)
//                 throw runtime_error("Disconnect");

//             // 3. Complete Task
//             {
//                 lock_guard<mutex> lock(mtx_pool);
//                 task_pool[current_idx].completed = true;
//                 tasks_remaining--;
//                 in_flight.pop();
//                 cout << current_time() << "[DONE]  Task " << t.id << " from " << ip << " | Remaining: " << tasks_remaining << "\n";
//                 if (tasks_remaining == 0) cv_job_done.notify_all();
//             }
//         }
        
//         int kill_signal = -1;
//         send_all(client_sock, (char*)&kill_signal, sizeof(int));
//         cout << current_time() << "[NET]   Worker " << ip << " dismissed properly.\n";

//     }
//     catch (...) {
//         cout << current_time() << "[WARN]  Worker " << ip << " lost! Reclaiming tasks.\n";
//         lock_guard<mutex> lock(mtx_pool);
//         while (!in_flight.empty()) {
//             int reclaimed_idx = in_flight.front();
//             task_pool[reclaimed_idx].assigned = false; 
//             pending_tasks.push(reclaimed_idx); 
//             in_flight.pop();
//         }
//     }
//     closesocket(client_sock);
// }

// // --- CLIENT HANDLER ---
// void handle_client(SOCKET client_sock) {
//     apply_socket_optimizations(client_sock);
//     lock_guard<mutex> job_lock(mtx_job);

//     int N;
//     if (recv_all(client_sock, (char*)&N, sizeof(int)) <= 0) { closesocket(client_sock); return; }

//     cout << "\n=================================================\n";
//     cout << current_time() << "[CLIENT] JOB RECEIVED | Matrix Size: " << N << "x" << N << "\n";
    
//     size_t mat_sz = (size_t)N * N;
    
//     try {
//         A.resize(mat_sz); B.resize(mat_sz); C.assign(mat_sz, 0.0f);
//     } catch (const bad_alloc&) {
//         cout << "[FATAL] Memory Allocation Failed! Compile as 64-bit (x64)!\n";
//         closesocket(client_sock);
//         return;
//     }

//     cout << current_time() << "[CLIENT] Downloading Matrix A & B...\n";
//     recv_all(client_sock, (char*)A.data(), mat_sz * sizeof(float));
//     recv_all(client_sock, (char*)B.data(), mat_sz * sizeof(float));

//     // Setup Tasks
//     task_pool.clear();
//     while(!pending_tasks.empty()) pending_tasks.pop(); 

//     int id_counter = 0;
//     for (int i = 0; i < N; i += CHUNK_SIZE) {
//         task_pool.push_back({ id_counter, i, min(CHUNK_SIZE, N - i), false, false });
//         pending_tasks.push(id_counter); 
//         id_counter++;
//     }

//     auto start_time = chrono::high_resolution_clock::now();

//     {
//         lock_guard<mutex> lk(mtx_pool);
//         tasks_remaining = task_pool.size();
//         current_N = N;
//         is_job_active = true;
//     }
//     cv_job_start.notify_all(); 

//     {
//         unique_lock<mutex> lk(mtx_pool);
//         cv_job_done.wait(lk, [] { return tasks_remaining == 0; });
//         is_job_active = false;
//     }

//     auto end_time = chrono::high_resolution_clock::now();
//     chrono::duration<double> elapsed = end_time - start_time;

//     cout << current_time() << "[SUCCESS] ALL TASKS COMPLETED! Time: " << fixed << setprecision(3) << elapsed.count() << "s\n";
//     cout << current_time() << "[CLIENT] Sending Matrix C back...\n";
    
//     send_all(client_sock, (char*)C.data(), mat_sz * sizeof(float));
//     closesocket(client_sock);
    
//     cout << current_time() << "[CLIENT] Disconnected. Ready for next job.\n";
//     cout << "=================================================\n";
// }

// int main() {
//     WSADATA wsa; WSAStartup(MAKEWORD(2, 2), &wsa);

//     thread worker_listener([]() {
//         SOCKET server = socket(AF_INET, SOCK_STREAM, 0);
//         apply_socket_optimizations(server);
//         sockaddr_in addr{ AF_INET, htons(WORKER_PORT) };
//         addr.sin_addr.s_addr = INADDR_ANY;
//         bind(server, (sockaddr*)&addr, sizeof(addr));
//         listen(server, SOMAXCONN);
        
//         while (true) {
//             sockaddr_in caddr; int clen = sizeof(caddr);
//             SOCKET client = accept(server, (sockaddr*)&caddr, &clen);
//             char ip[INET_ADDRSTRLEN]; inet_ntop(AF_INET, &caddr.sin_addr, ip, INET_ADDRSTRLEN);
//             thread(handle_worker, client, string(ip)).detach();
//         }
//     });
//     worker_listener.detach();

//     SOCKET client_server = socket(AF_INET, SOCK_STREAM, 0);
//     apply_socket_optimizations(client_server);
//     sockaddr_in c_addr{ AF_INET, htons(CLIENT_PORT) };
//     c_addr.sin_addr.s_addr = INADDR_ANY;
//     bind(client_server, (sockaddr*)&c_addr, sizeof(c_addr));
//     listen(client_server, SOMAXCONN);

//     cout << "=================================================\n";
//     cout << "[SYS] MASTER CLUSTER CONTROLLER LIVE (v2 Optimized)\n";
//     cout << "[SYS] Listening for WORKERS on Port " << WORKER_PORT << "\n";
//     cout << "[SYS] Listening for CLIENTS on Port " << CLIENT_PORT << "\n";
//     cout << "=================================================\n";

//     while (true) {
//         sockaddr_in caddr; int clen = sizeof(caddr);
//         SOCKET client = accept(client_server, (sockaddr*)&caddr, &clen);
//         thread(handle_client, client).detach();
//     }

//     WSACleanup(); return 0;
// }


// // #include <iostream>
// // #include <vector>
// // #include <thread>
// // #include <mutex>
// // #include <queue>
// // #include <atomic>
// // #include <chrono>
// // #include <iomanip>
// // #include <condition_variable>
// // #include <winsock2.h>
// // #include <ws2tcpip.h>

// // #pragma comment(lib, "ws2_32.lib")
// // using namespace std;

// // // --- MASTER CONFIGURATION ---
// // const int WORKER_PORT = 8080;
// // const int CLIENT_PORT = 8082;
// // const int CHUNK_SIZE = 512;
// // const int WINDOW_SIZE = 3;

// // struct Task {
// //     int id, start_row, num_rows;
// //     bool assigned = false, completed = false;
// // };

// // // Global Job State
// // mutex mtx_job;
// // mutex mtx_pool;
// // condition_variable cv_job_start;
// // condition_variable cv_job_done;

// // atomic<bool> is_job_active{ false };
// // int current_N = 0;
// // int tasks_remaining = 0;

// // vector<Task> task_pool;
// // queue<int> pending_tasks; // NEW: O(1) Task dispatcher
// // vector<float> A, B, C;

// // string current_time() {
// //     auto now = chrono::system_clock::now();
// //     time_t time = chrono::system_clock::to_time_t(now);
// //     struct tm tm_info;
// //     localtime_s(&tm_info, &time);
// //     char buffer[20];
// //     strftime(buffer, sizeof(buffer), "%H:%M:%S", &tm_info);
// //     return "[" + string(buffer) + "] ";
// // }

// // // OPTIMIZED: 64KB TCP Window Chunks to prevent WSAENOBUFS network crashes
// // int send_all(SOCKET s, const char* d, size_t sz) {
// //     size_t total = 0;
// //     while (total < sz) {
// //         int to_send = (int)min((size_t)65536, sz - total); 
// //         int n = send(s, d + total, to_send, 0);
// //         if (n <= 0) return -1;
// //         total += n;
// //     }
// //     return 1;
// // }

// // int recv_all(SOCKET s, char* d, size_t sz) {
// //     size_t total = 0;
// //     while (total < sz) {
// //         int to_recv = (int)min((size_t)65536, sz - total); 
// //         int n = recv(s, d + total, to_recv, 0);
// //         if (n <= 0) return -1;
// //         total += n;
// //     }
// //     return 1;
// // }

// // // --- WORKER HANDLER ---
// // void handle_worker(SOCKET client_sock, string ip) {
// //     cout << current_time() << "[NET]   Worker connected from " << ip << "\n";
// //     queue<int> in_flight;

// //     try {
// //         unique_lock<mutex> lk(mtx_pool);
// //         cv_job_start.wait(lk, [] { return is_job_active.load(); });
// //         int N = current_N;
// //         lk.unlock();

// //         if (send_all(client_sock, (char*)&N, sizeof(N)) <= 0) throw runtime_error("Net Error");

// //         char worker_needs_b;
// //         if (recv_all(client_sock, &worker_needs_b, 1) <= 0) throw runtime_error("Net Error");

// //         if (worker_needs_b == 'Y') {
// //             cout << current_time() << "[SYNC]  Sending Matrix B to " << ip << "...\n";
// //             if (send_all(client_sock, (char*)B.data(), (size_t)N * N * sizeof(float)) <= 0) throw runtime_error("Net Error");
// //         }

// //         while (true) {
// //             // 1. Fill Pipeline rapidly using O(1) Queue
// //             while (in_flight.size() < WINDOW_SIZE) {
// //                 int task_idx = -1;
// //                 {
// //                     lock_guard<mutex> lock(mtx_pool);
// //                     if (!is_job_active) break;
// //                     if (!pending_tasks.empty()) {
// //                         task_idx = pending_tasks.front();
// //                         pending_tasks.pop();
// //                         task_pool[task_idx].assigned = true;
// //                     }
// //                 }
// //                 if (task_idx == -1) break;

// //                 Task& t = task_pool[task_idx];
// //                 if (send_all(client_sock, (char*)&t.start_row, sizeof(int)) <= 0) throw runtime_error("Disconnect");
// //                 if (send_all(client_sock, (char*)&t.num_rows, sizeof(int)) <= 0) throw runtime_error("Disconnect");
// //                 if (send_all(client_sock, (char*)(A.data() + (size_t)t.start_row * N), (size_t)t.num_rows * N * sizeof(float)) <= 0) throw runtime_error("Disconnect");
                
// //                 in_flight.push(task_idx);
// //             }

// //             if (in_flight.empty()) break; 

// //             // 2. Receive Result
// //             int current_idx = in_flight.front();
// //             Task& t = task_pool[current_idx];
// //             if (recv_all(client_sock, (char*)(C.data() + (size_t)t.start_row * N), (size_t)t.num_rows * N * sizeof(float)) <= 0)
// //                 throw runtime_error("Disconnect");

// //             // 3. Complete Task
// //             {
// //                 lock_guard<mutex> lock(mtx_pool);
// //                 task_pool[current_idx].completed = true;
// //                 tasks_remaining--;
// //                 in_flight.pop();
// //                 cout << current_time() << "[DONE]  Task " << t.id << " from " << ip << " | Remaining: " << tasks_remaining << "\n";
// //                 if (tasks_remaining == 0) cv_job_done.notify_all();
// //             }
// //         }
        
// //         int kill_signal = -1;
// //         send_all(client_sock, (char*)&kill_signal, sizeof(int));
// //         cout << current_time() << "[NET]   Worker " << ip << " dismissed properly.\n";

// //     }
// //     catch (...) {
// //         cout << current_time() << "[WARN]  Worker " << ip << " lost! Reclaiming tasks.\n";
// //         lock_guard<mutex> lock(mtx_pool);
// //         while (!in_flight.empty()) {
// //             int reclaimed_idx = in_flight.front();
// //             task_pool[reclaimed_idx].assigned = false; 
// //             pending_tasks.push(reclaimed_idx); // Instantly push back to available queue
// //             in_flight.pop();
// //         }
// //     }
// //     closesocket(client_sock);
// // }

// // // --- CLIENT HANDLER ---
// // void handle_client(SOCKET client_sock) {
// //     lock_guard<mutex> job_lock(mtx_job);

// //     int N;
// //     if (recv_all(client_sock, (char*)&N, sizeof(int)) <= 0) { closesocket(client_sock); return; }

// //     cout << "\n=================================================\n";
// //     cout << current_time() << "[CLIENT] JOB RECEIVED | Matrix Size: " << N << "x" << N << "\n";
    
// //     size_t mat_sz = (size_t)N * N;
    
// //     try {
// //         A.resize(mat_sz); B.resize(mat_sz); C.assign(mat_sz, 0.0f);
// //     } catch (const bad_alloc&) {
// //         cout << "[FATAL] Memory Allocation Failed! Compile as 64-bit (x64)!\n";
// //         closesocket(client_sock);
// //         return;
// //     }

// //     cout << current_time() << "[CLIENT] Downloading Matrix A & B...\n";
// //     recv_all(client_sock, (char*)A.data(), mat_sz * sizeof(float));
// //     recv_all(client_sock, (char*)B.data(), mat_sz * sizeof(float));

// //     // Setup Tasks
// //     task_pool.clear();
// //     while(!pending_tasks.empty()) pending_tasks.pop(); // Clear queue

// //     int id_counter = 0;
// //     for (int i = 0; i < N; i += CHUNK_SIZE) {
// //         task_pool.push_back({ id_counter, i, min(CHUNK_SIZE, N - i), false, false });
// //         pending_tasks.push(id_counter); // Load dispatcher
// //         id_counter++;
// //     }

// //     auto start_time = chrono::high_resolution_clock::now();

// //     {
// //         lock_guard<mutex> lk(mtx_pool);
// //         tasks_remaining = task_pool.size();
// //         current_N = N;
// //         is_job_active = true;
// //     }
// //     cv_job_start.notify_all(); 

// //     {
// //         unique_lock<mutex> lk(mtx_pool);
// //         cv_job_done.wait(lk, [] { return tasks_remaining == 0; });
// //         is_job_active = false;
// //     }

// //     auto end_time = chrono::high_resolution_clock::now();
// //     chrono::duration<double> elapsed = end_time - start_time;

// //     cout << current_time() << "[SUCCESS] ALL TASKS COMPLETED! Time: " << fixed << setprecision(3) << elapsed.count() << "s\n";
// //     cout << current_time() << "[CLIENT] Sending Matrix C back...\n";
    
// //     send_all(client_sock, (char*)C.data(), mat_sz * sizeof(float));
// //     closesocket(client_sock);
    
// //     cout << current_time() << "[CLIENT] Disconnected. Ready for next job.\n";
// //     cout << "=================================================\n";
// // }

// // int main() {
// //     WSADATA wsa; WSAStartup(MAKEWORD(2, 2), &wsa);

// //     thread worker_listener([]() {
// //         SOCKET server = socket(AF_INET, SOCK_STREAM, 0);
// //         sockaddr_in addr{ AF_INET, htons(WORKER_PORT) };
// //         addr.sin_addr.s_addr = INADDR_ANY;
// //         bind(server, (sockaddr*)&addr, sizeof(addr));
// //         listen(server, SOMAXCONN);
        
// //         while (true) {
// //             sockaddr_in caddr; int clen = sizeof(caddr);
// //             SOCKET client = accept(server, (sockaddr*)&caddr, &clen);
// //             char ip[INET_ADDRSTRLEN]; inet_ntop(AF_INET, &caddr.sin_addr, ip, INET_ADDRSTRLEN);
// //             thread(handle_worker, client, string(ip)).detach();
// //         }
// //     });
// //     worker_listener.detach();

// //     SOCKET client_server = socket(AF_INET, SOCK_STREAM, 0);
// //     sockaddr_in c_addr{ AF_INET, htons(CLIENT_PORT) };
// //     c_addr.sin_addr.s_addr = INADDR_ANY;
// //     bind(client_server, (sockaddr*)&c_addr, sizeof(c_addr));
// //     listen(client_server, SOMAXCONN);

// //     cout << "=================================================\n";
// //     cout << "[SYS] MASTER CLUSTER CONTROLLER LIVE (v2 Optimized)\n";
// //     cout << "[SYS] Listening for WORKERS on Port " << WORKER_PORT << "\n";
// //     cout << "[SYS] Listening for CLIENTS on Port " << CLIENT_PORT << "\n";
// //     cout << "=================================================\n";

// //     while (true) {
// //         sockaddr_in caddr; int clen = sizeof(caddr);
// //         SOCKET client = accept(client_server, (sockaddr*)&caddr, &clen);
// //         thread(handle_client, client).detach();
// //     }

// //     WSACleanup(); return 0;
// // }

// // // #include <iostream>
// // // #include <vector>
// // // #include <thread>
// // // #include <mutex>
// // // #include <queue>
// // // #include <atomic>
// // // #include <chrono>
// // // #include <iomanip>
// // // #include <condition_variable>
// // // #include <winsock2.h>
// // // #include <ws2tcpip.h>

// // // #pragma comment(lib, "ws2_32.lib")
// // // using namespace std;

// // // // --- MASTER CONFIGURATION ---
// // // const int WORKER_PORT = 8080;
// // // const int CLIENT_PORT = 8082;
// // // const int CHUNK_SIZE = 512;
// // // const int WINDOW_SIZE = 3;

// // // struct Task {
// // //     int id, start_row, num_rows;
// // //     bool assigned = false, completed = false;
// // // };

// // // // Global Job State
// // // mutex mtx_job;               // Ensures only one Client job is processed at a time
// // // mutex mtx_pool;              // Protects task_pool and shared state below
// // // condition_variable cv_job_start;
// // // condition_variable cv_job_done;

// // // atomic<bool> is_job_active{ false };
// // // int current_N = 0;
// // // int tasks_remaining = 0;

// // // vector<Task> task_pool;
// // // vector<float> A, B, C;

// // // string current_time() {
// // //     auto now = chrono::system_clock::now();
// // //     time_t time = chrono::system_clock::to_time_t(now);
// // //     struct tm tm_info;
// // //     localtime_s(&tm_info, &time);
// // //     char buffer[20];
// // //     strftime(buffer, sizeof(buffer), "%H:%M:%S", &tm_info);
// // //     return "[" + string(buffer) + "] ";
// // // }

// // // // Hardened network functions to safely handle huge matrices
// // // int send_all(SOCKET s, const char* d, size_t sz) {
// // //     size_t total = 0;
// // //     while (total < sz) {
// // //         int to_send = (int)min((size_t)10485760, sz - total); // 10MB chunks
// // //         int n = send(s, d + total, to_send, 0);
// // //         if (n <= 0) return -1;
// // //         total += n;
// // //     }
// // //     return 1;
// // // }

// // // int recv_all(SOCKET s, char* d, size_t sz) {
// // //     size_t total = 0;
// // //     while (total < sz) {
// // //         int to_recv = (int)min((size_t)10485760, sz - total); // 10MB chunks
// // //         int n = recv(s, d + total, to_recv, 0);
// // //         if (n <= 0) return -1;
// // //         total += n;
// // //     }
// // //     return 1;
// // // }

// // // // --- WORKER HANDLER ---
// // // void handle_worker(SOCKET client_sock, string ip) {
// // //     cout << current_time() << "[NET]   Worker connected from " << ip << "\n";
// // //     queue<int> in_flight;

// // //     try {
// // //         // 1. Wait until a client submits a job
// // //         unique_lock<mutex> lk(mtx_pool);
// // //         cv_job_start.wait(lk, [] { return is_job_active.load(); });
// // //         int N = current_N;
// // //         lk.unlock();

// // //         // 2. Sync Configuration
// // //         if (send_all(client_sock, (char*)&N, sizeof(N)) <= 0) throw runtime_error("Net Error");

// // //         char worker_needs_b;
// // //         if (recv_all(client_sock, &worker_needs_b, 1) <= 0) throw runtime_error("Net Error");

// // //         if (worker_needs_b == 'Y') {
// // //             cout << current_time() << "[SYNC]  Sending Matrix B to " << ip << "...\n";
// // //             if (send_all(client_sock, (char*)B.data(), (size_t)N * N * sizeof(float)) <= 0) throw runtime_error("Net Error");
// // //         }

// // //         // 3. Task Processing Loop
// // //         while (true) {
// // //             // Fill Pipeline
// // //             while (in_flight.size() < WINDOW_SIZE) {
// // //                 int task_idx = -1;
// // //                 {
// // //                     lock_guard<mutex> lock(mtx_pool);
// // //                     if (!is_job_active) break;
// // //                     for (int i = 0; i < task_pool.size(); i++) {
// // //                         if (!task_pool[i].assigned && !task_pool[i].completed) {
// // //                             task_pool[i].assigned = true; task_idx = i; break;
// // //                         }
// // //                     }
// // //                 }
// // //                 if (task_idx == -1) break;

// // //                 Task& t = task_pool[task_idx];
// // //                 if (send_all(client_sock, (char*)&t.start_row, sizeof(int)) <= 0) throw runtime_error("Disconnect");
// // //                 if (send_all(client_sock, (char*)&t.num_rows, sizeof(int)) <= 0) throw runtime_error("Disconnect");
// // //                 if (send_all(client_sock, (char*)(A.data() + (size_t)t.start_row * N), (size_t)t.num_rows * N * sizeof(float)) <= 0) throw runtime_error("Disconnect");
// // //                 in_flight.push(task_idx);
// // //             }

// // //             // If no tasks were grabbed, all work is distributed/done
// // //             if (in_flight.empty()) break; 

// // //             // Receive Result
// // //             int current_idx = in_flight.front();
// // //             Task& t = task_pool[current_idx];
// // //             if (recv_all(client_sock, (char*)(C.data() + (size_t)t.start_row * N), (size_t)t.num_rows * N * sizeof(float)) <= 0)
// // //                 throw runtime_error("Disconnect");

// // //             // Mark completed
// // //             {
// // //                 lock_guard<mutex> lock(mtx_pool);
// // //                 task_pool[current_idx].completed = true;
// // //                 tasks_remaining--;
// // //                 in_flight.pop();
// // //                 cout << current_time() << "[DONE]  Task " << t.id << " from " << ip << " | Remaining: " << tasks_remaining << "\n";
// // //                 if (tasks_remaining == 0) cv_job_done.notify_all();
// // //             }
// // //         }
        
// // //         // Signal Worker to shut down and prepare for next job
// // //         int kill_signal = -1;
// // //         send_all(client_sock, (char*)&kill_signal, sizeof(int));
// // //         cout << current_time() << "[NET]   Worker " << ip << " dismissed properly.\n";

// // //     }
// // //     catch (...) {
// // //         cout << current_time() << "[WARN]  Worker " << ip << " lost! Reclaiming tasks.\n";
// // //         lock_guard<mutex> lock(mtx_pool);
// // //         while (!in_flight.empty()) {
// // //             task_pool[in_flight.front()].assigned = false; // Put back into pool
// // //             in_flight.pop();
// // //         }
// // //     }
// // //     closesocket(client_sock);
// // // }

// // // // --- CLIENT HANDLER ---
// // // void handle_client(SOCKET client_sock) {
// // //     lock_guard<mutex> job_lock(mtx_job); // Ensure only 1 client processed at a time

// // //     int N;
// // //     if (recv_all(client_sock, (char*)&N, sizeof(int)) <= 0) { closesocket(client_sock); return; }

// // //     cout << "\n=================================================\n";
// // //     cout << current_time() << "[CLIENT] JOB RECEIVED | Matrix Size: " << N << "x" << N << "\n";
    
// // //     size_t mat_sz = (size_t)N * N;
    
// // //     // Allocate Memory Safely
// // //     A.resize(mat_sz); B.resize(mat_sz); C.assign(mat_sz, 0.0f);

// // //     cout << current_time() << "[CLIENT] Downloading Matrix A...\n";
// // //     recv_all(client_sock, (char*)A.data(), mat_sz * sizeof(float));
    
// // //     cout << current_time() << "[CLIENT] Downloading Matrix B...\n";
// // //     recv_all(client_sock, (char*)B.data(), mat_sz * sizeof(float));

// // //     // Setup Tasks
// // //     task_pool.clear();
// // //     int id_counter = 0;
// // //     for (int i = 0; i < N; i += CHUNK_SIZE) {
// // //         task_pool.push_back({ id_counter++, i, min(CHUNK_SIZE, N - i), false, false });
// // //     }

// // //     auto start_time = chrono::high_resolution_clock::now();

// // //     // Activate the Job, unfreezing waiting workers
// // //     {
// // //         lock_guard<mutex> lk(mtx_pool);
// // //         tasks_remaining = task_pool.size();
// // //         current_N = N;
// // //         is_job_active = true;
// // //     }
// // //     cv_job_start.notify_all(); 

// // //     // Wait until the grid computes everything
// // //     {
// // //         unique_lock<mutex> lk(mtx_pool);
// // //         cv_job_done.wait(lk, [] { return tasks_remaining == 0; });
// // //         is_job_active = false;
// // //     }

// // //     auto end_time = chrono::high_resolution_clock::now();
// // //     chrono::duration<double> elapsed = end_time - start_time;

// // //     cout << current_time() << "[SUCCESS] ALL TASKS COMPLETED! Time: " << fixed << setprecision(3) << elapsed.count() << "s\n";
// // //     cout << current_time() << "[CLIENT] Sending Matrix C back...\n";
    
// // //     send_all(client_sock, (char*)C.data(), mat_sz * sizeof(float));
// // //     closesocket(client_sock);
    
// // //     cout << current_time() << "[CLIENT] Disconnected. Ready for next job.\n";
// // //     cout << "=================================================\n";
// // // }

// // // int main() {
// // //     WSADATA wsa; WSAStartup(MAKEWORD(2, 2), &wsa);

// // //     // 1. Thread to constantly accept workers
// // //     thread worker_listener([]() {
// // //         SOCKET server = socket(AF_INET, SOCK_STREAM, 0);
// // //         sockaddr_in addr{ AF_INET, htons(WORKER_PORT) };
// // //         addr.sin_addr.s_addr = INADDR_ANY;
// // //         bind(server, (sockaddr*)&addr, sizeof(addr));
// // //         listen(server, SOMAXCONN);
        
// // //         while (true) {
// // //             sockaddr_in caddr; int clen = sizeof(caddr);
// // //             SOCKET client = accept(server, (sockaddr*)&caddr, &clen);
// // //             char ip[INET_ADDRSTRLEN]; inet_ntop(AF_INET, &caddr.sin_addr, ip, INET_ADDRSTRLEN);
// // //             thread(handle_worker, client, string(ip)).detach();
// // //         }
// // //     });
// // //     worker_listener.detach();

// // //     // 2. Main Thread accepts Clients
// // //     SOCKET client_server = socket(AF_INET, SOCK_STREAM, 0);
// // //     sockaddr_in c_addr{ AF_INET, htons(CLIENT_PORT) };
// // //     c_addr.sin_addr.s_addr = INADDR_ANY;
// // //     bind(client_server, (sockaddr*)&c_addr, sizeof(c_addr));
// // //     listen(client_server, SOMAXCONN);

// // //     cout << "=================================================\n";
// // //     cout << "[SYS] MASTER CLUSTER CONTROLLER LIVE\n";
// // //     cout << "[SYS] Listening for WORKERS on Port " << WORKER_PORT << "\n";
// // //     cout << "[SYS] Listening for CLIENTS on Port " << CLIENT_PORT << "\n";
// // //     cout << "=================================================\n";

// // //     while (true) {
// // //         sockaddr_in caddr; int clen = sizeof(caddr);
// // //         SOCKET client = accept(client_server, (sockaddr*)&caddr, &clen);
// // //         thread(handle_client, client).detach();
// // //     }

// // //     WSACleanup();
// // //     return 0;
// // // }