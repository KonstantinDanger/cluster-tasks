#include <cuda_runtime.h> // Базові функції CUDA
#include <cusolverDn.h> // Розв'язання систем рівнянь
#include <cublas_v2.h> // Лінійна алгебра на GPU
#include <iostream>
#include <fstream>
#include <sstream>
#include <cstdlib>
#include <string>
#include <vector>
#include <ctime>
#include <cmath>

using namespace std;

static int MAX_MATRIX_ROWS = 3000;
static string MATRIX_DIR = "bcsstk17.mtx";

struct Pair { int col; double val; };

bool ReadMTX(const string&, vector<vector<Pair>>&, int&, int&); // Читання матриці .mtx
void ConvertToDense(const vector<vector<Pair>>&, vector<double>&, int, int); // Конвертація розрідженої матриці у щільний формат
void SolveSystemCPU(vector<double>, vector<double>, vector<double>&, int); // Розв'язання задачі послідовно на CPU методом Гауса
void SolveSystemGPU(const vector<double>&, const vector<double>&, vector<double>&, int); // Розв'язання задачі на GPU

// Макрос для перевірки помилок
#define CUDA_CHECK(call) \
    do { \
        cudaError_t err = call; \
        if (err != cudaSuccess) { \
            cerr << "CUDA error at " << __FILE__ << ":" << __LINE__ << " - " \
                 << cudaGetErrorString(err) << endl; \
            exit(1); \
        } \
    } while(0)

int main() {
    srand(time(NULL));
    
    vector<vector<Pair>> A_sparse;
    int nrows = 0, ncols = 0;
    
    // 1. Читаємо матрицю
    cout << "Зчитування матриці з файлу " << MATRIX_DIR << "...\n";
    if (!ReadMTX(MATRIX_DIR, A_sparse, nrows, ncols)) {
        cerr << "Помилка читання матриці\n";
        return 1;
    }
    
    // Обмеження розміра для демонстрації (для великих матриць потрібно більше пам'яті GPU)
    if (nrows > MAX_MATRIX_ROWS) {
        cout << "УВАГА: Матриця занадто велика (" << nrows << "x" << ncols 
             << "), обмежуємо до " << MAX_MATRIX_ROWS << "x" << MAX_MATRIX_ROWS << " для демонстрації\n";
        nrows = ncols = MAX_MATRIX_ROWS;
        A_sparse.resize(MAX_MATRIX_ROWS);
    }

    cout << "Матриця: " << nrows << "x" << ncols << "\n\n";
    
    // 2. Конвертація у щільний формат
    vector<double> A_dense(nrows * ncols, 0.0);
    ConvertToDense(A_sparse, A_dense, nrows, ncols);
    
    // 3. Генеруємо випадковий вектор b
    vector<double> b(nrows);
    cout << "Генерація випадкового вектора b...\n";
    for (int i = 0; i < nrows; i++) {
        b[i] = (double)rand() / RAND_MAX * 10.0 - 5.0; // [-5, 5]
    }
    
    cout << "Перші 5 елементів b: ";
    for (int i = 0; i < min(5, nrows); i++)
        cout << b[i] << " ";
    cout << "\n\n";
    
    // 4. Розв'язок на CPU
    cout << "--- Розв'язок на CPU (послідовний) ---\n";
    vector<double> x_cpu;
    clock_t start_cpu = clock();
    SolveSystemCPU(A_dense, b, x_cpu, nrows);
    clock_t end_cpu = clock();
    double time_cpu = double(end_cpu - start_cpu) / CLOCKS_PER_SEC;
    
    cout << "Час виконання CPU: " << time_cpu * 1000.0 << " мс\n";
    cout << "Перші 5 елементів x (CPU): ";
    for (int i = 0; i < min(5, (int)x_cpu.size()); i++)
        cout << x_cpu[i] << " ";
    cout << "\n\n";
    
    // 5. Розв'язок на GPU
    cout << "--- Розв'язок на GPU ---\n";
    vector<double> x_gpu;
    
    cudaEvent_t start_gpu, stop_gpu; // Точно вимірює час роботи GPU
    cudaEventCreate(&start_gpu); // Створення події для вимірювання часу
    cudaEventCreate(&stop_gpu);
    
    cudaEventRecord(start_gpu); // Засікаємо початок
    SolveSystemGPU(A_dense, b, x_gpu, nrows);
    cudaEventRecord(stop_gpu); // Засікаємо кінець
    cudaEventSynchronize(stop_gpu); // Чекаємо завершення GPU
    
    float time_gpu_ms = 0;
    cudaEventElapsedTime(&time_gpu_ms, start_gpu, stop_gpu); // Обрахування часу виконання
    
    cout << "Час виконання GPU: " << time_gpu_ms << " мс\n";
    cout << "Перші 5 елементів x (GPU): ";
    for (int i = 0; i < min(5, (int)x_gpu.size()); i++)
        cout << x_gpu[i] << " ";
    cout << "\n\n";
    
    // 6. Порівняння результатів
    cout << "--- ПОРІВНЯННЯ ---\n";
    cout << "Прискорення (CPU/GPU): " << (time_cpu * 1000.0) / time_gpu_ms << "x\n";
    
    cudaEventDestroy(start_gpu);
    cudaEventDestroy(stop_gpu);
    
    return 0;
}

// Читання матриці з MTX файлу
bool ReadMTX(const string& fname, vector<vector<Pair>>& rows, int& nrows, int& ncols) {
    ifstream fin(fname);
    if (!fin.is_open()) return false;
    
    string line;
    do { getline(fin, line); }
    while (line[0] == '%');
    
    stringstream ss(line);
    int nnz;
    ss >> nrows >> ncols >> nnz;
    
    rows.assign(nrows, {});
    
    int r, c;
    double v;
    for (int k = 0; k < nnz; k++) {
        fin >> r >> c >> v;
        rows[r - 1].push_back({c - 1, v});
    }
    
    return true;
}

// Конвертація sparse -> dense
void ConvertToDense(const vector<vector<Pair>>& sparse, vector<double>& dense, int nrows, int ncols) {
    for (int i = 0; i < nrows; i++) {
        for (const auto& p : sparse[i]) {
            dense[i * ncols + p.col] = p.val;
        }
    }
}

// Розв'язок на CPU методом Гауса з частковим вибором
void SolveSystemCPU(vector<double> A, vector<double> b, vector<double>& x, int n) {
    x.resize(n); 
    
    // Пряма елімінація з частковим вибором
    for (int k = 0; k < n; k++) {
        // Пошук максимального елемента в стовпці
        int max_row = k;

        // Пошук максимуму серед елементів A[i][k], де i > k
        double max_val = fabs(A[k * n + k]);
        for (int i = k + 1; i < n; i++) {
            if (fabs(A[i * n + k]) > max_val) {
                max_val = fabs(A[i * n + k]);
                max_row = i;
            }
        }
        
        // Обмін рядків
        if (max_row != k) {
            for (int j = 0; j < n; j++)
                swap(A[k * n + j], A[max_row * n + j]);
            swap(b[k], b[max_row]);
        }
        
        // Елімінація (обнулення елементів під діагоналлю)
        for (int i = k + 1; i < n; i++) {
            double factor = A[i * n + k] / A[k * n + k];
            for (int j = k; j < n; j++)
                A[i * n + j] -= factor * A[k * n + j];
            b[i] -= factor * b[k];
        }
    }
    
    // Зворотня підстановка 
    for (int i = n - 1; i >= 0; i--) {
        x[i] = b[i];
        for (int j = i + 1; j < n; j++)
            x[i] -= A[i * n + j] * x[j];
        x[i] /= A[i * n + i];
    }
}

// Розв'язок на GPU за допомогою cuSOLVER
void SolveSystemGPU(const vector<double>& A, const vector<double>& b, vector<double>& x, int n) {
    x.resize(n);
    
    cusolverDnHandle_t cusolverH = NULL; // Обробник cuSOLVER
    cudaStream_t stream = NULL; // Потік виконання
    
    cusolverDnCreate(&cusolverH); // Ініціалізація cuSOLVER
    cudaStreamCreateWithFlags(&stream, cudaStreamNonBlocking); 
    cusolverDnSetStream(cusolverH, stream); // Прив'язка до потоку
    
    // Виділення пам'яті на GPU
    double *d_A = NULL; // Матриця A на GPU
    double *d_b = NULL; // Вектор b на GPU
    int *d_Ipiv = NULL; // Вектор перестановок (pivot indices)
    int *d_info = NULL; // Інформація про успішність операції
    
    // Виділення пам'яті (d_ = device = GPU)
    CUDA_CHECK(cudaMalloc((void**)&d_A, sizeof(double) * n * n));
    CUDA_CHECK(cudaMalloc((void**)&d_b, sizeof(double) * n));
    CUDA_CHECK(cudaMalloc((void**)&d_Ipiv, sizeof(int) * n));
    CUDA_CHECK(cudaMalloc((void**)&d_info, sizeof(int)));
    
    // Копіювання даних з CPU на GPU
    CUDA_CHECK(cudaMemcpy(d_A, A.data(), sizeof(double) * n * n, cudaMemcpyHostToDevice));
    CUDA_CHECK(cudaMemcpy(d_b, b.data(), sizeof(double) * n, cudaMemcpyHostToDevice));
    
    // Запит розміру робочої пам'яті
    int Lwork = 0;
    cusolverDnDgetrf_bufferSize(cusolverH, n, n, d_A, n, &Lwork);
    
    // Виділення робочої пам'яті
    double *d_work = NULL;
    CUDA_CHECK(cudaMalloc((void**)&d_work, sizeof(double) * Lwork));
    
        cusolverDnDgetrf(
        cusolverH, // обробник
        n, n, // розміри матриці
        d_A, // вхід/вихід: матриця A перезаписується на L та U
        n, // leading dimension
        d_work, // робоча пам'ять
        d_Ipiv, // вихід: вектор перестановок
        d_info // вихід: 0 = успіх, > 0 = помилка
    );
    // Робота всередині
    // 1. Розподіл роботи на тисячі потоків GPU
    // 2. Паралельне виконання операцій над матрицею
    // 3. Використання shared memory для швидкого доступу
    // 4. Оптимізовані алгоритми від NVIDIA


    // Розв'язок системи
    cusolverDnDgetrs(cusolverH, CUBLAS_OP_N, n, 1, d_A, n, d_Ipiv, d_b, n, d_info);
    
    // Копіювання результату назад з GPU до CPU
    CUDA_CHECK(cudaMemcpy(x.data(), d_b, sizeof(double) * n, cudaMemcpyDeviceToHost));
    
    // Очищення пам'яті
    cudaFree(d_A);
    cudaFree(d_b);
    cudaFree(d_Ipiv);
    cudaFree(d_info);
    cudaFree(d_work);
    
    cusolverDnDestroy(cusolverH);
    cudaStreamDestroy(stream);
}