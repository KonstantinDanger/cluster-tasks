#include <iostream>
#include <fstream>
#include <vector>
#include <string>
#include <sstream>
#include <mpi.h>

using namespace std;
static string MATRIX_DIR = "bcsstk17.mtx";

struct Pair { int col; double val; };
bool ReadMTX(const string&, vector<vector<Pair>>&, int&, int&);

int main(int argc, char** argv) {
    MPI_Init(&argc, &argv);

    int rank, size;
    MPI_Comm_rank(MPI_COMM_WORLD, &rank);
    MPI_Comm_size(MPI_COMM_WORLD, &size);

    vector<vector<Pair>> A;
    vector<double> x = {1.0, 0.0, -1.0, 0.0}; // довільний вектор, на який буде множитись матриця
    int nrows = 0, ncols = 0;

    
    // 1. Rank 0 читає матрицю
    if (rank == 0) {
        if (!ReadMTX(MATRIX_DIR, A, nrows, ncols)) {
            cerr << "Failed to read matrix\n";
            MPI_Abort(MPI_COMM_WORLD, 1);
        }

        // Якщо матриця довша — доповнюється нулями
        if ((int)x.size() < ncols)
            x.resize(ncols, 0.0);
    }

    
    // 2. Розсилаємо nrows, ncols
    MPI_Bcast(&nrows, 1, MPI_INT, 0, MPI_COMM_WORLD);
    MPI_Bcast(&ncols, 1, MPI_INT, 0, MPI_COMM_WORLD);

    
    // 3. Розсилаємо x всім процесам
    if (rank != 0) x.resize(ncols);
    MPI_Bcast(x.data(), ncols, MPI_DOUBLE, 0, MPI_COMM_WORLD);

    
    // 4. Розсилаємо матрицю A
    if (rank != 0) A.resize(nrows);

    for (int i = 0; i < nrows; i++) {
        int sz = (rank == 0 ? A[i].size() : 0);
        MPI_Bcast(&sz, 1, MPI_INT, 0, MPI_COMM_WORLD);

        if (rank != 0) A[i].resize(sz);

        MPI_Bcast(A[i].data(), sz * sizeof(Pair), MPI_BYTE, 0, MPI_COMM_WORLD);
    }

    
    // 5. Розподіл рядків між процесами
    int base = nrows / size;
    int extra = nrows % size;

    int start = rank * base + min(rank, extra);
    int count = base + (rank < extra ? 1 : 0);
    int end = start + count;

    // 6. Локальне обчислення y
    double time_start = MPI_Wtime(); // Запам'ятовуємо час до виконання

    vector<double> y_local(count, 0.0);
    
    for (int i = start; i < end; i++) {
        double s = 0.0;
        for (auto &p : A[i])
        s += p.val * x[p.col];
        y_local[i - start] = s;
    }
    
    double time_end = MPI_Wtime(); // Запам'ятовуємо час після виконання
    double elapsed_time = time_end - time_start; //Час роботи процеса

    // Vаксимальний час виконання серед усіх процесів
    double max_execution_time;
    MPI_Reduce(&elapsed_time, &max_execution_time, 1, MPI_DOUBLE, MPI_MAX, 0, MPI_COMM_WORLD);

    // 7. Збираємо результат
    vector<int> recvcounts(size), displs(size);
    for (int r = 0; r < size; r++)
        recvcounts[r] = base + (r < extra ? 1 : 0);

    displs[0] = 0;
    for (int r = 1; r < size; r++)
        displs[r] = displs[r-1] + recvcounts[r-1];

    vector<double> y;
    if (rank == 0) y.resize(nrows);

    MPI_Gatherv(y_local.data(), count, MPI_DOUBLE,
                rank == 0 ? y.data() : nullptr,
                recvcounts.data(), displs.data(),
                MPI_DOUBLE, 0, MPI_COMM_WORLD);

    
    // 8. Виведення
    if (rank == 0) {
        cout << "Processes count : " << size << "\n";
        cout << "Max execution time : " << max_execution_time << "\n";

        cout << "\nResults:\n";
        for (int i = 0; i < 10 && i < y.size(); i++) 
            cout << i+1 << ". " << y[i] << "\n";
    }

    MPI_Finalize();
    return 0;
}

// Ф-ція зчитування матриці з файлу
bool ReadMTX(const string& fname, vector<vector<Pair>>& rows, int& nrows, int& ncols)
{
    ifstream fin(fname);
    if (!fin.is_open()) return false;

    string line;

    // Пропускаємо коментарі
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