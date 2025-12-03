#include <iostream>
#include <vector>
#include <fstream>
#include <sstream>
#include <omp.h>

using namespace std;

static const string CSV_FILE_NAME = "XLP.csv"; 

// Функція для читання CSV (тільки колонку Close)
vector<double> readCsv(const string& filename) {
vector<double> prices;
    ifstream file(filename);
    if (!file.is_open()) {
        cerr << "Не вдалося відкрити файл: " << filename << endl;
        return prices;
    }

    string line;
    int skipped_lines = 0;

    // Пропускаємо заголовок
    if (!getline(file, line)) {
        cerr << "Файл порожній!" << endl;
        return prices;
    }

    while (getline(file, line)) {
        stringstream ss(line);
        string date, open, high, low, close, volume;

        getline(ss, date, ',');
        getline(ss, open, ',');
        getline(ss, high, ',');
        getline(ss, low, ',');
        getline(ss, close, ',');
        getline(ss, volume, ',');

        // Перевірка, чи Close не порожнє
        if (close.empty()) {
            skipped_lines++;
            continue;
        }

        try {
            prices.push_back(stod(close));
        } catch (const invalid_argument& e) {
            skipped_lines++;
        } catch (const out_of_range& e) {
            skipped_lines++;
        }
    }

    if (skipped_lines > 0) {
        cout << "Пропущено " << skipped_lines << " рядків через некоректні дані.\n";
    }

    return prices;
}

// Розрахунок простого рухомого середнього
vector<double> movingAverage(const vector<double>& prices, int N) {
    int size = prices.size();
    vector<double> sma(size, 0.0);

    #pragma omp parallel for
    for (int i = N-1; i < size; ++i) {
        double sum = 0.0;
        for (int j = 0; j < N; ++j) {
            sum += prices[i-j];
        }
        sma[i] = sum / N;
    }
    return sma;
}

// Розрахунок зваженого рухомого середнього
vector<double> weightedMovingAverage(const vector<double>& prices, int N) {
    int size = prices.size();
    vector<double> wma(size, 0.0);
    vector<int> weights(N);
    int weight_sum = 0;
    for (int i = 0; i < N; ++i) {
        weights[i] = i + 1; // лінійні ваги
        weight_sum += weights[i];
    }

    #pragma omp parallel for
    for (int i = N-1; i < size; ++i) {
        double sum = 0.0;
        for (int j = 0; j < N; ++j) {
            sum += weights[j] * prices[i-j];
        }
        wma[i] = sum / weight_sum;
    }
    return wma;
}

// Обчислення середньоквадратичної помилки (MSE)
double meanSquaredError(const vector<double>& predicted, const vector<double>& actual, int N) {
    double error = 0.0;
    int count = 0;
    for (size_t i = N; i < predicted.size(); ++i) {
        if (predicted[i] == 0) continue; 
        error += (predicted[i] - actual[i]) * (predicted[i] - actual[i]);
        count++;
    }
    return error / count;
}

int main(int argc, char** argv) {
    string filename = CSV_FILE_NAME; 

    if (argc < 3) {
        cout << "Кількість потоків: " << argv[0]  << "\n";
        return 1;
    }
    
    int num_threads = atoi(argv[1]);
    int window_size = atoi(argv[2]);
    
    omp_set_num_threads(num_threads); // Задання кількості потоків OpenMP
    vector<double> prices = readCsv(filename);

    vector<double> sma = movingAverage(prices, window_size);
    vector<double> wma = weightedMovingAverage(prices, window_size);

    // Прогноз на наступний крок
    double forecast_sma = sma.back();
    double forecast_wma = wma.back();

    cout << "Прогноз ціни на наступний день на основі простого рухомого середнього: " << forecast_sma << endl;
    cout << "Прогноз ціни на наступний день на основі зваженого рухомого середнього: " << forecast_wma << endl;

    double mse_sma = meanSquaredError(sma, prices, window_size);
    double mse_wma = meanSquaredError(wma, prices, window_size);

    cout << "\nПохибка прогнозу для простого рухомого середнього:" << endl;
    cout << "Похибка: " << mse_sma << endl;

    cout << "\nПохибка прогнозу для зваженого рухомого середнього:" << endl;
    cout << "Похибка: " << mse_wma << endl;

    return 0;
}


