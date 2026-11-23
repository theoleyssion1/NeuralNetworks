#pragma once
#include <vector>

struct Neural {
    double value = 0.0;
    double bias = 0.0;
    double sum;
    std::vector<double> weights;
    std::vector<Neural*> nextNeural;
};

struct Layer {
    std::vector<Neural> neurals;
};