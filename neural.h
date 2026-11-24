#pragma once
#include <vector>

struct Neural {
    double value = 0.0;
    double bias = 0.0;
    double sum = 0.0;
    double gradWI = 0.0;
    double cost = 0.0;
    std::vector<double> weights;
    std::vector<Neural*> nextNeural;
};

struct Layer {
    std::vector<Neural> neurals;
};

struct Image {
    std::vector<double> targets;
    Layer input;
};

struct Sample {
    std::string path;
    int label;
};