#include "neuralnetwork.h"

static double LearningRate = 0.1;

double neuralCost(Layer& layer, std::vector<double>& targets)
{
    double totalCost = 0.0;

    for (int i = 0; i < layer.neurals.size(); ++i) {
        Neural& n = layer.neurals[i];
        double diff = targets[i] - n.value;
        n.cost = diff * diff;
        totalCost += n.cost;
    }
    return totalCost;
}

void UpdateWeight(Layer& layer)
{
    for (int i = 0; i < layer.neurals.size(); ++i) {
        Neural& n = layer.neurals[i];
        for (int j = 0; j < n.nextNeural.size(); j++) {
            n.weights[j] += (n.value * n.nextNeural[j]->gradWI) * LearningRate;
        }
    }
}

void UpdateBias(Layer& layer)
{
    for (int i = 0; i < layer.neurals.size(); ++i) {
        Neural& n = layer.neurals[i];
        n.bias += n.gradWI * LearningRate;
    }
}