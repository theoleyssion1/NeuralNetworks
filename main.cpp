#include <iostream>
#include "neural.h"

static int png_Size = 32 * 32;
static int nbrHiddenLayer = 3;
static int nbrNeuralOnhiddenLayer = 20;
static int nbrOutPutNeural = 10;

void initLayer(Layer &input, Layer &output, std::vector<Layer> &total)
{
    for (std::size_t i = 0; i < total.size(); ++i) {
        total[i].neurals.resize(nbrNeuralOnhiddenLayer);
    }

    if (!total.empty()) {
        for (std::size_t i = 0; i < input.neurals.size(); ++i) {
            for (std::size_t j = 0; j < total[0].neurals.size(); ++j) {
                input.neurals[i].nextNeural.push_back(&total[0].neurals[j]);
                input.neurals[i].weights.push_back(0.0);
            }
        }

        for (std::size_t i = 0; i + 1 < total.size(); ++i) {
            for (std::size_t j = 0; j < total[i].neurals.size(); ++j) {
                for (std::size_t k = 0; k < total[i + 1].neurals.size(); ++k) {
                    total[i].neurals[j].nextNeural.push_back(&total[i + 1].neurals[k]);
                    total[i].neurals[j].weights.push_back(0.0);
                }
            }
        }

        Layer& lastHidden = total.back();
        for (std::size_t i = 0; i < lastHidden.neurals.size(); ++i) {
            for (std::size_t j = 0; j < output.neurals.size(); ++j) {
                lastHidden.neurals[i].nextNeural.push_back(&output.neurals[j]);
                lastHidden.neurals[i].weights.push_back(0.0);
            }
        }
    }
}

double resetSum(Layer& layer)
{
    for (Neural& n : layer.neurals) {
        n.sum = 0;
    }
}

double sigmoide(double x)
{
    if (x >= 0) {
        double z = std::exp(-x);
        return 1 / (1 + z);
    }
    else {
        double z = std::exp(x);
        return z / (1 + z);
    }
}

void propagate_layer(Layer& current, Layer& next)
{
    resetSum(next);

    for (const Neural& n : current.neurals) {
        for (int i = 0; i < n.nextNeural.size(); ++i) {
            n.nextNeural[i]->sum += n.value * n.weights[i];
        }
    }

    for (Neural& target : next.neurals) {
        target.value = sigmoide(target.sum + target.bias);
    }
}

int main()
{
    Layer inputlayer;
    Layer outputlayer;
    inputlayer.neurals.resize(png_Size);
    outputlayer.neurals.resize(nbrOutPutNeural);

    std::vector<Layer> TotalHiddenLayer(nbrHiddenLayer);

    initLayer(inputlayer, outputlayer, TotalHiddenLayer);

    std::cout << "hello world !\n";
    return 0;
}