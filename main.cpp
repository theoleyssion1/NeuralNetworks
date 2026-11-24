#include <iostream>
#include <cmath>
#include <random>
#include <vector>

#define STB_IMAGE_IMPLEMENTATION
#include "stb_image.h"
#include "neural.h"

static int png_Size = 32 * 32;
static int nbrHiddenLayer = 3;
static int nbrNeuralOnhiddenLayer = 20;
static int nbrOutPutNeural = 10;
static double LearningRate = 0.2;

void initLayer(Layer& input, Layer& output, std::vector<Layer>& total)
{
    std::mt19937 rng(42);
    std::uniform_real_distribution<double> dist(-0.5, 0.5);

    for (std::size_t i = 0; i < total.size(); ++i) {
        total[i].neurals.resize(nbrNeuralOnhiddenLayer);
        for (Neural& n : total[i].neurals) {
            n.bias = dist(rng);
        }
    }

    for (Neural& n : output.neurals) {
        n.bias = dist(rng);
    }

    if (!total.empty()) {
        for (std::size_t i = 0; i < input.neurals.size(); ++i) {
            for (std::size_t j = 0; j < total[0].neurals.size(); ++j) {
                input.neurals[i].nextNeural.push_back(&total[0].neurals[j]);
                input.neurals[i].weights.push_back(dist(rng));
            }
        }

        for (std::size_t i = 0; i + 1 < total.size(); ++i) {
            for (std::size_t j = 0; j < total[i].neurals.size(); ++j) {
                for (std::size_t k = 0; k < total[i + 1].neurals.size(); ++k) {
                    total[i].neurals[j].nextNeural.push_back(&total[i + 1].neurals[k]);
                    total[i].neurals[j].weights.push_back(dist(rng));
                }
            }
        }

        Layer& lastHidden = total.back();
        for (std::size_t i = 0; i < lastHidden.neurals.size(); ++i) {
            for (std::size_t j = 0; j < output.neurals.size(); ++j) {
                lastHidden.neurals[i].nextNeural.push_back(&output.neurals[j]);
                lastHidden.neurals[i].weights.push_back(dist(rng));
            }
        }
    }
}

void resetSum(Layer& layer)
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

double derivedSigmoide(double x)
{
    return x * (1 - x);
}

void propagatelayer(Layer& current, Layer& next)
{
    resetSum(next);

    for (const Neural& n : current.neurals) {
        for (std::size_t i = 0; i < n.nextNeural.size(); ++i) {
            n.nextNeural[i]->sum += n.value * n.weights[i];
        }
    }
    for (Neural& target : next.neurals) {
        target.value = sigmoide(target.sum + target.bias);
    }
}

void processPropagateLayer(Layer& input, Layer& output, std::vector<Layer>& hidden)
{
    if (!hidden.empty()) {
        propagatelayer(input, hidden[0]);
        

        for (int i = 0; i + 1 < hidden.size(); i++) {
            propagatelayer(hidden[i], hidden[i + 1]);
        }

        propagatelayer(hidden[hidden.size() - 1], output);
    }
    else {
        propagatelayer(input, output);
    }
}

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

void ComputeNeuralOutputGradWI(Layer& output, std::vector<double>& targets)
{
    for (int i = 0; i < output.neurals.size(); ++i) {
        Neural& n = output.neurals[i];
        n.gradWI = 2.0 * (targets[i] - n.value) * derivedSigmoide(n.value);
    }
}

void ComputeNeuralHiddenGradWI(Layer& hidden)
{
    for (int i = 0; i < hidden.neurals.size(); ++i) {
        Neural& n = hidden.neurals[i];
        n.gradWI = 0.0;
        for (int j = 0; j < n.nextNeural.size(); j++) {
            n.gradWI += (n.nextNeural[j]->gradWI * n.weights[j]);
        }
        n.gradWI *= derivedSigmoide(n.value);
    }
}

void processPropagateGradWI(Layer& output, std::vector<Layer>& hidden, std::vector<double> targets)
{
    ComputeNeuralOutputGradWI(output, targets);
    for (int i = hidden.size() - 1; i > 0; i--) {
        ComputeNeuralHiddenGradWI(hidden[i]);
    }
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


void ReadImage(Image& img, std::string& path)
{
    if (path.empty())
        return;
    int can = 3;
    int width;
    int height;
    unsigned char* data = stbi_load(path.c_str(), &width, &height, &can, 3);
    if (!data) {
        std::cerr << "Erreur de chargement de l'image\n";
        return;
    }
    if (width != 32 || height != 32) {
        std::cerr << "taille de l image pas bon:" << width << " : " << height << std::endl;
        exit(1);
    }

    for (int y = 0; y < 32; y++) {
        for (int x = 0; x < 32; x++) {
            Neural& n = img.input.neurals[y * width + x];
            //n.value = std::atof(<char*>(data[y]));
        }
    }
}

int main()
{
    Image img;
    Layer outputlayer;
    std::vector<double> targets;
    img.input.neurals.resize(png_Size);
    outputlayer.neurals.resize(nbrOutPutNeural);
    targets.resize(nbrOutPutNeural);
    targets = { 0.0, 0.0, 0.0, 0.0, 1.0, 0.0, 0.0, 0.0, 0.0, 0.0 };
    std::vector<Layer> TotalHiddenLayer(nbrHiddenLayer);

    initLayer(img.input, outputlayer, TotalHiddenLayer);

    processPropagateLayer(img.input, outputlayer, TotalHiddenLayer);
    processPropagateGradWI(outputlayer, TotalHiddenLayer, targets);
    for (int i = TotalHiddenLayer.size() - 1; i + 1> 0; i--) {
        UpdateWeight(TotalHiddenLayer[i]);
    }
    UpdateWeight(img.input);
    for (int i = TotalHiddenLayer.size() - 1; i + 1> 0; i--) {
        UpdateBias(TotalHiddenLayer[i]);
    }
    UpdateBias(outputlayer);

    std::cout << "hello world !\n";
    return 0;
}