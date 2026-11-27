#include "neuralnetwork.h"
#include "SaveData.h"
#include <cmath>
#include <random>
#include <iostream>
#include <cmath>
#include <iomanip>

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

double derivedSigmoide(double x)
{
    return x * (1 - x);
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
    for (size_t i = hidden.size() - 1; i > 0; i--) {
        ComputeNeuralHiddenGradWI(hidden[i]);
    }
}

void Simulation(Image& img, Layer& outputlayer, std::vector<Layer>& TotalHiddenLayer, std::vector<Sample>& data, SaveData& savedata)
{
    if (data.empty()) {
        return;
    }

    std::random_device rd;
    std::mt19937 rng(rd());

    int best = 0;
    for (int age = savedata.actualAges; age < savedata.TotalAges; ++age) {
        int correct = 0;
        std::shuffle(data.begin(), data.end(), rng);

        for (const Sample& sample : data) {
            std::string path = sample.path;
            ReadImage(img, path);
            for (int i = 0; i < img.targets.size(); i++) {
                img.targets[i] = 0.0;
            }
            if (sample.label >= 0 && static_cast<size_t>(sample.label) < img.targets.size()) {
                img.targets[sample.label] = 1.0;
            }

            processPropagateLayer(img.input, outputlayer, TotalHiddenLayer);

            int predicted = 0;
            for (size_t i = 1; i < outputlayer.neurals.size(); ++i) {
                if (outputlayer.neurals[i].value > outputlayer.neurals[predicted].value) {
                    predicted = static_cast<int>(i);
                }
            }
            if (predicted == sample.label) {
                ++correct;
            }

            processPropagateGradWI(outputlayer, TotalHiddenLayer, img.targets);

            for (int i = static_cast<int>(TotalHiddenLayer.size()) - 1; i >= 0; --i) {
                UpdateWeight(TotalHiddenLayer[i]);
            }
            UpdateWeight(img.input);

            for (int i = static_cast<int>(TotalHiddenLayer.size()) - 1; i >= 0; --i) {
                UpdateBias(TotalHiddenLayer[i]);
            }
            UpdateBias(outputlayer);
        }
        if (best < correct) {
            best = correct;
        }
        savedata.printResult(age + 1, correct, data.size(), best);
        double pourcent = (static_cast<double>(correct) / static_cast<double>(data.size())) * 100.0;
        std::cout << "Ages : " << age + 1 << "/" << savedata.TotalAges << " -     Score : " << correct << "/" << data.size() << std::endl 
            << " Actual Best Score: " << best << "/" << data.size() << " -  Pourcentage : " << std::fixed << std::setprecision(2) << pourcent << "/100%" << std::endl << std::endl;
        }

    for (int i = 0; i < TotalHiddenLayer.size(); ++i) {
        savedata.printData(TotalHiddenLayer[i]);
    }
    savedata.printData(outputlayer);
}