#include "neuralnetwork.h"
#include <random>
#include <iostream>

#include <filesystem>
#include <fstream>
#include <string>

static int nbr_image;

static int nbrHiddenLayer = 1;
static int nbrNeuralOnhiddenLayer = 5;


void initLayer(Layer& input, Layer& output, std::vector<Layer>& total)
{
    total.resize(nbrHiddenLayer);
    std::mt19937 rng(1);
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

void initPaths(std::vector<std::string>& paths)
{
    std::filesystem::path folder = "./data";
    if (!std::filesystem::exists(folder) || !std::filesystem::is_directory(folder)) {
        std::cerr << "folder doesn't exists." << std::endl;
        exit(1);
    }
    for (auto& file : std::filesystem::directory_iterator(folder)) {
        if (file.is_regular_file() && file.path().extension() == ".png") {
            paths.push_back(file.path().string());
        }
    }

    nbr_image = static_cast<int>(paths.size()); 
}


void InitAll(Image& img, Layer& outputlayer, std::vector<Sample>& data, std::vector<Layer>& TotalHiddenLayer)
{
    std::vector<std::string> paths;
    initPaths(paths);
    data.resize(nbr_image);

    for (size_t i = 0; i < data.size(); i++)
    {
        if (paths[i].empty()) {
            std::cerr << "Error: paths[" << i <<"] doesn't exist" << std::endl;
            exit(1);
        }
        data[i].label = i;
        data[i].path = paths[i];
    }


    img.input.neurals.resize(png_Size);
    outputlayer.neurals.resize(nbr_image);

    img.targets.resize(nbr_image);
    for (int i = 0; i < nbr_image; i++) {
        img.targets[i] = 0.0;
    }

    initLayer(img.input, outputlayer, TotalHiddenLayer);
}

void addValue(Layer& outputlayer, std::vector<Layer>& TotalHiddenLayer, SaveData& savedata)
{
    if (savedata._layer.empty()) {
        return;
    }

    for (int i = 0; i < savedata._layer.size() - 1; i++) {
        for (int j = 0; j < TotalHiddenLayer[i].neurals.size(); j++) {
            TotalHiddenLayer[i].neurals[j].weights = std::move(savedata._layer[i].neurals[j].weights);
            TotalHiddenLayer[i].neurals[j].bias = std::move(savedata._layer[i].neurals[j].bias);
        }
    }
    
    for (int i = 0; i < outputlayer.neurals.size(); i++) {
        if (i >= savedata._layer.back().neurals.size())
            break;
        outputlayer.neurals[i].weights = std::move(savedata._layer.back().neurals[i].weights);
        outputlayer.neurals[i].bias = std::move(savedata._layer.back().neurals[i].bias);
    }

    std::cout << TotalHiddenLayer[0].neurals[0].weights[0] << std::endl;
    std::cout << TotalHiddenLayer[0].neurals[0].weights[1] << std::endl;
    std::cout << TotalHiddenLayer[0].neurals[0].weights[2] << std::endl;
    std::cout << outputlayer.neurals[0].weights[0] << std::endl;
}

void ApplyInitAll(Image& img, Layer& outputlayer, std::vector<Sample>& data, std::vector<Layer>& TotalHiddenLayer, SaveData& savedata)
{
    nbr_image = savedata._nbr_image;
    png_Size = savedata._nbr_neuralsOnInput;
    nbrNeuralOnhiddenLayer = savedata._nbr_neuralsOnHidden;
    nbrHiddenLayer = savedata._nbr_hidden;

    std::vector<std::string> paths;
    initPaths(paths);
    data.resize(nbr_image);

    for (size_t i = 0; i < data.size(); i++)
    {
        if (paths[i].empty()) {
            std::cerr << "Error: paths[" << i << "] doesn't exist" << std::endl;
            exit(1);
        }
        data[i].label = i;
        data[i].path = paths[i];
    }

    img.input.neurals.resize(png_Size);
    outputlayer.neurals.resize(nbr_image);

    img.targets.resize(nbr_image);
    for (int i = 0; i < nbr_image; i++) {
        img.targets[i] = 0.0;
    }
    
    initLayer(img.input, outputlayer, TotalHiddenLayer);
    
    std::cout << paths[0] << std::endl;
    std::cout << paths[1] << std::endl;
    std::cout << paths[2] << std::endl;
    addValue(outputlayer, TotalHiddenLayer, savedata);

    std::cout << "File Loaded" << std::endl;
}