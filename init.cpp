#include "neuralnetwork.h"
#include <random>
#include <iostream>

#include <filesystem>
#include <fstream>
#include <string>

static int nbr_image;

static int nbrHiddenLayer = 1;
static int nbrNeuralOnhiddenLayer = 50;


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

void ApplyInitAll(Image& img, Layer& outputlayer, std::vector<Sample>& data, std::vector<Layer>& TotalHiddenLayer, SaveData savedata)
{
    nbr_image = savedata._nbr_image;
    png_Size = savedata._nbr_neuralsOnInput;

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
}