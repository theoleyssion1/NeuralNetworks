#include <iostream>
#include <cmath>
#include <random>
#include <vector>
#include <iomanip>

#define STB_IMAGE_IMPLEMENTATION
#include "stb_image.h"
#include "neural.h"

static int png_Size = 16 * 16;
static int nbrHiddenLayer = 1;
static int nbrNeuralOnhiddenLayer = 30;
static int nbrOutPutNeural = 20;
static double LearningRate = 0.1;
static int nbr_image = 20;
static int ages = 250;
static std::vector<std::string> paths = { "minecraft/axolotl_bucket.png", "minecraft/bamboo.png", "minecraft/bookshelf.png", "minecraft/cactus_side.png",
                                        "minecraft/carved_pumpkin.png", "minecraft/coal_ore.png", "minecraft/cobblestone.png", "minecraft/cobweb.png",
                                        "minecraft/diamond.png", "minecraft/dirt.png", "minecraft/furnace_front.png", "minecraft/glass.png",
                                        "minecraft/gold_ore.png", "minecraft/grass_block_side.png", "minecraft/iron_ingot.png", "minecraft/iron_ore.png",
                                        "minecraft/netherrack.png", "minecraft/oak_log.png", "minecraft/tnt_side.png", "minecraft/trident.png" };



void initLayer(Layer& input, Layer& output, std::vector<Layer>& total)
{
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
    for (int i = hidden.size() - 1; i > -1; i--) {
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
    int can = 1;
    int width;
    int height;
    unsigned char* data = stbi_load(path.c_str(), &width, &height, &can, 1);
    if (!data) {
        std::cerr << "Erreur de chargement de l'image: " << path << std::endl;
        return;
    }
    if (width != std::sqrt(png_Size) || height != std::sqrt(png_Size)) {
        std::cerr << "taille de l image " << path << " pas bon : " << width << " : " << height << std::endl;
        stbi_image_free(data);
        exit(1);
    }
    if (img.input.neurals.size() != png_Size) {
        std::cerr << "taille de l image input:" << img.input.neurals.size() << std::endl;
        stbi_image_free(data);
        exit(1);
    }

    for (int y = 0; y < std::sqrt(png_Size); y++) {
        for (int x = 0; x < std::sqrt(png_Size); x++) {
            Neural& n = img.input.neurals[y * width + x];
            n.value = data[y * width + x] / 255.0;
        }
    }
    stbi_image_free(data);
}

void Simulation(Image& img, Layer& outputlayer, std::vector<Layer>& TotalHiddenLayer, std::vector<Sample> data, int ages)
{
    if (data.empty()) {
        return;
    }

    std::random_device rd;
    std::mt19937 rng(rd());

    for (int age = 0; age < ages; ++age) {
        int correct = 0;
        std::shuffle(data.begin(), data.end(), rng);
        for (const Sample& sample : data) {
            std::string path = sample.path;
            ReadImage(img, path);
            for (int i = 0; i < nbr_image; i++) {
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
            std::cout << "Annee " << (age + 1) << "/" << ages << " - Notes : " << correct << "/" << data.size() << std::endl;
            std::cout << "output: ";
            for (int i = 0; i < outputlayer.neurals.size() - 1; i++) {
                std::cout << std::fixed << std::setprecision(4) << outputlayer.neurals[i].value << ", ";
            }
            std::cout << outputlayer.neurals.back().value << std::endl;
            std::cout << "target: ";
            for (int i = 0; i < outputlayer.neurals.size(); i++) {
                if (img.targets[0] == 1.0 && i == 0) {
                    std::cout << "axolotl_bucket.png, ";
                }
                else if (img.targets[1] == 1.0 && i == 1) {
                    std::cout << "bamboo.png, ";
                }
                else if (img.targets[2] == 1.0 && i == 2) {
                    std::cout << "bookshelf.png, ";
                }
                else if (img.targets[3] == 1.0 && i == 3) {
                    std::cout << "cactus_side.png, ";
                }
                else if (img.targets[4] == 1.0 && i == 4) {
                    std::cout << "carved_pumpkin.png, ";
                }
                else if (img.targets[5] == 1.0 && i == 5) {
                    std::cout << "coal_ore.png, ";
                }
                else if (img.targets[6] == 1.0 && i == 6) {
                    std::cout << "cobblestone.png, ";
                }
                else if (img.targets[7] == 1.0 && i == 7) {
                    std::cout << "cobweb.png, ";
                }
                else if (img.targets[8] == 1.0 && i == 8) {
                    std::cout << "diamond.png, ";
                }
                else if (img.targets[9] == 1.0 && i == 9) {
                    std::cout << "dirt.png, ";
                }
                else if (img.targets[10] == 1.0 && i == 10) {
                    std::cout << "furnace_front.png, ";
                }
                else if (img.targets[11] == 1.0 && i == 11) {
                    std::cout << "glass.png, ";
                }
                else if (img.targets[12] == 1.0 && i == 12) {
                    std::cout << "gold_ore.png, ";
                }
                else if (img.targets[13] == 1.0 && i == 13) {
                    std::cout << "grass_block_side.png, ";
                }
                else if (img.targets[14] == 1.0 && i == 14) {
                    std::cout << "iron_ingot.png, ";
                }
                else if (img.targets[15] == 1.0 && i == 15) {
                    std::cout << "iron_ore.png, ";
                }
                else if (img.targets[16] == 1.0 && i == 16) {
                    std::cout << "netherrack.png, ";
                }
                else if (img.targets[17] == 1.0 && i == 17) {
                    std::cout << "oak_log.png, ";
                }
                else if (img.targets[18] == 1.0 && i == 18) {
                    std::cout << "tnt_side.png, ";
                }
                else if (img.targets[19] == 1.0 && i == 19) {
                    std::cout << "trident.png, ";
                }
                else {
                    std::cout << std::fixed << std::setprecision(1) << img.targets[i] << ", ";
                }
            }
            std::cout  << std::endl << std::endl;


        }
        

        
        
    }
}



int main()
{
    Image img;
    Layer outputlayer;
    
    std::vector<Sample> data;
    data.resize(nbr_image);
    for (int i = 0; i < data.size(); i++) {
        data[i].label = i;
        if (paths[i].empty()) {
            std::cerr << "err path exist pas" << i << std::endl;
            exit(1);
        }
        data[i].path = paths[i];
    }

    
    img.input.neurals.resize(png_Size);
    outputlayer.neurals.resize(nbrOutPutNeural);

    img.targets.resize(nbrOutPutNeural);
    for (int i = 0; i < nbr_image; i++) {
        img.targets[i] = 0.0;
    }
    std::vector<Layer> TotalHiddenLayer(nbrHiddenLayer);

    initLayer(img.input, outputlayer, TotalHiddenLayer);

    Simulation(img, outputlayer, TotalHiddenLayer, data, ages);

    
    return 0;
}