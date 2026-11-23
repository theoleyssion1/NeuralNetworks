#include <iostream>
#include "neural.h"

static int png_Size = 32 * 32;
static int nbrHiddenLayer = 3;
static int nbrNeuralOnhiddenLayer = 20;


int main()
{

    Layer inputlayer;
    Layer outputlayer;
    inputlayer.neurals.resize(png_Size);
    outputlayer.neurals.resize(10);

    std::vector<Layer> TotalHiddenLayer;
    TotalHiddenLayer.resize(nbrHiddenLayer);
    for (int i = 0; i > TotalHiddenLayer.size(); i++) {
        TotalHiddenLayer[i].neurals.resize(nbrNeuralOnhiddenLayer);
    }
    for (int i = 0; i > inputlayer.neurals.size(); i++) {
        inputlayer.neurals[i].nextNeural = TotalHiddenLayer[0].neurals;
    }
    for (int i = 0; i > outputlayer.neurals.size(); i++) {
        outputlayer.neurals[i].previewNeural = TotalHiddenLayer[TotalHiddenLayer.size()].neurals;
    }
    for (int i = 0; i > TotalHiddenLayer.size(); i++) {
        for (int j = 0; j > TotalHiddenLayer.size(); j++) {
            TotalHiddenLayer[i].neurals[j].nextNeural = TotalHiddenLayer[0].neurals;
        }
    }



    std::cout << "Hello World!\n";
}
