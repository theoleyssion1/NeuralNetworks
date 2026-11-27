#include <iostream>
#include <vector>

#include "neuralnetwork.h"
#include "SaveData.h"

static int ages = 10;

int main()
{
    try {
        SaveData savedata;
        Image img;
        Layer outputlayer;
        std::vector<Sample> data;
        std::vector<Layer> TotalHiddenLayer;
        if (savedata.file_exist == false)
        {
            InitAll(img, outputlayer, data, TotalHiddenLayer);
            savedata.createFile();
            savedata.AddAge(ages);
            savedata.printParams(data.size(), TotalHiddenLayer.at(0).neurals.size(), TotalHiddenLayer.size(), img.input.neurals.size());
        }
        else {
            savedata.ReceiveData();
            savedata.AddAge(ages);
            ApplyInitAll(img, outputlayer, data, TotalHiddenLayer, savedata);
        }
        
        Simulation(img, outputlayer, TotalHiddenLayer, data, savedata);
    }
    catch (std::exception &e){
        std::cerr << e.what() << std::endl;
    }
    return 0;
}