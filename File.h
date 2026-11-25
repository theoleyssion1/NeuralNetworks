#pragma once
#include "neural.h"


struct Image {
    std::vector<double> targets;
    Layer input;
};

void ReadImage(Image& img, std::string& path);