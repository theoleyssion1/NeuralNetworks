#pragma once

#include "File.h"
#include "SaveData.h"



void processPropagateLayer(Layer& input, Layer& output, std::vector<Layer>& hidden);
void processPropagateGradWI(Layer& output, std::vector<Layer>& hidden, std::vector<double> targets);

double neuralCost(Layer& layer, std::vector<double>& targets);
void UpdateWeight(Layer& layer);
void UpdateBias(Layer& layer);

void InitAll(Image& img, Layer& outputlayer, std::vector<Sample>& data, std::vector<Layer>& TotalHiddenLayer);
void ApplyInitAll(Image& img, Layer& outputlayer, std::vector<Sample>& data, std::vector<Layer>& TotalHiddenLayer, SaveData& savedata);

void Simulation(Image& img, Layer& outputlayer, std::vector<Layer>& TotalHiddenLayer, std::vector<Sample>& data, int ages, SaveData& savedata);









