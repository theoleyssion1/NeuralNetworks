#pragma once

#include <iostream>
#include <filesystem>
#include <fstream>
#include <string>
#include "neural.h"

class SaveData
{
public:
	SaveData();
	~SaveData();

	void createFile();
	void ReceiveData();
	void printData(Layer& layer);
	void printParams(int nbr_image, int nbr_neuralsOnHidden, int nbr_hidden, int nbr_neuralsOnInput);
	void printResult(int age, int correct, int total, int best);
	void AddAge(int ages);

	bool file_exist = false;
	int _nbr_image;
	int _nbr_neuralsOnHidden;
	int _nbr_hidden;
	int _nbr_neuralsOnInput;
	std::vector<Layer> _layer;
	int actualAges;
	int TotalAges;

private:
	std::ofstream savefile;
	std::ofstream resultfile;

	



};

